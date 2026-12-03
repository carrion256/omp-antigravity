import { afterAll, describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import {
  AgyAcpConnectionError,
  AgyAcpPool,
  AgyAcpRpcError,
  AgyAcpSessionNotFoundError,
  FORBIDDEN_ACP_FLAGS,
  assertCompliantAcpArgs,
  assertMcpServersSupported,
  buildAgyAcpArgs,
  isAbortError,
  isSessionNotFoundRpcError,
  parseExtraMcpServersEnv,
  type AgyAcpMcpServerConfig,
  type AgyAcpPromptUpdate,
} from "./agy-acp.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix = "agy-acp-test-"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterAll(() => {
  for (const dir of tempDirs) {
    try {
      fs.rmSync(dir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup errors.
    }
  }
});

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException)?.code;
    return code === "EPERM";
  }
}

/**
 * Creates an executable Bun mock ACP stdio server driven by env vars and prompt directives.
 * Logs every received JSON-RPC message + spawn metadata to MOCK_LOG_FILE (NDJSON).
 */
function createMockAcpServer(dir: string, filename = "mock-agy-acp.ts"): string {
  const scriptPath = path.join(dir, filename);
  const script = `#!/usr/bin/env bun
import * as fs from "node:fs";
import * as crypto from "node:crypto";

const logFile = process.env.MOCK_LOG_FILE;
const mode = process.env.MOCK_SERVER_MODE ?? "normal";
const initDelayMs = Number(process.env.MOCK_INIT_DELAY_MS ?? "0");
const promptDelayMs = Number(process.env.MOCK_PROMPT_DELAY_MS ?? "0");
const noConfigOptions = process.env.MOCK_NO_CONFIG_OPTIONS === "1";
const noModeOption = process.env.MOCK_NO_MODE_OPTION === "1";
const httpCapFalse = process.env.MOCK_HTTP_CAP_FALSE === "1";
const sseCapFalse = process.env.MOCK_SSE_CAP_FALSE === "1";
const chunkedStdout = process.env.MOCK_CHUNKED_STDOUT === "1";
const overflowStdout = process.env.MOCK_OVERFLOW_STDOUT === "1";
const ignoreCancel = process.env.MOCK_IGNORE_CANCEL === "1";
const ignoreSigterm = process.env.MOCK_IGNORE_SIGTERM === "1";
const crashOnPrompt = process.env.MOCK_CRASH_ON_PROMPT === "1";
const immediateExit = process.env.MOCK_IMMEDIATE_EXIT === "1";
const stallNewMs = Number(process.env.MOCK_NEW_DELAY_MS ?? "0");

if (ignoreSigterm) {
  process.on("SIGTERM", () => {
    // Deliberately ignore SIGTERM so SIGKILL escalation is exercised.
  });
}

function logEvent(obj: Record<string, unknown>) {
  if (!logFile) return;
  fs.appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...obj }) + "\\n");
}

logEvent({
  event: "spawn",
  argv: process.argv.slice(2),
  cwd: process.cwd(),
  envHasMcpJson: process.env.OMP_AGY_MCP_SERVERS_JSON !== undefined,
});

if (immediateExit) {
  process.stderr.write("AGY_ERROR: {\\"http_status\\": 503, \\"status\\": \\"UNAVAILABLE\\"}\\n");
  process.exit(2);
}

let serverReqSeq = 0;
const serverReqResolvers = new Map<string | number, (msg: Record<string, unknown>) => void>();

let writeChain: Promise<void> = Promise.resolve();
function writeOut(obj: Record<string, unknown>) {
  const line = JSON.stringify(obj) + "\\n";
  if (chunkedStdout) {
    const mid = Math.floor(line.length / 2);
    writeChain = writeChain.then(async () => {
      process.stdout.write("STRAY NON-JSON DIAGNOSTIC LINE\\n");
      process.stdout.write(line.slice(0, mid));
      await Bun.sleep(5);
      process.stdout.write(line.slice(mid));
    });
  } else {
    process.stdout.write(line);
  }
}

function sendServerRequest(
  id: string | number,
  method: string,
  params: Record<string, unknown>
): Promise<Record<string, unknown>> {
  return new Promise((resolve) => {
    serverReqResolvers.set(id, resolve);
    writeOut({ jsonrpc: "2.0", id, method, params });
  });
}

interface SessionState {
  model: string;
  thoughtLevel: string | undefined;
  mode: string;
}

const sessions = new Map<string, SessionState>();
const inFlightPrompts = new Map<string, { cancel: () => void }>();

function makeConfigOptions(st: SessionState) {
  const opts: Array<Record<string, unknown>> = [
    {
      id: "model",
      name: "Model",
      category: "model",
      type: "select",
      currentValue: st.model,
      options: [
        { value: "gemini-4-neon", name: "Gemini 4 Neon" },
        { value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
        { value: "gemini-pro-orchestrator", name: "Orchestrator (Carbon)" },
      ],
    },
  ];
  if (!st.model.includes("orchestrator")) {
    opts.push({
      id: "thought_level",
      name: "Thinking Level",
      category: "thought_level",
      type: "select",
      currentValue: st.thoughtLevel ?? "high",
      options: [
        { value: "low", name: "Low" },
        { value: "medium", name: "Medium" },
        { value: "high", name: "High" },
        { value: "xhigh", name: "Extra" },
      ],
    });
  }
  if (!noModeOption) {
    opts.push({
      id: "mode",
      name: "Mode",
      category: "mode",
      type: "select",
      currentValue: st.mode,
      options: [
        { value: "default", name: "Default" },
        { value: "plan", name: "Plan" },
        { value: "auto", name: "Auto" },
      ],
    });
  }
  return opts;
}

let buf = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk: string) => {
  buf += chunk;
  let nl: number;
  while ((nl = buf.indexOf("\\n")) !== -1) {
    const line = buf.slice(0, nl).trim();
    buf = buf.slice(nl + 1);
    if (!line) continue;
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(line);
    } catch {
      continue;
    }
    if (msg.id !== undefined && msg.method === undefined) {
      const resolver = serverReqResolvers.get(msg.id as string | number);
      if (resolver) {
        serverReqResolvers.delete(msg.id as string | number);
        resolver(msg);
      }
      logEvent({ event: "client_response", msg });
      continue;
    }
    void handleMessage(msg);
  }
});

async function handleMessage(msg: Record<string, unknown>) {
  const method = msg.method as string;
  const id = msg.id;
  const params = (msg.params ?? {}) as Record<string, unknown>;
  logEvent({ event: "rpc", method, id, params });

  if (method === "initialize") {
    if (initDelayMs > 0) {
      await Bun.sleep(initDelayMs);
    }
    const caps: Record<string, unknown> = {
      loadSession: true,
      promptCapabilities: { image: true, audio: false, embeddedContext: true },
      sessionCapabilities: { resume: {}, close: {}, load: {}, list: {} },
    };
    if (httpCapFalse || sseCapFalse) {
      caps.mcpCapabilities = {
        http: !httpCapFalse,
        sse: !sseCapFalse,
      };
    }
    writeOut({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: 1,
        agentInfo: { name: "Mock Antigravity ACP", version: "1.5.23" },
        agentCapabilities: caps,
      },
    });
    return;
  }

  if (method === "session/new") {
    if (stallNewMs > 0) {
      await Bun.sleep(stallNewMs);
    }
    const sid = crypto.randomUUID();
    const st: SessionState = { model: "gemini-4-neon", thoughtLevel: "high", mode: "default" };
    sessions.set(sid, st);
    const res: Record<string, unknown> = {
      sessionId: sid,
      models: { currentModelId: "gemini-4-neon-high", availableModels: [] },
      modes: { currentModeId: "default", availableModes: [] },
    };
    if (!noConfigOptions) {
      res.configOptions = makeConfigOptions(st);
    }
    writeOut({ jsonrpc: "2.0", id, result: res });
    return;
  }

  if (method === "session/resume") {
    const sid = String(params.sessionId ?? "");
    if (sid.startsWith("00000000-")) {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: \`Failed to read session \${sid}; retry, or load it with session/load\` },
      });
      return;
    }
    if (sid.startsWith("11111111-")) {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32002, message: \`Session not found: \${sid}\` },
      });
      return;
    }
    if (sid.startsWith("22222222-")) {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: "Internal database timeout" },
      });
      return;
    }
    // Emulate real agy 1.5.18/1.5.22: resumed session resets configOptions to default model state!
    const st: SessionState = { model: "gemini-4-neon", thoughtLevel: "high", mode: "default" };
    sessions.set(sid, st);
    const res: Record<string, unknown> = {
      sessionId: sid,
      models: { currentModelId: "gemini-4-neon-high", availableModels: [] },
      modes: { currentModeId: "default", availableModes: [] },
    };
    if (!noConfigOptions) {
      res.configOptions = makeConfigOptions(st);
    }
    writeOut({ jsonrpc: "2.0", id, result: res });
    return;
  }

  if (method === "session/set_config_option") {
    const sid = String(params.sessionId ?? "");
    const st = sessions.get(sid) ?? { model: "gemini-4-neon", thoughtLevel: "high", mode: "default" };
    const configId = String(params.configId ?? "");
    const value = String(params.value ?? "");
    if (configId === "model") {
      st.model = value;
      if (value.includes("orchestrator")) {
        st.thoughtLevel = undefined;
      } else if (!st.thoughtLevel) {
        st.thoughtLevel = "high";
      }
    } else if (configId === "thought_level") {
      st.thoughtLevel = value;
    } else if (configId === "mode") {
      st.mode = value;
    }
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: { configOptions: makeConfigOptions(st) } });
    return;
  }

  if (method === "session/set_model") {
    const sid = String(params.sessionId ?? "");
    const st = sessions.get(sid) ?? { model: "gemini-4-neon", thoughtLevel: "high", mode: "default" };
    st.model = String(params.modelId ?? "");
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: {} });
    return;
  }

  if (method === "session/set_mode") {
    const sid = String(params.sessionId ?? "");
    const st = sessions.get(sid) ?? { model: "gemini-4-neon", thoughtLevel: "high", mode: "default" };
    st.mode = String(params.modeId ?? "");
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: {} });
    return;
  }

  if (method === "session/close") {
    const sid = String(params.sessionId ?? "");
    sessions.delete(sid);
    writeOut({ jsonrpc: "2.0", id, result: {} });
    return;
  }

  if (method === "session/cancel") {
    const sid = String(params.sessionId ?? "");
    if (!ignoreCancel) {
      inFlightPrompts.get(sid)?.cancel();
    }
    return;
  }

  if (method === "session/prompt") {
    const sid = String(params.sessionId ?? "");
    const promptArr = Array.isArray(params.prompt) ? params.prompt : [];
    const promptText = String((promptArr[0] as Record<string, unknown> | undefined)?.text ?? "");

    if (overflowStdout || promptText.includes("OVERFLOW_LINE")) {
      process.stdout.write("x".repeat(8192) + "\\n");
      return;
    }

    if (crashOnPrompt || promptText.includes("CRASH_NOW")) {
      process.stderr.write("AGY_ERROR: {\\"http_status\\": 502, \\"status\\": \\"BAD_GATEWAY\\"}\\n");
      process.exit(1);
    }

    if (promptText.includes("EMIT_STDERR_429_AND_FAIL")) {
      process.stderr.write("AGY_ERROR: {\\"http_status\\": 429, \\"status\\": \\"RESOURCE_EXHAUSTED\\"}\\n");
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: "Rate limited" },
      });
      return;
    }

    if (promptText.includes("ROLL_STDERR_AND_FAIL")) {
      process.stderr.write("A".repeat(400) + "\\n");
      process.stderr.write("AGY_ERROR: {\\"http_status\\": 503, \\"status\\": \\"UNAVAILABLE\\"}\\n");
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: "Rolled over failure" },
      });
      return;
    }

    if (promptText.includes("FAIL_CLEAN_NO_429")) {
      process.stderr.write("clean turn stderr without error code\\n");
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: "Generic failure" },
      });
      return;
    }

    if (promptText.includes("SERVER_REQUESTS_TEST")) {
      // Send an unknown server request with a string id AND a permission request with numeric id!
      const unknownResp = await sendServerRequest("srv-req-1", "custom/unknown_method", { foo: 1 });
      logEvent({ event: "unknown_resp", unknownResp });
      const permResp = await sendServerRequest(999, "session/request_permission", {
        sessionId: sid,
        toolCall: { toolCallId: "tc-1", name: "run_command", title: "Run echo", rawInput: { CommandLine: "echo hi" } },
        options: [
          { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
          { optionId: "reject_once", name: "Reject", kind: "reject_once" },
        ],
      });
      logEvent({ event: "perm_resp", permResp });
      writeOut({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId: sid,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "SERVER_REQ_DONE" } },
        },
      });
      writeOut({
        jsonrpc: "2.0",
        id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 100, outputTokens: 10, cachedReadTokens: 0, cachedWriteTokens: 0, thoughtTokens: 0, totalTokens: 110 },
        },
      });
      return;
    }

    if (promptText.includes("WAIT_CANCEL")) {
      let cancelled = false;
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 10_000);
        inFlightPrompts.set(sid, {
          cancel: () => {
            cancelled = true;
            clearTimeout(timer);
            resolve();
          },
        });
      });
      inFlightPrompts.delete(sid);
      writeOut({
        jsonrpc: "2.0",
        id,
        result: {
          stopReason: cancelled ? "cancelled" : "end_turn",
          usage: { inputTokens: 10, outputTokens: 0, cachedReadTokens: 0, cachedWriteTokens: 0, thoughtTokens: 0, totalTokens: 10 },
        },
      });
      return;
    }

    if (promptText.includes("SLOW_TURN") || promptDelayMs > 0) {
      await Bun.sleep(promptDelayMs > 0 ? promptDelayMs : 120);
    }

    // Standard rich turn: metadata, thought, pending->in_progress tool call, text, usage_update
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 0, size: 1048576 } },
    });
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Thinking step" } },
      },
    });
    // Pending tool_call with empty rawInput, followed by tool_call_update with populated rawInput
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: { sessionUpdate: "tool_call", toolCallId: "tc-1", name: "read_file", status: "pending", rawInput: {} },
      },
    });
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId: "tc-1",
          name: "read_file",
          title: "File hello.txt",
          status: "in_progress",
          rawInput: { Path: "/tmp/hello.txt" },
        },
      },
    });
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: \`ECHO:\${promptText}\` },
        },
      },
    });
    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 40596, size: 1048576 } },
    });
    writeOut({
      jsonrpc: "2.0",
      id,
      result: {
        stopReason: "end_turn",
        usage: {
          inputTokens: 2168,
          outputTokens: 55,
          cachedReadTokens: 38373,
          cachedWriteTokens: 12,
          thoughtTokens: 40,
          totalTokens: 40608,
        },
      },
    });
    return;
  }

  writeOut({
    jsonrpc: "2.0",
    id,
    error: { code: -32601, message: \`Unknown method: \${method}\` },
  });
}
`;
  fs.writeFileSync(scriptPath, script, { mode: 0o755 });
  return scriptPath;
}

function readMockLog(logFile: string): Array<Record<string, unknown>> {
  if (!fs.existsSync(logFile)) {
    return [];
  }
  return fs
    .readFileSync(logFile, "utf8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line) as Record<string, unknown>);
}

function baseEnv(extra: Record<string, string> = {}): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined) {
      out[k] = v;
    }
  }
  return { ...out, ...extra };
}

describe("1. buildAgyAcpArgs & ToS denylist", () => {
  test("emits compliant minimal argv for prompt vs autoApprove modes", () => {
    expect(buildAgyAcpArgs()).toEqual(["acp", "--stdio"]);
    expect(buildAgyAcpArgs({ autoApprove: false })).toEqual(["acp", "--stdio"]);
    expect(buildAgyAcpArgs({ autoApprove: true })).toEqual([
      "acp",
      "--stdio",
      "--dangerously-skip-permissions",
    ]);
  });

  test("rejects every hyphenated and underscored forbidden flag in FORBIDDEN_ACP_FLAGS", () => {
    expect(FORBIDDEN_ACP_FLAGS).toContain("--agent");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--gemini-dir");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--gemini_dir");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--app-data-dir");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--app_data_dir");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--cli_dir_name");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--cloud_code_endpoint");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--ide-mcp-port");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--ide_mcp_port");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--include-default-customizations");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--login");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--override_user_agent_name");
    expect(FORBIDDEN_ACP_FLAGS).toContain("--use_stubby_auth");

    for (const flag of FORBIDDEN_ACP_FLAGS) {
      expect(() => assertCompliantAcpArgs(["acp", "--stdio", flag])).toThrow(/ToS compliance/i);
      expect(() => assertCompliantAcpArgs(["acp", "--stdio", `${flag}=foo`])).toThrow(
        /ToS compliance/i
      );
    }
  });
});

describe("2. parseExtraMcpServersEnv & assertMcpServersSupported", () => {
  test("parses valid stdio and remote http/sse ACP schemas", () => {
    expect(parseExtraMcpServersEnv({})).toEqual([]);
    const raw = JSON.stringify([
      {
        name: "omp-delegate",
        command: "/usr/local/bin/omp-delegate",
        args: ["--stdio"],
        env: [{ name: "OMP_PROFILE", value: "default" }],
      },
      {
        type: "http",
        name: "remote-docs",
        url: "https://example.com/mcp",
        headers: [{ name: "Authorization", value: "Bearer tok" }],
      },
      {
        type: "sse",
        name: "remote-sse",
        url: "http://127.0.0.1:9000/sse",
      },
    ]);
    const parsed = parseExtraMcpServersEnv({ OMP_AGY_MCP_SERVERS_JSON: raw });
    expect(parsed).toEqual([
      {
        name: "omp-delegate",
        command: "/usr/local/bin/omp-delegate",
        args: ["--stdio"],
        env: [{ name: "OMP_PROFILE", value: "default" }],
      },
      {
        type: "http",
        name: "remote-docs",
        url: "https://example.com/mcp",
        headers: [{ name: "Authorization", value: "Bearer tok" }],
      },
      {
        type: "sse",
        name: "remote-sse",
        url: "http://127.0.0.1:9000/sse",
        headers: [],
      },
    ]);
  });

  test("rejects malformed JSON, non-{name,value}[] env/headers, invalid URLs, duplicates, and bridge spoofing", () => {
    expect(() =>
      parseExtraMcpServersEnv({ OMP_AGY_MCP_SERVERS_JSON: "{bad json" })
    ).toThrow(/failed to parse JSON/i);
    expect(() =>
      parseExtraMcpServersEnv({ OMP_AGY_MCP_SERVERS_JSON: JSON.stringify({ name: "x" }) })
    ).toThrow(/JSON array/i);
    expect(() =>
      parseExtraMcpServersEnv({
        OMP_AGY_MCP_SERVERS_JSON: JSON.stringify([
          { name: "s", command: "bin", env: { FOO: "bar" } },
        ]),
      })
    ).toThrow(/array of \{ name, value \}/i);
    expect(() =>
      parseExtraMcpServersEnv({
        OMP_AGY_MCP_SERVERS_JSON: JSON.stringify([
          { type: "http", name: "h", url: "file:///etc/passwd" },
        ]),
      })
    ).toThrow(/http: or https:/i);
    expect(() =>
      parseExtraMcpServersEnv({
        OMP_AGY_MCP_SERVERS_JSON: JSON.stringify([
          { name: "dup", command: "a" },
          { name: "dup", command: "b" },
        ]),
      })
    ).toThrow(/duplicates/i);

    const spoofs = [
      [{ name: "s", command: "node", args: ["bridge.md"] }],
      [{ name: "s", command: "node", args: ["--ide-mcp-port=1234"] }],
      [{ name: "s", command: "node", args: ["--ide_mcp_port=1234"] }],
      [{ name: "s", command: "node", args: ["--agent=bridge"] }],
      [{ name: "s", command: "node", args: ["--agent", "bridge"] }],
      [{ name: "antigravity-cli-bridge", command: "node" }],
    ];
    for (const payload of spoofs) {
      expect(() =>
        parseExtraMcpServersEnv({ OMP_AGY_MCP_SERVERS_JSON: JSON.stringify(payload) })
      ).toThrow(/Disallowed/i);
    }
  });

  test("assertMcpServersSupported narrows untagged stdio cleanly and gates explicit false capabilities", () => {
    const stdioOnly: AgyAcpMcpServerConfig[] = [
      { name: "local", command: "bin", args: [], env: [] },
    ];
    const withHttp: AgyAcpMcpServerConfig[] = [
      ...stdioOnly,
      { type: "http", name: "remote", url: "https://example.com/mcp", headers: [] },
    ];
    const withSse: AgyAcpMcpServerConfig[] = [
      { type: "sse", name: "stream", url: "https://example.com/sse", headers: [] },
    ];

    // Omitted mcpCapabilities (real agy 1.5.18/1.5.22) must allow both stdio and http/sse.
    expect(() => assertMcpServersSupported(withHttp, undefined)).not.toThrow();
    expect(() => assertMcpServersSupported(withHttp, { loadSession: true })).not.toThrow();

    // Explicit false must fail closed ONLY for the matching remote transport, never untagged stdio.
    expect(() =>
      assertMcpServersSupported(stdioOnly, { mcpCapabilities: { http: false, sse: false } })
    ).not.toThrow();
    expect(() =>
      assertMcpServersSupported(withHttp, { mcpCapabilities: { http: false, sse: true } })
    ).toThrow(/mcpCapabilities\.http=false/i);
    expect(() =>
      assertMcpServersSupported(withSse, { mcpCapabilities: { http: true, sse: false } })
    ).toThrow(/mcpCapabilities\.sse=false/i);
  });
});

describe("3. JSON-RPC framing, server requests, and stream error resilience", () => {
  test("handles chunked stdout, stray non-JSON lines, string/number server IDs, -32601, and unregistered permission fallback", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      const res = await pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_LOG_FILE: logFile, MOCK_CHUNKED_STDOUT: "1" }),
        role: "main",
        autoApprove: false,
        cwd: dir,
        prompt: "SERVER_REQUESTS_TEST",
        // Deliberately omit onPermissionRequest to test deterministic cancelled fallback!
      });
      expect(res.stopReason).toBe("end_turn");

      const events = readMockLog(logFile);
      const unknown = events.find((e) => e.event === "unknown_resp")?.unknownResp as Record<
        string,
        unknown
      >;
      expect(unknown.id).toBe("srv-req-1");
      expect((unknown.error as Record<string, unknown>).code).toBe(-32601);

      const perm = events.find((e) => e.event === "perm_resp")?.permResp as Record<string, unknown>;
      expect(perm.id).toBe(999);
      expect(perm.result).toEqual({ outcome: { outcome: "cancelled" } });
    } finally {
      await pool.closeAll();
    }
  });

  test("fails cleanly with AgyAcpConnectionError on maxStdoutLineBytes overflow, ENOENT binary, and immediate child exit", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({
      maxStdoutLineBytes: 1024,
      initTimeoutMs: 2_000,
      killGraceMs: 150,
    });

    try {
      // 1. Line buffer overflow
      await expect(
        pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          prompt: "OVERFLOW_LINE",
        })
      ).rejects.toBeInstanceOf(AgyAcpConnectionError);

      // 2. Nonexistent binary (child.on("error") ENOENT)
      await expect(
        pool.runPrompt({
          binary: path.join(dir, "does-not-exist-agy"),
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          prompt: "hello",
        })
      ).rejects.toBeInstanceOf(AgyAcpConnectionError);

      // 3. Immediate exit (stdin EPIPE / early close with AGY_ERROR on stderr)
      let caught: unknown;
      try {
        await pool.runPrompt({
          binary,
          env: baseEnv({ MOCK_IMMEDIATE_EXIT: "1" }),
          role: "main",
          autoApprove: true,
          cwd: dir,
          prompt: "hello",
        });
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(AgyAcpConnectionError);
      expect((caught as AgyAcpConnectionError).turnStderrDelta).toContain("503");
    } finally {
      await pool.closeAll();
    }
  });
});

describe("4. Warm reuse, stable daemon cwd, and single-flight concurrent cold spawn", () => {
  test("reuses one warm daemon across turns in a stable non-ephemeral cwd", async () => {
    const dir = makeTempDir();
    const workdir = makeTempDir("agy-work-");
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({
      initTimeoutMs: 2_000,
      killGraceMs: 150,
      spawnCwd: os.homedir(),
    });

    try {
      const updates1: AgyAcpPromptUpdate[] = [];
      const r1 = await pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_LOG_FILE: logFile }),
        role: "main",
        autoApprove: true,
        cwd: workdir,
        model: "gemini-4-carbon",
        effort: "medium",
        prompt: "turn 1",
        onUpdate: (u) => updates1.push(u),
      });
      expect(pool.spawnCount).toBe(1);
      expect(r1.lastUsedContextTokens).toBe(40596);
      expect(updates1.some((u) => u.kind === "thought" && u.text === "Thinking step")).toBe(true);
      expect(
        updates1.some(
          (u) =>
            u.kind === "tool" &&
            u.toolCallId === "tc-1" &&
            (u.rawInput as Record<string, unknown>)?.Path === "/tmp/hello.txt"
        )
      ).toBe(true);

      const r2 = await pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_LOG_FILE: logFile }),
        role: "main",
        autoApprove: true,
        cwd: workdir,
        model: "gemini-4-carbon",
        effort: "medium",
        conversationId: r1.sessionId,
        prompt: "turn 2",
      });
      expect(pool.spawnCount).toBe(1);
      expect(r2.sessionId).toBe(r1.sessionId);

      const events = readMockLog(logFile);
      const spawns = events.filter((e) => e.event === "spawn");
      expect(spawns).toHaveLength(1);
      expect(spawns[0]!.cwd).toBe(os.homedir());
      expect(events.filter((e) => e.method === "initialize")).toHaveLength(1);
      expect(events.filter((e) => e.method === "session/new")).toHaveLength(1);
      expect(events.filter((e) => e.method === "session/resume")).toHaveLength(0);
    } finally {
      await pool.closeAll();
    }
  });

  test("coalesces concurrent cold spawns and isolates individual waiter aborts", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      const env = baseEnv({ MOCK_LOG_FILE: logFile, MOCK_INIT_DELAY_MS: "120" });
      const ac1 = new AbortController();

      const p1 = pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "waiter-1",
        signal: ac1.signal,
      });
      const p2 = pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "waiter-2",
      });

      // Abort Waiter 1 mid-initialize; Waiter 2 must still succeed on the shared spawn!
      setTimeout(() => ac1.abort(), 30);

      let err1: unknown;
      try {
        await p1;
      } catch (e) {
        err1 = e;
      }
      expect(isAbortError(err1)).toBe(true);

      const res2 = await p2;
      expect(res2.stopReason).toBe("end_turn");
      expect(pool.spawnCount).toBe(1);
    } finally {
      await pool.closeAll();
    }

    // Now test aborting ALL waiters closes and reaps the aborted cold spawn cleanly.
    const pool2 = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    try {
      const acAll = new AbortController();
      const pAll = pool2.runPrompt({
        binary,
        env: baseEnv({ MOCK_INIT_DELAY_MS: "400" }),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "only-waiter",
        signal: acAll.signal,
      });
      await Bun.sleep(40);
      const pidsDuringInit = pool2.getActivePids();
      expect(pidsDuringInit.length).toBe(1);
      acAll.abort();
      await expect(pAll).rejects.toMatchObject({ name: "AbortError" });
      expect(pool2.getActivePids()).toEqual([]);
      expect(isPidAlive(pidsDuringInit[0]!)).toBe(false);
    } finally {
      await pool2.closeAll();
    }
  });
});

describe("5 & 6. Cross-process session/resume, crash recovery, drift, and missing-session classification", () => {
  test("re-applies caller model/effort/mode after cross-process session/resume and daemon crash", async () => {
    const dir = makeTempDir();
    const dir2 = makeTempDir("agy-work2-");
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      const env = baseEnv({ MOCK_LOG_FILE: logFile });
      const r1 = await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        model: "gemini-4-carbon",
        effort: "low",
        prompt: "turn 1",
      });
      const pid1 = pool.getActivePids()[0]!;

      // Crash the daemon mid-session; connection-scoped attachedSessions must clear automatically!
      await expect(
        pool.runPrompt({
          binary,
          env,
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: r1.sessionId,
          prompt: "CRASH_NOW",
        })
      ).rejects.toBeInstanceOf(AgyAcpConnectionError);

      // Next turn respawns a fresh daemon, runs session/resume (which resets to gemini-4-neon/high),
      // and must re-apply gemini-4-carbon + low!
      const r3 = await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        model: "gemini-4-carbon",
        effort: "low",
        conversationId: r1.sessionId,
        prompt: "after crash",
      });
      expect(pool.spawnCount).toBe(2);
      expect(r3.sessionId).toBe(r1.sessionId);
      expect(pool.getActivePids()[0]).not.toBe(pid1);

      // Now drift cwd and mcpServers on the warm session -> must session/close then session/resume!
      const r4 = await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir2,
        model: "gemini-4-carbon",
        effort: "low",
        mcpServers: [{ name: "extra", command: "echo", args: [], env: [] }],
        conversationId: r1.sessionId,
        prompt: "after drift",
      });
      expect(pool.spawnCount).toBe(2);
      expect(r4.sessionId).toBe(r1.sessionId);

      const events = readMockLog(logFile);
      const pid2 = pool.getActivePids()[0]!;
      const pid2Rpcs = events.filter((e) => e.event === "rpc" && e.pid === pid2);
      const methods = pid2Rpcs.map((e) => e.method);
      expect(methods).toContain("session/resume");
      expect(methods).toContain("session/close");
      // Verify model & thought_level re-applied on fresh daemon after session/resume
      const setConfigValues = pid2Rpcs
        .filter((e) => e.method === "session/set_config_option")
        .map((e) => {
          const p = e.params as Record<string, unknown>;
          return `${p.configId}=${p.value}`;
        });
      expect(setConfigValues).toContain("model=gemini-4-carbon");
      expect(setConfigValues).toContain("thought_level=low");
    } finally {
      await pool.closeAll();
    }
  });

  test("classifies -32002 and -32603 'Failed to read session' as AgyAcpSessionNotFoundError, not generic -32603", async () => {
    expect(isSessionNotFoundRpcError(-32002, "anything")).toBe(true);
    expect(isSessionNotFoundRpcError(-32603, "Failed to read session abc")).toBe(true);
    expect(isSessionNotFoundRpcError(-32603, "Internal database timeout")).toBe(false);

    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    try {
      await expect(
        pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: "00000000-0000-4000-8000-000000000000",
          prompt: "hello",
        })
      ).rejects.toBeInstanceOf(AgyAcpSessionNotFoundError);

      await expect(
        pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: "11111111-1111-4111-8111-111111111111",
          prompt: "hello",
        })
      ).rejects.toBeInstanceOf(AgyAcpSessionNotFoundError);

      let genericErr: unknown;
      try {
        await pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: "22222222-2222-4222-8222-222222222222",
          prompt: "hello",
        });
      } catch (e) {
        genericErr = e;
      }
      expect(genericErr).toBeInstanceOf(AgyAcpRpcError);
      expect(genericErr).not.toBeInstanceOf(AgyAcpSessionNotFoundError);
    } finally {
      await pool.closeAll();
    }
  });
});

describe("7. applySessionConfig (unified configOptions + orchestrator + legacy fallback)", () => {
  test("uses session/set_config_option for model/thought_level/mode, omits thought_level for orchestrator, and re-applies on return", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    const env = baseEnv({ MOCK_LOG_FILE: logFile });

    try {
      const r1 = await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        model: "gemini-4-carbon",
        effort: "medium",
        mode: "plan",
        prompt: "t1",
      });
      await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: r1.sessionId,
        model: "gemini-pro-orchestrator",
        effort: "low", // must be omitted because orchestrator drops thought_level!
        prompt: "t2",
      });
      await pool.runPrompt({
        binary,
        env,
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: r1.sessionId,
        model: "gemini-4-carbon",
        effort: "low",
        prompt: "t3",
      });

      const events = readMockLog(logFile).filter((e) => e.event === "rpc");
      const configCalls = events
        .filter((e) => e.method === "session/set_config_option")
        .map((e) => {
          const p = e.params as Record<string, unknown>;
          return `${p.configId}=${p.value}`;
        });
      expect(configCalls).toEqual([
        "model=gemini-4-carbon",
        "thought_level=medium",
        "mode=plan",
        "model=gemini-pro-orchestrator",
        "model=gemini-4-carbon",
        "thought_level=low",
      ]);
      expect(events.some((e) => e.method === "session/set_mode")).toBe(false);
    } finally {
      await pool.closeAll();
    }
  });

  test("falls back to session/set_model and session/set_mode when configOptions are absent", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const logFile = path.join(dir, "wire.ndjson");
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      await pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_LOG_FILE: logFile, MOCK_NO_CONFIG_OPTIONS: "1" }),
        role: "main",
        autoApprove: true,
        cwd: dir,
        model: "gemini-4-carbon",
        effort: "low",
        mode: "plan",
        prompt: "legacy",
      });
      const rpcs = readMockLog(logFile).filter((e) => e.event === "rpc");
      expect(
        rpcs.some(
          (e) =>
            e.method === "session/set_model" &&
            (e.params as Record<string, unknown>).modelId === "gemini-4-carbon-low"
        )
      ).toBe(true);
      expect(
        rpcs.some(
          (e) =>
            e.method === "session/set_mode" &&
            (e.params as Record<string, unknown>).modeId === "plan"
        )
      ).toBe(true);
    } finally {
      await pool.closeAll();
    }
  });
});

describe("8. Side pool isolation, idle TTL reaping, and newly minted session lock", () => {
  test("side pool idle-reaps cleanly and hung side cancel never kills warm main daemon", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({
      initTimeoutMs: 2_000,
      sideIdleTtlMs: 120,
      cancelGraceMs: 100,
      killGraceMs: 120,
    });

    try {
      // Warm up main daemon
      const main1 = await pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "main-1",
      });
      const mainPid = pool.getActivePids()[0]!;

      // Run a normal isolated side turn -> side daemon spawns, closes session, then idle-reaps after 120ms!
      await pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "side",
        autoApprove: false,
        cwd: dir,
        mode: "plan",
        isolateConversation: true,
        prompt: "side-ok",
      });
      const pidsWithSide = pool.getActivePids();
      expect(pidsWithSide.length).toBe(2);
      const sidePid = pidsWithSide.find((p) => p !== mainPid)!;

      await Bun.sleep(280);
      expect(isPidAlive(sidePid)).toBe(false);
      expect(isPidAlive(mainPid)).toBe(true);
      expect(pool.getActivePids()).toEqual([mainPid]);

      // Now run a hung side turn that ignores session/cancel -> past cancelGraceMs tears down side daemon,
      // skips session/close on dead conn, and leaves main daemon untouched!
      const acSide = new AbortController();
      const hungSide = pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_IGNORE_CANCEL: "1" }),
        role: "side",
        autoApprove: false,
        cwd: dir,
        isolateConversation: true,
        prompt: "WAIT_CANCEL",
        signal: acSide.signal,
        onSessionReady: () => {
          setTimeout(() => acSide.abort(), 30);
        },
      });
      await expect(hungSide).rejects.toBeInstanceOf(AgyAcpConnectionError);

      // Main daemon is still alive and reuses warm session!
      expect(isPidAlive(mainPid)).toBe(true);
      const main2 = await pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: main1.sessionId,
        prompt: "main-2",
      });
      expect(main2.sessionId).toBe(main1.sessionId);
      expect(pool.getActivePids()).toEqual([mainPid]);
    } finally {
      await pool.closeAll();
    }
  });

  test("locks freshly minted session/new sessionId before onSessionReady so overlapping turns serialize", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    const order: string[] = [];

    try {
      let secondTurnPromise: Promise<unknown> | undefined;
      const firstTurn = await pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_PROMPT_DELAY_MS: "120" }),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "first",
        onSessionReady: (sid) => {
          order.push("first-ready");
          // Immediately launch an overlapping turn targeting the brand-new sessionId!
          secondTurnPromise = pool
            .runPrompt({
              binary,
              env: baseEnv({ MOCK_PROMPT_DELAY_MS: "10" }),
              role: "main",
              autoApprove: true,
              cwd: dir,
              conversationId: sid,
              prompt: "second",
              onSessionReady: () => order.push("second-ready"),
            })
            .then((r) => {
              order.push("second-done");
              return r;
            });
        },
      });
      order.push("first-done");
      expect(firstTurn.stopReason).toBe("end_turn");
      await secondTurnPromise;

      // Because first turn acquired sessionLocks BEFORE onSessionReady, second-ready MUST happen after first-done!
      expect(order).toEqual(["first-ready", "first-done", "second-ready", "second-done"]);
    } finally {
      await pool.closeAll();
    }
  });
});

describe("9. Comprehensive AbortSignal coverage", () => {
  test("pre-aborted signal skips spawning entirely", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000 });
    const ac = new AbortController();
    ac.abort();

    await expect(
      pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "never",
        signal: ac.signal,
      })
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(pool.spawnCount).toBe(0);
    await pool.closeAll();
  });

  test("aborting during mutex wait, during session/new, and during session/prompt (graceful + hung SIGKILL)", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({
      initTimeoutMs: 2_000,
      cancelGraceMs: 100,
      killGraceMs: 120,
    });

    try {
      // Establish session
      const r0 = await pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "init",
      });
      const mainPid = pool.getActivePids()[0]!;

      // 1. Abort while waiting on sessionLocks mutex
      const holdPromise = pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: r0.sessionId,
        prompt: "SLOW_TURN",
      });
      const acMutex = new AbortController();
      const waiterPromise = pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: r0.sessionId,
        prompt: "queued",
        signal: acMutex.signal,
      });
      setTimeout(() => acMutex.abort(), 20);
      await expect(waiterPromise).rejects.toMatchObject({ name: "AbortError" });
      await holdPromise;

      // 2. Graceful session/cancel keeps warm daemon alive!
      const acGraceful = new AbortController();
      const cancelTurn = pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        conversationId: r0.sessionId,
        prompt: "WAIT_CANCEL",
        signal: acGraceful.signal,
      });
      setTimeout(() => acGraceful.abort(), 40);
      const cancelRes = await cancelTurn;
      expect(cancelRes.stopReason).toBe("cancelled");
      expect(isPidAlive(mainPid)).toBe(true);

      // 3. Abort during pre-prompt session/new
      const acNew = new AbortController();
      const newTurn = pool.runPrompt({
        binary,
        env: baseEnv({ MOCK_NEW_DELAY_MS: "300" }),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "pre-prompt",
        signal: acNew.signal,
      });
      setTimeout(() => acNew.abort(), 40);
      await expect(newTurn).rejects.toMatchObject({ name: "AbortError" });

      // 4. Hung session/cancel + SIGTERM ignored -> cancelGraceMs + SIGKILL kills process group -> ESRCH!
      const acHung = new AbortController();
      const hungEnv = baseEnv({ MOCK_IGNORE_CANCEL: "1", MOCK_IGNORE_SIGTERM: "1" });
      let hungPid: number | undefined;
      const hungTurn = pool.runPrompt({
        binary,
        env: hungEnv,
        role: "side",
        autoApprove: true,
        cwd: dir,
        prompt: "WAIT_CANCEL",
        signal: acHung.signal,
        onSessionReady: () => {
          hungPid = pool.getActivePids().find((p) => p !== mainPid);
          setTimeout(() => acHung.abort(), 30);
        },
      });
      await expect(hungTurn).rejects.toBeInstanceOf(AgyAcpConnectionError);
      expect(hungPid).toBeDefined();
      expect(isPidAlive(hungPid!)).toBe(false);
    } finally {
      await pool.closeAll();
    }
  });
});

describe("10 & 11. Per-turn stderr delta isolation (incl. rollover) and deterministic closeAll()", () => {
  test("isolates per-turn stderr deltas across thrown errors and buffer rollover", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({
      initTimeoutMs: 2_000,
      killGraceMs: 150,
      maxStderrCaptureBytes: 200,
    });

    try {
      const r0 = await pool.runPrompt({
        binary,
        env: baseEnv(),
        role: "main",
        autoApprove: true,
        cwd: dir,
        prompt: "warm",
      });

      // Turn 1 emits AGY_ERROR 429 and fails
      let err1: unknown;
      try {
        await pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: r0.sessionId,
          prompt: "EMIT_STDERR_429_AND_FAIL",
        });
      } catch (e) {
        err1 = e;
      }
      expect(err1).toBeInstanceOf(AgyAcpRpcError);
      expect((err1 as AgyAcpRpcError).turnStderrDelta).toContain("429");

      // Turn 2 fails cleanly without 429 -> must NOT inherit Turn 1's 429!
      let err2: unknown;
      try {
        await pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: r0.sessionId,
          prompt: "FAIL_CLEAN_NO_429",
        });
      } catch (e) {
        err2 = e;
      }
      expect(err2).toBeInstanceOf(AgyAcpRpcError);
      expect((err2 as AgyAcpRpcError).turnStderrDelta).not.toContain("429");
      expect((err2 as AgyAcpRpcError).turnStderrDelta).toContain("clean turn stderr");

      // Turn 3 writes >200 bytes (rolling over maxStderrCaptureBytes) + 503 -> monotonic watermark still captures tail!
      let err3: unknown;
      try {
        await pool.runPrompt({
          binary,
          env: baseEnv(),
          role: "main",
          autoApprove: true,
          cwd: dir,
          conversationId: r0.sessionId,
          prompt: "ROLL_STDERR_AND_FAIL",
        });
      } catch (e) {
        err3 = e;
      }
      expect(err3).toBeInstanceOf(AgyAcpRpcError);
      expect((err3 as AgyAcpRpcError).turnStderrDelta).toContain("503");
      expect((err3 as AgyAcpRpcError).turnStderrDelta).not.toContain("clean turn stderr");
    } finally {
      await pool.closeAll();
    }
  });

  test("await pool.closeAll() deterministically clears active PIDs and leaves processes dead (ESRCH)", async () => {
    const dir = makeTempDir();
    const binary = createMockAcpServer(dir);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 120 });

    await pool.runPrompt({
      binary,
      env: baseEnv(),
      role: "main",
      autoApprove: true,
      cwd: dir,
      prompt: "main",
    });
    await pool.runPrompt({
      binary,
      env: baseEnv(),
      role: "side",
      autoApprove: false,
      cwd: dir,
      prompt: "side",
    });

    const pids = pool.getActivePids();
    expect(pids.length).toBe(2);
    for (const pid of pids) {
      expect(isPidAlive(pid)).toBe(true);
    }

    await pool.closeAll();
    expect(pool.getActivePids()).toEqual([]);
    for (const pid of pids) {
      expect(isPidAlive(pid)).toBe(false);
    }
  });
});
