import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { AgyAcpPool } from "./agy-acp.ts";
import antigravitySubagentExtension, {
  ANTIGRAVITY_MODELS,
  ANTIGRAVITY_PROVIDER_API,
  ANTIGRAVITY_PROVIDER_ID,
  AgyStreamAccumulator,
  DEFAULT_TIMEOUT_SECONDS,
  MAX_PROMPT_ARG_BYTES,
  MAX_PROMPT_STDIN_BYTES,
  MAX_TIMEOUT_SECONDS,
  MODEL_CATALOG_CACHE_TTL_MS,
  buildAgyArgs,
  buildAgyEnv,
  buildAntigravityModelsFromCatalog,
  createAbortableSerialQueue,
  discoverAntigravityModels,
  extractProviderPrompt,
  formatProgressText,
  formatToolResult,
  handleAcpPermissionRequest,
  isSideRequestOptions,
  isUnmodifiedExecutable,
  parseAgyErrorStatus,
  parseAgyStreamLine,
  parseSlashCommandArgs,
  resolveAcpExecutionPolicy,
  resolveAcpMcpServers,
  resolveAgyBinary,
  resolveModelCatalogCachePath,
  resolveProviderEffort,
  resolveProviderTransport,
  runAgySubagent,
  streamAntigravityProvider,
  validateInvocationParams,
  type OmpExtensionContext,
  type StreamProviderContext,
  type StreamProviderModel,
  type StreamProviderOptions,
} from "./antigravity-subagent.ts";

let tmpRoot = "";

function makeExecutable(filePath: string, content: Buffer | string): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
  fs.chmodSync(filePath, 0o755);
}

// Keep extension factories hermetic and synchronous: model discovery would otherwise spawn the
// host's real `agy`. Discovery tests opt back in explicitly.
const savedDiscoverModelsEnv = process.env.OMP_AGY_DISCOVER_MODELS;

beforeAll(() => {
  tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-subagent-test-"));
  process.env.OMP_AGY_DISCOVER_MODELS = "0";
});

afterAll(() => {
  if (tmpRoot) {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
  if (savedDiscoverModelsEnv === undefined) {
    delete process.env.OMP_AGY_DISCOVER_MODELS;
  } else {
    process.env.OMP_AGY_DISCOVER_MODELS = savedDiscoverModelsEnv;
  }
});

describe("isUnmodifiedExecutable & resolveAgyBinary", () => {
  test("accepts native ELF header binary and rejects shebang scripts or shim paths", () => {
    const elfBin = path.join(tmpRoot, "realbin", "agy");
    const scriptBin = path.join(tmpRoot, "scriptbin", "agy");
    const shimDirBin = path.join(tmpRoot, "shim", "agy");

    makeExecutable(elfBin, Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01]));
    makeExecutable(scriptBin, "#!/usr/bin/env python3\nprint('shim')\n");
    makeExecutable(shimDirBin, Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01]));

    expect(isUnmodifiedExecutable(elfBin)).toBe(true);
    expect(isUnmodifiedExecutable(scriptBin)).toBe(false);
    expect(isUnmodifiedExecutable(shimDirBin)).toBe(false);
    expect(isUnmodifiedExecutable(path.join(tmpRoot, "missing"))).toBe(false);
  });

  test("resolves PATH skipping script shims and falls back to highest semver in ~/.omp", () => {
    const fakeHome = path.join(tmpRoot, "home-fallback");
    const v1 = path.join(fakeHome, ".omp", "antigravity-cli", "bin", "1.5.18", "agy");
    const v2 = path.join(fakeHome, ".omp", "antigravity-cli", "bin", "1.5.22", "agy");
    const pathShimDir = path.join(tmpRoot, "path-shim");
    const pathRealDir = path.join(tmpRoot, "path-real");

    makeExecutable(v1, Buffer.from([0x7f, 0x45, 0x4c, 0x46]));
    makeExecutable(v2, Buffer.from([0x7f, 0x45, 0x4c, 0x46]));
    makeExecutable(path.join(pathShimDir, "agy"), "#!/bin/sh\necho nope\n");
    makeExecutable(path.join(pathRealDir, "agy"), Buffer.from([0x7f, 0x45, 0x4c, 0x46]));

    // PATH with shim first skips shim and picks real binary.
    expect(
      resolveAgyBinary({
        env: { PATH: `${pathShimDir}${path.delimiter}${pathRealDir}` },
        homeDir: fakeHome,
      })
    ).toBe(path.join(pathRealDir, "agy"));

    // Empty PATH falls back to highest semver under ~/.omp/antigravity-cli/bin.
    expect(
      resolveAgyBinary({
        env: { PATH: pathShimDir },
        homeDir: fakeHome,
      })
    ).toBe(v2);

    // Explicit AGY_BIN pointing to a script fails closed instead of falling back.
    expect(() =>
      resolveAgyBinary({
        env: {
          AGY_BIN: path.join(pathShimDir, "agy"),
          PATH: pathRealDir,
        },
        homeDir: fakeHome,
      })
    ).toThrow(/wrapper script|unmodified/i);
  });
});

describe("buildAgyEnv", () => {
  test("strips OMP file-auth marker, PI_AGY_PATH, and internal OMP_AGY_* control vars while preserving normal env", () => {
    const cleaned = buildAgyEnv({
      HOME: "/home/alice",
      PATH: "/usr/bin",
      SSH_TTY: "omp-agy-file-auth",
      PI_AGY_PATH: "/tmp/fake-shim",
      OMP_AGY_MCP_SERVERS_JSON: '[{"name":"s","command":"echo","headers":[{"name":"Authorization","value":"Bearer secret"}]}]',
      OMP_AGY_TRANSPORT: "acp",
      OMP_AGY_ACP_PERMISSIONS: "auto-approve",
      OMP_AGY_DELEGATE_MCP: "1",
      OMP_AGY_DELEGATE_BUN: "/usr/bin/bun",
    });
    expect(cleaned.HOME).toBe("/home/alice");
    expect(cleaned.PATH).toBe("/usr/bin");
    expect(cleaned.SSH_TTY).toBeUndefined();
    expect(cleaned.PI_AGY_PATH).toBeUndefined();
    expect(cleaned.OMP_AGY_MCP_SERVERS_JSON).toBeUndefined();
    expect(cleaned.OMP_AGY_TRANSPORT).toBeUndefined();
    expect(cleaned.OMP_AGY_ACP_PERMISSIONS).toBeUndefined();
    expect(cleaned.OMP_AGY_DELEGATE_MCP).toBeUndefined();
    expect(cleaned.OMP_AGY_DELEGATE_BUN).toBeUndefined();

    const realSsh = buildAgyEnv({
      HOME: "/home/alice",
      SSH_TTY: "/dev/pts/4",
    });
    expect(realSsh.SSH_TTY).toBe("/dev/pts/4");
  });
});

describe("validateInvocationParams & buildAgyArgs", () => {
  test("builds compliant headless stream-json args and rejects bridge/flag-injection", () => {
    const workdir = path.join(tmpRoot, "work");
    const extraDir = path.join(tmpRoot, "extra");
    fs.mkdirSync(workdir, { recursive: true });
    fs.mkdirSync(extraDir, { recursive: true });

    const convId = "a309c123-a211-42da-b39a-9b9bef24cea4";
    const validated = validateInvocationParams(
      {
        prompt: "- leading dash prompt",
        cwd: workdir,
        model: "gemini-4-neon-high",
        effort: "xhigh",
        mode: "plan",
        conversation_id: convId,
        add_dirs: [extraDir],
        sandbox: true,
        timeout_seconds: 120,
      },
      tmpRoot
    );

    const args = buildAgyArgs(validated);
    expect(args).toEqual([
      "--print=- leading dash prompt",
      "--output-format=stream-json",
      "--print-timeout=120s",
      "--disable-slash-commands",
      "--model=gemini-4-neon-high",
      "--effort=xhigh",
      "--mode=plan",
      `--conversation=${convId}`,
      "--sandbox",
      `--add-dir=${extraDir}`,
    ]);

    // Explicitly verify forbidden proxy/bypass flags are never emitted.
    const joined = args.join(" ");
    expect(joined).not.toContain("--gemini-dir");
    expect(joined).not.toContain("--app-data-dir");
    expect(joined).not.toContain("--ide-mcp-port");
    expect(joined).not.toContain("bridge");
  });

  test("rejects bridge agent, invalid UUID, leading-dash model, and oversized prompts", () => {
    expect(() =>
      validateInvocationParams({ prompt: "hi", agent: "bridge" }, tmpRoot)
    ).toThrow(/bridge/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", agent: "BRIDGE" }, tmpRoot)
    ).toThrow(/bridge/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", conversation_id: "not-a-uuid" }, tmpRoot)
    ).toThrow(/UUID/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", model: "--inject" }, tmpRoot)
    ).toThrow(/Invalid model/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", mode: "yolo" }, tmpRoot)
    ).toThrow(/Invalid mode/i);
    expect(() =>
      validateInvocationParams(
        { prompt: "a".repeat(MAX_PROMPT_STDIN_BYTES + 10) },
        tmpRoot
      )
    ).toThrow(/safety cap/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", timeout_seconds: -1 }, tmpRoot)
    ).toThrow(/timeout_seconds/i);
    expect(() =>
      validateInvocationParams(
        { prompt: "hi", timeout_seconds: MAX_TIMEOUT_SECONDS + 1 },
        tmpRoot
      )
    ).toThrow(/timeout_seconds/i);
    expect(() =>
      validateInvocationParams({ prompt: "hi", timeout_seconds: Number.NaN }, tmpRoot)
    ).toThrow(/timeout_seconds/i);
  });

  test("switches prompts larger than MAX_PROMPT_ARG_BYTES to --input-format=stream-json over stdin", () => {
    const small = validateInvocationParams({ prompt: "hello" }, tmpRoot);
    expect(small.useStreamInput).toBe(false);
    expect(buildAgyArgs(small)).toContain("--print=hello");
    expect(buildAgyArgs(small)).not.toContain("--input-format=stream-json");

    const largePrompt = "x".repeat(MAX_PROMPT_ARG_BYTES + 2048);
    const large = validateInvocationParams({ prompt: largePrompt }, tmpRoot);
    expect(large.useStreamInput).toBe(true);
    const largeArgs = buildAgyArgs(large);
    expect(largeArgs).toContain("--input-format=stream-json");
    expect(largeArgs).toContain("--output-format=stream-json");
    expect(largeArgs.some((a) => a.startsWith("--print="))).toBe(false);
  });

  test("defaults to unlimited timeout (omitting --print-timeout) and accepts explicit 0 or positive values", () => {
    expect(DEFAULT_TIMEOUT_SECONDS).toBe(0);

    const defaultParams = validateInvocationParams({ prompt: "wait for tests" }, tmpRoot);
    expect(defaultParams.timeoutSeconds).toBe(0);
    expect(buildAgyArgs(defaultParams).some((a) => a.startsWith("--print-timeout"))).toBe(
      false
    );

    const zeroParams = validateInvocationParams(
      { prompt: "wait for tests", timeout_seconds: 0 },
      tmpRoot
    );
    expect(zeroParams.timeoutSeconds).toBe(0);
    expect(buildAgyArgs(zeroParams).some((a) => a.startsWith("--print-timeout"))).toBe(
      false
    );

    const fractionalParams = validateInvocationParams(
      { prompt: "quick check", timeout_seconds: 0.5 },
      tmpRoot
    );
    expect(fractionalParams.timeoutSeconds).toBe(1);
    expect(buildAgyArgs(fractionalParams)).toContain("--print-timeout=1s");
  });
});

describe("parseAgyStreamLine & AgyStreamAccumulator", () => {
  test("accumulates real Antigravity stream-json sequence including tool steps and usage", () => {
    const lines = [
      JSON.stringify({
        event: "init",
        conversation_id: "dc6c43bb-b67c-4442-bd70-96b37b8738a4",
        init: {
          model: "gemini-4-carbon-low",
          cwd: "/tmp/repo",
          tools: ["run_command", "view_file"],
          permission_mode: "always-proceed",
        },
      }),
      JSON.stringify({
        event: "step_update",
        step_update: {
          conversation_id: "dc6c43bb-b67c-4442-bd70-96b37b8738a4",
          step_index: 2,
          state: "ACTIVE",
          step_type: "tool",
          tool_name: "run_command",
          tool_info: {
            name: "run_command",
            parameters: { CommandLine: "git status" },
          },
        },
      }),
      JSON.stringify({
        event: "step_update",
        step_update: {
          conversation_id: "dc6c43bb-b67c-4442-bd70-96b37b8738a4",
          step_index: 2,
          state: "DONE",
          step_type: "tool",
          tool_name: "run_command",
        },
      }),
      JSON.stringify({
        event: "step_update",
        step_update: {
          conversation_id: "dc6c43bb-b67c-4442-bd70-96b37b8738a4",
          step_index: 3,
          state: "ACTIVE",
          step_type: "agent_response",
          text_delta: "All clean.",
        },
      }),
      JSON.stringify({
        event: "result",
        result: {
          conversation_id: "dc6c43bb-b67c-4442-bd70-96b37b8738a4",
          status: "SUCCESS",
          response: "All clean.\n",
          duration_seconds: 4.2,
          num_turns: 1,
          usage: {
            input_tokens: 1200,
            output_tokens: 12,
            thinking_tokens: 0,
            cache_read_tokens: 900,
            total_tokens: 1212,
          },
        },
      }),
    ];

    const acc = new AgyStreamAccumulator();
    for (const line of lines) {
      const ev = parseAgyStreamLine(line);
      expect(ev).not.toBeNull();
      acc.ingest(ev!);
      if (ev!.event === "step_update" && ev!.state === "ACTIVE" && ev!.stepType === "tool") {
        const snap = acc.snapshot(1.5);
        expect(snap.phase).toBe("tool");
        expect(formatProgressText(snap)).toContain("Running run_command: git status");
      }
    }

    expect(acc.conversationId).toBe("dc6c43bb-b67c-4442-bd70-96b37b8738a4");
    expect(acc.model).toBe("gemini-4-carbon-low");
    expect(acc.toolsUsed).toEqual(["run_command"]);
    expect(acc.result?.status).toBe("SUCCESS");

    const rendered = formatToolResult({
      ok: true,
      binary: "/usr/bin/agy",
      conversationId: acc.conversationId,
      model: acc.model,
      cwd: acc.cwd,
      response: acc.result!.response,
      exitCode: 0,
      timedOut: false,
      aborted: false,
      durationSeconds: acc.result!.durationSeconds,
      numTurns: acc.result!.numTurns,
      toolsUsed: acc.toolsUsed,
      usage: acc.result!.usage,
      stderrTail: "",
    });
    expect(rendered).toContain("All clean.");
    expect(rendered).toContain("conversation_id=dc6c43bb-b67c-4442-bd70-96b37b8738a4");
    expect(rendered).toContain("tools_used=1");
    expect(rendered).toContain("cache_read=900");
  });
});

describe("parseSlashCommandArgs", () => {
  test("parses flags, --continue, and prompt", () => {
    const conv = "a309c123-a211-42da-b39a-9b9bef24cea4";
    const parsed = parseSlashCommandArgs(
      '--model=gemini-4-neon-high --mode plan --continue --sandbox "fix the parser"',
      conv
    );
    expect(parsed.model).toBe("gemini-4-neon-high");
    expect(parsed.mode).toBe("plan");
    expect(parsed.conversation_id).toBe(conv);
    expect(parsed.sandbox).toBe(true);
    expect(parsed.prompt).toBe("fix the parser");

    expect(() => parseSlashCommandArgs("--continue hello")).toThrow(/No previous/i);
    expect(() => parseSlashCommandArgs("--unknown foo")).toThrow(/Unknown/i);

    const noTimeout = parseSlashCommandArgs("--timeout 0 run tests");
    expect(noTimeout.timeout_seconds).toBe(0);
    expect(validateInvocationParams(noTimeout, tmpRoot).timeoutSeconds).toBe(0);

    const emptyTimeout = parseSlashCommandArgs('--timeout="" run tests');
    expect(() => validateInvocationParams(emptyTimeout, tmpRoot)).toThrow(/timeout_seconds/i);
  });
});

describe("runAgySubagent hermetic subprocess tests", () => {
  test("streams progress and returns structured success from a subprocess", async () => {
    const stub = path.join(tmpRoot, "fake-agy-ok.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '{"event":"init","conversation_id":"11111111-1111-4111-8111-111111111111","init":{"model":"gemini-4-neon-high","cwd":"%s","tools":["run_command"],"permission_mode":"auto"}}\\n' "$PWD"
printf '{"event":"step_update","step_update":{"conversation_id":"11111111-1111-4111-8111-111111111111","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"view_file","tool_info":{"name":"view_file","parameters":{"AbsolutePath":"/tmp/a.ts"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"11111111-1111-4111-8111-111111111111","step_index":1,"state":"DONE","step_type":"tool","tool_name":"view_file"}}\\n'
printf '%s\\n' '{"event":"result","result":{"conversation_id":"11111111-1111-4111-8111-111111111111","status":"SUCCESS","response":"Done via native tools.\\n","duration_seconds":1.2,"num_turns":1,"usage":{"input_tokens":500,"output_tokens":20,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":520}}}'
`
    );

    const progressPhases: string[] = [];
    const params = validateInvocationParams({ prompt: "check a.ts" }, tmpRoot);
    const summary = await runAgySubagent(params, {
      binary: stub,
      onProgress: (snap) => progressPhases.push(snap.phase),
    });

    expect(summary.ok).toBe(true);
    expect(summary.conversationId).toBe("11111111-1111-4111-8111-111111111111");
    expect(summary.toolsUsed).toEqual(["view_file"]);
    expect(summary.response).toBe("Done via native tools.\n");
    expect(progressPhases).toContain("tool");
  });

  test("propagates structured ERROR and stderr without swallowing failure", async () => {
    const stub = path.join(tmpRoot, "fake-agy-err.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
echo "plain stdout error line"
echo "diagnostic stderr line" >&2
printf '{"event":"result","result":{"conversation_id":"","status":"ERROR","response":"","error":"invalid model selection","duration_seconds":0,"num_turns":0,"finished_reason":"error"}}\\n'
exit 1
`
    );

    const params = validateInvocationParams({ prompt: "hello" }, tmpRoot);
    const summary = await runAgySubagent(params, { binary: stub });

    expect(summary.ok).toBe(false);
    expect(summary.exitCode).toBe(1);
    expect(summary.error).toContain("invalid model selection");
    expect(summary.stderrTail).toContain("diagnostic stderr line");
    expect(formatToolResult(summary)).toContain("Antigravity error: invalid model selection");
  });

  test("honors AbortSignal and terminates child process promptly", async () => {
    const stub = path.join(tmpRoot, "fake-agy-hang.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '{"event":"init","conversation_id":"22222222-2222-4222-8222-222222222222","init":{"model":"gemini-4-neon-high","cwd":"%s","tools":[],"permission_mode":"auto"}}\\n' "$PWD"
sleep 30
`
    );

    const controller = new AbortController();
    setTimeout(() => controller.abort(), 120);

    const params = validateInvocationParams({ prompt: "slow" }, tmpRoot);
    const summary = await runAgySubagent(params, {
      binary: stub,
      signal: controller.signal,
    });

    expect(summary.ok).toBe(false);
    expect(summary.aborted).toBe(true);
    expect(summary.error).toContain("Aborted");
  });

  test("fails closed if subprocess exits 0 without emitting a stream-json result event", async () => {
    const stub = path.join(tmpRoot, "fake-agy-noresult.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
echo "not valid stream json"
exit 0
`
    );

    const params = validateInvocationParams({ prompt: "hello" }, tmpRoot);
    const summary = await runAgySubagent(params, { binary: stub });

    expect(summary.ok).toBe(false);
    expect(summary.exitCode).toBe(0);
    expect(summary.error).toContain("without emitting a stream-json result event");
  });

  test("records timedOut=true while preserving agy's print_timeout error details", async () => {
    const stub = path.join(tmpRoot, "fake-agy-print-timeout.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '%s\\n' '{"event":"result","result":{"conversation_id":"44444444-4444-4444-8444-444444444444","status":"ERROR","response":"","error":"print timeout after 1m0s while the agent was waiting on 1 background task(s); the response may be incomplete; terminated 44444444-4444-4444-8444-444444444444/task-1","duration_seconds":60,"num_turns":1,"finished_reason":"print_timeout"}}'
exit 3
`
    );

    const params = validateInvocationParams({ prompt: "slow", timeout_seconds: 60 }, tmpRoot);
    const summary = await runAgySubagent(params, { binary: stub });

    expect(summary.ok).toBe(false);
    expect(summary.timedOut).toBe(true);
    expect(summary.exitCode).toBe(3);
    expect(summary.error).toContain("print timeout after 1m0s");
    expect(summary.error).toContain("task-1");
  });

  test("delivers oversized prompts (>120 KiB) via stdin NDJSON stream-json protocol", async () => {
    const stdinDump = path.join(tmpRoot, "stdin-prompt.jsonl");
    const argvDump = path.join(tmpRoot, "stdin-argv.txt");
    const stub = path.join(tmpRoot, "fake-agy-stdin.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '%s\\n' "$@" > "${argvDump}"
cat > "${stdinDump}"
printf '{"event":"init","conversation_id":"55555555-5555-4555-8555-555555555555","init":{"model":"gemini-4-neon","cwd":"%s","tools":[],"permission_mode":"auto"}}\\n' "$PWD"
printf '{"event":"step_update","step_update":{"conversation_id":"55555555-5555-4555-8555-555555555555","step_index":1,"state":"DONE","step_type":"agent_response","text_delta":"Compacted.","usage":{"input_tokens":50000,"output_tokens":10,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":50010}}}\\n'
printf '%s\\n' '{"event":"result","result":{"conversation_id":"55555555-5555-4555-8555-555555555555","status":"SUCCESS","response":"Compacted.","duration_seconds":1.0,"num_turns":1,"usage":{"input_tokens":50000,"output_tokens":10,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":50010}}}'
`
    );

    const hugePrompt = `START_${"Z".repeat(MAX_PROMPT_ARG_BYTES + 4096)}_END`;
    const params = validateInvocationParams({ prompt: hugePrompt }, tmpRoot);
    const summary = await runAgySubagent(params, { binary: stub });

    expect(summary.ok).toBe(true);
    expect(summary.response).toBe("Compacted.");
    const argvText = fs.readFileSync(argvDump, "utf8");
    expect(argvText).toContain("--input-format=stream-json");
    expect(argvText).not.toContain("--print=");
    const received = JSON.parse(fs.readFileSync(stdinDump, "utf8").trim());
    expect(received).toEqual({
      event: "user",
      message: { role: "user", content: hugePrompt },
    });
  });

  test("parses AGY_ERROR HTTP/canonical status from stderr", () => {
    expect(
      parseAgyErrorStatus('AGY_ERROR: {"http_status":429,"status":"RESOURCE_EXHAUSTED","retryable":true}\n')
    ).toBe(429);
    expect(parseAgyErrorStatus('AGY_ERROR: {"code":503,"short_error":"unavailable"}\n')).toBe(503);
    expect(parseAgyErrorStatus('AGY_ERROR: {"status":"UNAUTHENTICATED"}\n')).toBe(401);
    expect(parseAgyErrorStatus("plain stderr without structured error\n")).toBeUndefined();
    expect(parseAgyErrorStatus("AGY_ERROR: {not-valid-json\n")).toBeUndefined();
  });
});

describe("extractProviderPrompt, resolveProviderEffort & streamAntigravityProvider", () => {
  test("resolves OMP reasoning levels cleanly against each model's agy effort ladder", () => {
    const neon = ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-neon")!;
    const carbon = ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-carbon")!;
    const orch = ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-pro-orchestrator-neon")!;

    expect(ANTIGRAVITY_MODELS.length).toBe(8);
    expect(neon.reasoning).toBe(true);
    expect(neon.thinking?.efforts).toEqual(["low", "medium", "high", "xhigh"]);
    expect(carbon.thinking?.efforts).toEqual(["low", "medium", "high"]);
    expect(orch.reasoning).toBe(false);
    expect(orch.thinking).toBeUndefined();

    const makeModel = (m: (typeof ANTIGRAVITY_MODELS)[number]) => ({
      id: m.id,
      api: ANTIGRAVITY_PROVIDER_API,
      provider: ANTIGRAVITY_PROVIDER_ID,
      thinking: m.thinking,
    });

    expect(resolveProviderEffort(makeModel(neon), "xhigh")).toBe("xhigh");
    expect(resolveProviderEffort(makeModel(neon), "low")).toBe("low");
    expect(resolveProviderEffort(makeModel(neon), "minimal")).toBe("low");
    expect(resolveProviderEffort(makeModel(neon), "max")).toBe("xhigh");
    expect(resolveProviderEffort(makeModel(neon), undefined)).toBe("high");

    // Carbon maxes out at high; xhigh/max clamp cleanly instead of failing agy.
    expect(resolveProviderEffort(makeModel(carbon), "xhigh")).toBe("high");
    expect(resolveProviderEffort(makeModel(carbon), "medium")).toBe("medium");

    // Orchestrators do not support --effort and must omit it.
    expect(resolveProviderEffort(makeModel(orch), "high")).toBeUndefined();

    // Side-request effort overrides clamp to the model's lowest supported effort.
    expect(resolveProviderEffort(makeModel(neon), "xhigh", { minimizeEffort: true })).toBe("low");
    expect(resolveProviderEffort(makeModel(carbon), "high", { disableReasoning: true })).toBe("low");
    expect(resolveProviderEffort(makeModel(orch), "high", { minimizeEffort: true })).toBeUndefined();

    // Side-request option classification matches OMP's runEphemeralTurn & handoff flags.
    expect(isSideRequestOptions({ sessionId: "abc:side:1" })).toBe(true);
    expect(isSideRequestOptions({ parentSessionId: "abc" })).toBe(true);
    expect(isSideRequestOptions({ initiatorOverride: "agent" })).toBe(true);
    expect(isSideRequestOptions({ sessionId: "abc" })).toBe(false);
  });

  test("strips system-reminder/custom messages and resumes native agy conversationId", () => {
    const fresh = extractProviderPrompt([
      { role: "custom", content: "<system-reminder>call todo first</system-reminder>" },
      {
        role: "user",
        content: [
          { type: "text", text: "<system-reminder>hidden</system-reminder>Inspect foo.ts" },
        ],
      },
    ]);
    expect(fresh).toEqual({ prompt: "Inspect foo.ts" });

    const convId = "11111111-1111-4111-8111-111111111111";
    const resumed = extractProviderPrompt([
      { role: "user", content: "First turn" },
      {
        role: "assistant",
        content: [{ type: "text", text: "First reply" }],
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
      { role: "custom", content: "ignored prelude" },
      { role: "user", content: "Second turn" },
    ]);
    expect(resumed).toEqual({ prompt: "Second turn", conversationId: convId });

    // Developer continuation turns (e.g. unexpected-stop-retry) resume without throwing.
    const devContinuation = extractProviderPrompt([
      { role: "user", content: "Deploy main" },
      {
        role: "assistant",
        content: [{ type: "text", text: "Starting..." }],
        stopReason: "stop",
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
      { role: "developer", content: "Continue and finish the deployment." },
    ]);
    expect(devContinuation).toEqual({
      prompt: "Continue and finish the deployment.",
      conversationId: convId,
    });

    // Post-error retry skips failed assistant turn as turn boundary while keeping conversationId.
    const postErrorRetry = extractProviderPrompt([
      { role: "user", content: "First turn" },
      {
        role: "assistant",
        content: [{ type: "text", text: "Done" }],
        stopReason: "stop",
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
      { role: "user", content: "Run tests" },
      {
        role: "assistant",
        content: [{ type: "text", text: "Partial" }],
        stopReason: "error",
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
    ]);
    expect(postErrorRetry).toEqual({ prompt: "Run tests", conversationId: convId });

    // First-turn retry after error preserves created conversationId without re-inlining handoff.
    const firstTurnRetry = extractProviderPrompt([
      { role: "user", content: "Earlier Claude turn" },
      { role: "assistant", content: [{ type: "text", text: "Earlier Claude reply" }] },
      { role: "user", content: "Take over now" },
      {
        role: "assistant",
        content: [],
        stopReason: "aborted",
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
    ]);
    expect(firstTurnRetry).toEqual({ prompt: "Take over now", conversationId: convId });

    // Switching agy -> another model -> agy includes the other model's intermediate replies.
    const sandwich = extractProviderPrompt([
      { role: "user", content: "Start in agy" },
      {
        role: "assistant",
        content: [{ type: "text", text: "Agy reply" }],
        stopReason: "stop",
        providerPayload: { type: "antigravityHeadless", conversationId: convId },
      },
      { role: "user", content: "Ask Claude" },
      { role: "assistant", content: [{ type: "text", text: "Claude found bug in foo.ts" }] },
      { role: "user", content: "Back to agy: fix it" },
    ]);
    expect(sandwich.conversationId).toBe(convId);
    expect(sandwich.prompt).toContain("Claude found bug in foo.ts");
    expect(sandwich.prompt).toContain("Back to agy: fix it");

    // Isolated side requests (recap / composer-prediction) never resume the live conversationId.
    const isolated = extractProviderPrompt(
      [
        { role: "user", content: "Deploy main" },
        {
          role: "assistant",
          content: [{ type: "text", text: "Deployed commit abc123." }],
          stopReason: "stop",
          providerPayload: { type: "antigravityHeadless", conversationId: convId },
        },
        { role: "user", content: "<recap>Summarize current goal.</recap>" },
      ],
      { isolateConversation: true }
    );
    expect(isolated.conversationId).toBeUndefined();
    expect(isolated.prompt).toContain("Deployed commit abc123.");
    expect(isolated.prompt).toContain("<recap>Summarize current goal.</recap>");

    const handoff = extractProviderPrompt([
      { role: "user", content: "Earlier question" },
      { role: "assistant", content: [{ type: "text", text: "Answer from Claude" }] },
      { role: "user", content: "Now continue in Antigravity" },
    ]);
    expect(handoff.conversationId).toBeUndefined();
    expect(handoff.prompt).toContain("Earlier question");
    expect(handoff.prompt).toContain("Answer from Claude");
    expect(handoff.prompt).toContain("Now continue in Antigravity");
  });

  test("streams native agy tool progress + text deltas without forwarding OMP systemPrompt/tools or emitting toolCalls", async () => {
    const argvDump = path.join(tmpRoot, "provider-argv.txt");
    const stub = path.join(tmpRoot, "fake-agy-provider.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '%s\\n' "$@" > "${argvDump}"
printf '{"event":"init","conversation_id":"33333333-3333-4333-8333-333333333333","init":{"model":"gemini-4-neon-high","cwd":"%s","tools":["run_command"],"permission_mode":"always-proceed"}}\\n' "$PWD"
printf '{"event":"step_update","step_update":{"conversation_id":"33333333-3333-4333-8333-333333333333","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"ls"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"33333333-3333-4333-8333-333333333333","step_index":1,"state":"DONE","step_type":"tool","tool_name":"run_command"}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"33333333-3333-4333-8333-333333333333","step_index":2,"state":"ACTIVE","step_type":"agent_response","text_delta":"Hello "}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"33333333-3333-4333-8333-333333333333","step_index":2,"state":"DONE","step_type":"agent_response","text_delta":"world"}}\\n'
printf '%s\\n' '{"event":"result","result":{"conversation_id":"33333333-3333-4333-8333-333333333333","status":"SUCCESS","response":"Hello world","duration_seconds":1.0,"num_turns":1,"usage":{"input_tokens":1000,"output_tokens":10,"thinking_tokens":5,"cache_read_tokens":800,"total_tokens":1010}}}'
`
    );

    const stream = streamAntigravityProvider(
      {
        id: "gemini-4-neon",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      {
        // Huge 300 KB OMP systemPrompt and OMP tools must NEVER be forwarded to agy.
        systemPrompt: ["X".repeat(300_000)],
        tools: [{ name: "bash", description: "omp bash" }],
        messages: [{ role: "user", content: "Say hello" }],
      },
      {
        cwd: tmpRoot,
        reasoning: "xhigh",
        binary: stub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );

    const eventTypes: string[] = [];
    for await (const ev of stream) {
      eventTypes.push(ev.type);
    }
    const finalMsg = await stream.result();

    expect(eventTypes).toContain("start");
    expect(eventTypes).toContain("thinking_delta");
    expect(eventTypes).toContain("text_delta");
    expect(eventTypes.at(-1)).toBe("done");
    expect(eventTypes.some((t) => t.startsWith("toolcall"))).toBe(false);

    expect(finalMsg.stopReason).toBe("stop");
    expect(finalMsg.providerPayload).toEqual({
      type: "antigravityHeadless",
      conversationId: "33333333-3333-4333-8333-333333333333",
    });
    expect(finalMsg.content).toEqual([
      { type: "thinking", thinking: "[agy: run_command] ls\n" },
      { type: "text", text: "Hello world" },
    ]);
    expect(finalMsg.usage.input).toBe(1000);
    expect(finalMsg.usage.output).toBe(10);
    expect(finalMsg.usage.cacheRead).toBe(800);
    expect(finalMsg.usage.reasoningTokens).toBe(5);
    expect(finalMsg.usage.cost.total).toBe(0);
    expect(finalMsg.usage.contextTokens).toBe(1810);
    expect(typeof finalMsg.duration).toBe("number");
    expect(typeof finalMsg.ttft).toBe("number");

    const passedArgv = fs.readFileSync(argvDump, "utf8");
    expect(passedArgv).toContain("--print=Say hello");
    expect(passedArgv).toContain("--model=gemini-4-neon");
    expect(passedArgv).toContain("--effort=xhigh");
    expect(passedArgv).not.toContain("--print-timeout");
    expect(passedArgv).not.toContain("XXXX");
    expect(passedArgv).not.toContain("--gemini-dir");
    expect(passedArgv).not.toContain("--ide-mcp-port");
    expect(passedArgv).not.toContain("bridge");
  });

  test("reports per-turn usage and final-step contextTokens (not multi-turn cumulative result.usage)", async () => {
    const stub = path.join(tmpRoot, "fake-agy-multistep-usage.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '{"event":"init","conversation_id":"66666666-6666-4666-8666-666666666666","init":{"model":"gemini-4-neon","cwd":"%s","tools":["run_command"],"permission_mode":"auto"}}\\n' "$PWD"
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":10,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"just test"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":10,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"just test"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":10,"state":"DONE","step_type":"tool","tool_name":"run_command","usage":{"input_tokens":5000,"output_tokens":100,"thinking_tokens":20,"cache_read_tokens":140000,"total_tokens":5100}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":11,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"just test"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":12,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"just test"}}}}\\n'
printf '{"event":"step_update","step_update":{"conversation_id":"66666666-6666-4666-8666-666666666666","step_index":13,"state":"DONE","step_type":"agent_response","text_delta":"All tests green.","usage":{"input_tokens":2500,"output_tokens":50,"thinking_tokens":10,"cache_read_tokens":160000,"total_tokens":2550}}}\\n'
printf '%s\\n' '{"event":"result","result":{"conversation_id":"66666666-6666-4666-8666-666666666666","status":"SUCCESS","response":"All tests green.","duration_seconds":420.0,"num_turns":5,"usage":{"input_tokens":450000,"output_tokens":35000,"thinking_tokens":17000,"cache_read_tokens":8800000,"total_tokens":485000}}}'
`
    );

    const stream = streamAntigravityProvider(
      {
        id: "gemini-4-neon",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      {
        messages: [
          { role: "user", content: "earlier" },
          {
            role: "assistant",
            content: [{ type: "text", text: "done" }],
            stopReason: "stop",
            providerPayload: {
              type: "antigravityHeadless",
              conversationId: "66666666-6666-4666-8666-666666666666",
            },
          },
          { role: "user", content: "run tests again" },
        ],
      },
      {
        cwd: tmpRoot,
        binary: stub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );

    for await (const _ev of stream) {
      // drain
    }
    const finalMsg = await stream.result();

    // Per-turn usage sums only steps 10 + 13 (NOT the 8.8M conversation-cumulative result.usage).
    expect(finalMsg.usage.input).toBe(7500);
    expect(finalMsg.usage.output).toBe(150);
    expect(finalMsg.usage.cacheRead).toBe(300000);
    expect(finalMsg.usage.reasoningTokens).toBe(30);
    expect(finalMsg.usage.totalTokens).toBe(307650);
    // contextTokens reflects ONLY the final step's window occupancy (2500 + 160000 + 50), not 8.8M!
    expect(finalMsg.usage.contextTokens).toBe(162550);
    expect(finalMsg.usage.cost.total).toBe(0);

    // Duplicate ACTIVE update on step 10 is deduplicated; consecutive repeats get (×2)/(×3).
    expect(finalMsg.content).toEqual([
      {
        type: "thinking",
        thinking:
          "[agy: run_command] just test\n[agy: run_command] just test (×2)\n[agy: run_command] just test (×3)\n",
      },
      { type: "text", text: "All tests green." },
    ]);

    // Resumed failed turn with zero completed step_update usage must NOT leak prior turns' 8.8M cumulative usage.
    const failZeroStepStub = path.join(tmpRoot, "fake-agy-resumed-fail.sh");
    makeExecutable(
      failZeroStepStub,
      `#!/usr/bin/env bash
printf '%s\\n' '{"event":"result","result":{"conversation_id":"66666666-6666-4666-8666-666666666666","status":"ERROR","response":"","error":"upstream error","duration_seconds":2,"num_turns":5,"usage":{"input_tokens":450000,"output_tokens":35000,"thinking_tokens":17000,"cache_read_tokens":8800000,"total_tokens":485000}}}'
exit 3
`
    );
    const failStream = streamAntigravityProvider(
      {
        id: "gemini-4-neon",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      {
        messages: [
          { role: "user", content: "earlier" },
          {
            role: "assistant",
            content: [{ type: "text", text: "done" }],
            stopReason: "stop",
            providerPayload: {
              type: "antigravityHeadless",
              conversationId: "66666666-6666-4666-8666-666666666666",
            },
          },
          { role: "user", content: "retry" },
        ],
      },
      {
        cwd: tmpRoot,
        binary: failZeroStepStub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );
    for await (const _ev of failStream) {
      // drain
    }
    const failMsg = await failStream.result();
    expect(failMsg.stopReason).toBe("error");
    expect(failMsg.usage.totalTokens).toBe(0);
    expect(failMsg.usage.contextTokens).toBeUndefined();
  });

  test("isolates OMP side requests (no --conversation resume, low effort, plan mode when tools=none) and preserves providerPayload on init before abort", async () => {
    const argvDump = path.join(tmpRoot, "side-argv.txt");
    const stub = path.join(tmpRoot, "fake-agy-side.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
printf '%s\\n' "$@" > "${argvDump}"
printf '{"event":"init","conversation_id":"77777777-7777-4777-8777-777777777777","init":{"model":"gemini-4-neon","cwd":"%s","tools":[],"permission_mode":"plan"}}\\n' "$PWD"
printf '%s\\n' '{"event":"result","result":{"conversation_id":"77777777-7777-4777-8777-777777777777","status":"SUCCESS","response":"merge it","duration_seconds":0.5,"num_turns":1,"usage":{"input_tokens":500,"output_tokens":3,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":503}}}'
`
    );

    const liveConvId = "11111111-1111-4111-8111-111111111111";
    const sideStream = streamAntigravityProvider(
      {
        id: "gemini-4-neon",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      {
        messages: [
          { role: "user", content: "Open PR" },
          {
            role: "assistant",
            content: [{ type: "text", text: "Opened PR #1011." }],
            stopReason: "stop",
            providerPayload: { type: "antigravityHeadless", conversationId: liveConvId },
          },
          { role: "user", content: "<composer-prediction>Predict next message</composer-prediction>" },
        ],
      },
      {
        cwd: tmpRoot,
        reasoning: "xhigh",
        minimizeEffort: true,
        toolChoice: "none",
        sessionId: "sess-1:side:4",
        parentSessionId: "sess-1",
        binary: stub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );

    for await (const _ev of sideStream) {
      // drain
    }
    const sideMsg = await sideStream.result();
    expect(sideMsg.stopReason).toBe("stop");
    expect(sideMsg.providerPayload).toBeUndefined();

    const sideArgv = fs.readFileSync(argvDump, "utf8");
    expect(sideArgv).not.toContain("--conversation=");
    expect(sideArgv).toContain("--effort=low");
    expect(sideArgv).toContain("--mode=plan");

    // Verify providerPayload is populated on init BEFORE an abort ends the turn.
    const hangStub = path.join(tmpRoot, "fake-agy-init-abort.sh");
    makeExecutable(
      hangStub,
      `#!/usr/bin/env bash
printf '{"event":"init","conversation_id":"88888888-8888-4888-8888-888888888888","init":{"model":"gemini-4-neon","cwd":"%s","tools":[],"permission_mode":"auto"}}\\n' "$PWD"
printf '{"event":"step_update","step_update":{"conversation_id":"88888888-8888-4888-8888-888888888888","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"sleep 30"}}}}\\n'
sleep 30
`
    );

    const ac = new AbortController();
    const abortStream = streamAntigravityProvider(
      {
        id: "gemini-4-neon",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      { messages: [{ role: "user", content: "long command" }] },
      {
        cwd: tmpRoot,
        signal: ac.signal,
        binary: hangStub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );

    let seenPayloadBeforeAbort: unknown;
    for await (const ev of abortStream) {
      if (ev.type === "thinking_delta") {
        seenPayloadBeforeAbort = ev.partial.providerPayload;
        ac.abort();
      }
    }
    expect(seenPayloadBeforeAbort).toEqual({
      type: "antigravityHeadless",
      conversationId: "88888888-8888-4888-8888-888888888888",
    });
  });

  test("emits error terminal event with parsed AGY_ERROR errorStatus when agy fails", async () => {
    const stub = path.join(tmpRoot, "fake-agy-provider-fail.sh");
    makeExecutable(
      stub,
      `#!/usr/bin/env bash
echo 'AGY_ERROR: {"http_status":429,"status":"RESOURCE_EXHAUSTED","retryable":true}' >&2
printf '%s\\n' '{"event":"result","result":{"conversation_id":"","status":"ERROR","response":"","error":"rate limited","duration_seconds":0,"num_turns":0}}'
exit 3
`
    );

    const stream = streamAntigravityProvider(
      {
        id: "gemini-4-neon-high",
        api: ANTIGRAVITY_PROVIDER_API,
        provider: ANTIGRAVITY_PROVIDER_ID,
      },
      { messages: [{ role: "user", content: "hi" }] },
      {
        cwd: tmpRoot,
        binary: stub,
        env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
      }
    );

    const events: string[] = [];
    for await (const ev of stream) {
      events.push(ev.type);
    }
    const finalMsg = await stream.result();
    expect(events.at(-1)).toBe("error");
    expect(finalMsg.stopReason).toBe("error");
    expect(finalMsg.errorMessage).toContain("rate limited");
    expect(finalMsg.errorStatus).toBe(429);
    expect(finalMsg.usage.cost.total).toBe(0);
  });
});

describe("antigravitySubagentExtension OMP wiring", () => {
  test("registers compliant antigravity provider, active tool, /agy command, and unregisters antigravity-cli", async () => {
    const handlers = new Map<
      string,
      Array<(event?: unknown, ctx?: OmpExtensionContext) => unknown>
    >();
    const tools = new Map<string, Record<string, unknown>>();
    const commands = new Map<string, Record<string, unknown>>();
    const providers = new Map<string, Record<string, unknown>>();
    const unregistered: string[] = [];

    const stubTypebox = {
      Object: (props: Record<string, unknown>) => ({ type: "object", props }),
      String: (opts?: Record<string, unknown>) => ({ type: "string", opts }),
      Number: (opts?: Record<string, unknown>) => ({ type: "number", opts }),
      Boolean: (opts?: Record<string, unknown>) => ({ type: "boolean", opts }),
      Array: (item: unknown) => ({ type: "array", item }),
      Optional: (schema: unknown) => ({ optional: true, schema }),
      Union: (variants: unknown[]) => ({ union: variants }),
      Literal: (value: string) => ({ literal: value }),
    };

    await antigravitySubagentExtension({
      typebox: { Type: stubTypebox },
      on: (event, handler) => {
        const list = handlers.get(event) ?? [];
        list.push(handler);
        handlers.set(event, list);
      },
      registerTool: (def) => {
        tools.set(String(def.name), def);
      },
      registerCommand: (name, def) => {
        commands.set(name, def);
      },
      registerProvider: (name, cfg) => {
        providers.set(name, cfg);
      },
      unregisterProvider: (name) => {
        unregistered.push(name);
      },
    });

    expect(providers.has(ANTIGRAVITY_PROVIDER_ID)).toBe(true);
    const prov = providers.get(ANTIGRAVITY_PROVIDER_ID)!;
    expect(prov.api).toBe(ANTIGRAVITY_PROVIDER_API);
    expect(prov.apiKey).toBe("native-agy-auth");
    expect(prov.oauth).toBeUndefined();
    expect(prov.compat).toEqual({ officialEndpoint: true });
    expect(prov.models).toBe(ANTIGRAVITY_MODELS);
    expect(typeof prov.streamSimple).toBe("function");

    expect(tools.has("antigravity")).toBe(true);
    expect(tools.get("antigravity")?.defaultInactive).toBeUndefined();
    expect(commands.has("agy")).toBe(true);
    expect(handlers.has("session_shutdown")).toBe(true);

    // Firing session_start must unregister the built-in non-compliant model proxy provider.
    for (const fn of handlers.get("session_start") ?? []) {
      fn();
    }
    expect(unregistered).toEqual(["antigravity-cli"]);

    // Tool execute rejects bridge agent cleanly without launching a process.
    const execute = tools.get("antigravity")?.execute as (
      id: string,
      params: Record<string, unknown>,
      signal: AbortSignal | undefined,
      onUpdate: undefined,
      ctx: { cwd: string }
    ) => Promise<{ content: Array<{ type: string; text: string }>; isError?: boolean }>;

    const res = await execute(
      "call-1",
      { prompt: "test", agent: "bridge" },
      undefined,
      undefined,
      { cwd: tmpRoot }
    );
    expect(res.isError).toBe(true);
    expect(res.content[0]?.text).toContain("bridge");
  });
});

/**
 * Mock `agy acp --stdio` reporting a `session/new` model catalog. MOCK_CATALOG selects the
 * account shape (`enterprise` mirrors a Gemini Enterprise seat, `consumer` a free account);
 * MOCK_DISCOVERY_MODE=stall never answers `session/new`, `exit` dies before `initialize`.
 */
function createDiscoveryMockAcpBinary(filePath: string): void {
  makeExecutable(
    filePath,
    `#!/usr/bin/env bun
import * as fs from "node:fs";

const logFile = process.env.MOCK_DISCOVERY_LOG;
function log(obj: Record<string, unknown>) {
  if (logFile) fs.appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...obj }) + "\\n");
}
log({ event: "spawn", argv: process.argv.slice(2) });
if (process.env.MOCK_DISCOVERY_MODE === "exit") {
  process.stderr.write("not signed in\\n");
  process.exit(3);
}

const variants = (id: string, name: string, efforts: string[]) =>
  efforts.map((e) => ({ modelId: id + "-" + e, name: name + " (" + e[0].toUpperCase() + e.slice(1) + ")" }));
const catalogs: Record<string, Record<string, unknown>> = {
  enterprise: {
    models: {
      currentModelId: "gemini-4-carbon-medium",
      availableModels: [
        ...variants("gemini-4-carbon", "Gemini 4 Carbon", ["medium", "high", "low"]),
        ...variants("gemini-4-neon", "Gemini 4 Neon", ["high", "xhigh", "medium", "low"]),
        ...variants("gemini-4-hydrogen", "Gemini 4 Hydrogen", ["high", "medium", "low"]),
        ...variants("gemini-4-argon", "Gemini 4 Argon", ["medium", "high", "low"]),
        { modelId: "gemini-pro-orchestrator", name: "Orchestrator" },
      ],
    },
    configOptions: [
      {
        id: "model",
        currentValue: "gemini-4-carbon",
        options: [
          { value: "gemini-4-carbon", name: "Gemini 4 Carbon" },
          { value: "gemini-4-neon", name: "Gemini 4 Neon" },
          { value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" },
          { value: "gemini-4-argon", name: "Gemini 4 Argon" },
          { value: "gemini-pro-orchestrator", name: "Orchestrator" },
        ],
      },
      { id: "thought_level", currentValue: "medium", options: [{ value: "low" }, { value: "medium" }, { value: "high" }] },
    ],
  },
  consumer: {
    models: { currentModelId: "gemini-4-hydrogen", availableModels: [] },
    configOptions: [
      { id: "model", currentValue: "gemini-4-hydrogen", options: [{ value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" }] },
    ],
  },
  empty: { models: { availableModels: [] }, configOptions: [] },
};

function writeOut(obj: Record<string, unknown>) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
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
    const msg = JSON.parse(line) as Record<string, unknown>;
    log({ event: "rpc", method: msg.method, params: msg.params });
    if (msg.method === "initialize") {
      writeOut({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentCapabilities: {} } });
    } else if (msg.method === "session/new") {
      if (process.env.MOCK_DISCOVERY_MODE === "stall") continue;
      const catalog = catalogs[process.env.MOCK_CATALOG ?? "enterprise"];
      writeOut({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "11111111-2222-4333-8444-555555555555", ...catalog } });
    } else if (msg.method === "session/close") {
      writeOut({ jsonrpc: "2.0", id: msg.id, result: {} });
    }
  }
});
`
  );
}

describe("agy model discovery", () => {
  const setup = (name: string, extra: Record<string, string> = {}) => {
    const dir = path.join(tmpRoot, `discovery-${name}`);
    const binary = path.join(dir, "mock-agy");
    createDiscoveryMockAcpBinary(binary);
    const logFile = path.join(dir, "wire.ndjson");
    const env: Record<string, string | undefined> = {
      ...process.env,
      XDG_CACHE_HOME: path.join(dir, "cache"),
      MOCK_DISCOVERY_LOG: logFile,
      ...extra,
    };
    const readLog = (): Array<Record<string, unknown>> =>
      fs.existsSync(logFile)
        ? fs.readFileSync(logFile, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
        : [];
    return { binary, env, readLog };
  };

  const isAlive = (pid: number) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };

  test("discovered enterprise catalog replaces the static roster with per-model efforts", async () => {
    const { binary, env, readLog } = setup("enterprise");
    const models = await discoverAntigravityModels({ binary, env });

    expect(models.map((m) => m.id)).toEqual([
      "gemini-4-carbon",
      "gemini-4-neon",
      "gemini-4-hydrogen",
      "gemini-4-argon",
      "gemini-pro-orchestrator",
    ]);
    const byId = new Map(models.map((m) => [m.id, m]));
    expect(byId.get("gemini-4-neon")?.thinking?.efforts).toEqual(["low", "medium", "high", "xhigh"]);
    // The account offers hydrogen without xhigh, unlike the static catalog entry.
    expect(byId.get("gemini-4-hydrogen")?.thinking?.efforts).toEqual(["low", "medium", "high"]);
    // Argon is not in the static catalog: reported name, variant efforts, default limits.
    expect(byId.get("gemini-4-argon")).toMatchObject({
      name: "Gemini 4 Argon",
      reasoning: true,
      thinking: { efforts: ["low", "medium", "high"], defaultLevel: "high" },
      contextWindow: 1_000_000,
      maxTokens: 65_536,
    });
    const orchestrator = byId.get("gemini-pro-orchestrator");
    expect(orchestrator?.reasoning).toBe(false);
    expect(orchestrator?.thinking).toBeUndefined();

    const log = readLog();
    const spawn = log.find((e) => e.event === "spawn");
    expect(spawn?.argv).toEqual(["acp", "--stdio"]);
    const methods = log.filter((e) => e.event === "rpc").map((e) => e.method);
    expect(methods).toEqual(["initialize", "session/new", "session/close"]);
    const sessionNew = log.find((e) => e.method === "session/new");
    expect((sessionNew?.params as Record<string, unknown>).mcpServers).toEqual([]);
    expect(isAlive(Number(spawn?.pid))).toBe(false);
  });

  test("serves the cached catalog within the TTL without spawning agy, then refreshes", async () => {
    const { binary, env, readLog } = setup("cache");
    const t0 = 1_000_000;
    await discoverAntigravityModels({ binary, env, now: t0 });
    expect(fs.existsSync(resolveModelCatalogCachePath(env))).toBe(true);

    const cached = await discoverAntigravityModels({ binary, env, now: t0 + MODEL_CATALOG_CACHE_TTL_MS - 1 });
    expect(cached.map((m) => m.id)).toContain("gemini-4-argon");
    expect(readLog().filter((e) => e.event === "spawn")).toHaveLength(1);

    // A different agy binary (e.g. an upgrade) never reuses the cache.
    const otherBinary = path.join(path.dirname(binary), "mock-agy-2");
    fs.copyFileSync(binary, otherBinary);
    await discoverAntigravityModels({ binary: otherBinary, env, now: t0 + 1 });
    expect(readLog().filter((e) => e.event === "spawn")).toHaveLength(2);

    await discoverAntigravityModels({ binary: otherBinary, env, now: t0 + 1 + MODEL_CATALOG_CACHE_TTL_MS });
    expect(readLog().filter((e) => e.event === "spawn")).toHaveLength(3);
  });

  test("consumer catalog lists only what the account offers", async () => {
    const { binary, env } = setup("consumer", { MOCK_CATALOG: "consumer" });
    const models = await discoverAntigravityModels({ binary, env });
    expect(models.map((m) => m.id)).toEqual(["gemini-4-hydrogen"]);
    // No variants reported: the known id keeps its static effort metadata.
    expect(models[0]?.thinking?.efforts).toEqual(
      ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-hydrogen")?.thinking?.efforts
    );
  });

  test("rejects without caching when agy fails, stalls, or reports no models", async () => {
    const exited = setup("exit", { MOCK_DISCOVERY_MODE: "exit" });
    await expect(discoverAntigravityModels({ binary: exited.binary, env: exited.env })).rejects.toThrow();
    expect(fs.existsSync(resolveModelCatalogCachePath(exited.env))).toBe(false);

    const empty = setup("empty", { MOCK_CATALOG: "empty" });
    await expect(discoverAntigravityModels({ binary: empty.binary, env: empty.env })).rejects.toThrow(
      /no models/
    );
    expect(fs.existsSync(resolveModelCatalogCachePath(empty.env))).toBe(false);

    const stalled = setup("stall", { MOCK_DISCOVERY_MODE: "stall" });
    const started = Date.now();
    await expect(
      discoverAntigravityModels({ binary: stalled.binary, env: stalled.env, timeoutMs: 400 })
    ).rejects.toThrow(/timed out/);
    expect(Date.now() - started).toBeLessThan(5_000);
    const pid = Number(stalled.readLog().find((e) => e.event === "spawn")?.pid);
    expect(isAlive(pid)).toBe(false);
  });

  test("extension registers the static roster and warns when discovery fails", async () => {
    const saved = { flag: process.env.OMP_AGY_DISCOVER_MODELS, bin: process.env.AGY_BIN };
    process.env.OMP_AGY_DISCOVER_MODELS = "1";
    process.env.AGY_BIN = path.join(tmpRoot, "missing-agy");
    const providers = new Map<string, Record<string, unknown>>();
    const warnings: string[] = [];
    try {
      await antigravitySubagentExtension({
        typebox: {
          Type: {
            Object: () => ({}),
            String: () => ({}),
            Number: () => ({}),
            Boolean: () => ({}),
            Array: () => ({}),
            Optional: () => ({}),
            Union: () => ({}),
            Literal: () => ({}),
          },
        },
        on: () => {},
        registerTool: () => {},
        registerCommand: () => {},
        registerProvider: (name, cfg) => {
          providers.set(name, cfg);
        },
        logger: { warn: (message) => warnings.push(message) },
      });
    } finally {
      process.env.OMP_AGY_DISCOVER_MODELS = saved.flag;
      if (saved.bin === undefined) {
        delete process.env.AGY_BIN;
      } else {
        process.env.AGY_BIN = saved.bin;
      }
    }
    expect(providers.get(ANTIGRAVITY_PROVIDER_ID)?.models).toBe(ANTIGRAVITY_MODELS);
    expect(warnings).toHaveLength(1);
  });

  test("catalog without a model config option groups availableModels variants", () => {
    const models = buildAntigravityModelsFromCatalog({
      configOptions: [
        { id: "thought_level", options: [{ value: "high" }, { value: "low" }, { value: "turbo" }] },
      ],
      availableModels: [
        { modelId: "gemini-9-xenon-low", name: "Gemini 9 Xenon (Low)" },
        { modelId: "gemini-9-xenon-max", name: "Gemini 9 Xenon (Max)" },
        { modelId: "gemini-9-krypton", name: "Gemini 9 Krypton" },
      ],
    });
    expect(models).toEqual([
      expect.objectContaining({
        id: "gemini-9-xenon",
        name: "Gemini 9 Xenon",
        thinking: expect.objectContaining({ efforts: ["low", "max"], defaultLevel: "max" }),
      }),
      expect.objectContaining({ id: "gemini-9-krypton", name: "Gemini 9 Krypton", reasoning: false }),
    ]);

    // Unknown id with no variants at all: efforts from the reported thought_level options.
    const [unknown] = buildAntigravityModelsFromCatalog({
      configOptions: [
        { id: "model", options: [{ value: "gemini-9-xenon" }] },
        { id: "thought_level", options: [{ value: "high" }, { value: "low" }, { value: "turbo" }] },
      ],
      availableModels: [],
    });
    expect(unknown).toMatchObject({
      id: "gemini-9-xenon",
      name: "gemini-9-xenon",
      thinking: { efforts: ["low", "high"], defaultLevel: "high" },
      contextWindow: 1_000_000,
      maxTokens: 65_536,
    });

    // availableModels listing only bare ids carries no effort information: known ids keep
    // their static efforts, unknown ids use thought_level.
    const bareOnly = buildAntigravityModelsFromCatalog({
      configOptions: [
        { id: "model", options: [{ value: "gemini-4-neon" }, { value: "gemini-9-xenon" }] },
        { id: "thought_level", options: [{ value: "low" }, { value: "high" }] },
      ],
      availableModels: [{ modelId: "gemini-4-neon" }, { modelId: "gemini-9-xenon" }],
    });
    expect(bareOnly.map((m) => m.thinking?.efforts)).toEqual([
      ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-neon")?.thinking?.efforts,
      ["low", "high"],
    ]);
  });
});

function createProviderMockAcpBinary(filePath: string): void {
  makeExecutable(
    filePath,
    `#!/usr/bin/env bun
import * as fs from "node:fs";
import * as crypto from "node:crypto";

const logFile = process.env.MOCK_PROVIDER_LOG;
function log(obj: Record<string, unknown>) {
  if (!logFile) return;
  fs.appendFileSync(logFile, JSON.stringify({ pid: process.pid, ...obj }) + "\\n");
}

log({
  event: "spawn",
  argv: process.argv.slice(2),
  envHasMcpJson: process.env.OMP_AGY_MCP_SERVERS_JSON !== undefined,
  envHasTransport: process.env.OMP_AGY_TRANSPORT !== undefined,
  envHasPerms: process.env.OMP_AGY_ACP_PERMISSIONS !== undefined,
});

const serverReqResolvers = new Map<string | number, (msg: Record<string, unknown>) => void>();
let srvId = 100;
function writeOut(obj: Record<string, unknown>) {
  process.stdout.write(JSON.stringify(obj) + "\\n");
}
function sendServerRequest(method: string, params: Record<string, unknown>) {
  const id = ++srvId;
  return new Promise<Record<string, unknown>>((resolve) => {
    serverReqResolvers.set(id, resolve);
    writeOut({ jsonrpc: "2.0", id, method, params });
  });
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
    const msg = JSON.parse(line) as Record<string, unknown>;
    if (msg.id !== undefined && msg.method === undefined) {
      const r = serverReqResolvers.get(msg.id as string | number);
      if (r) {
        serverReqResolvers.delete(msg.id as string | number);
        r(msg);
      }
      continue;
    }
    void handle(msg);
  }
});

const sessions = new Map<string, { model: string; thought: string | undefined; mode: string }>();
function cfg(st: { model: string; thought: string | undefined; mode: string }) {
  const arr: Array<Record<string, unknown>> = [
    { id: "model", currentValue: st.model },
    { id: "mode", currentValue: st.mode },
  ];
  if (!st.model.includes("orchestrator")) {
    arr.push({ id: "thought_level", currentValue: st.thought ?? "high" });
  }
  return arr;
}

async function handle(msg: Record<string, unknown>) {
  const method = String(msg.method ?? "");
  const id = msg.id;
  const params = (msg.params ?? {}) as Record<string, unknown>;
  log({ event: "rpc", method, params });

  if (method === "initialize") {
    writeOut({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: 1,
        agentInfo: { name: "Mock Provider ACP", version: "1.5.23" },
        agentCapabilities: { loadSession: true, sessionCapabilities: { resume: {}, close: {} } },
      },
    });
    return;
  }
  if (method === "session/new") {
    const sid = crypto.randomUUID();
    const st = { model: "gemini-4-neon", thought: "high", mode: "default" };
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: { sessionId: sid, configOptions: cfg(st) } });
    return;
  }
  if (method === "session/resume") {
    const sid = String(params.sessionId ?? "");
    if (sid === "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa") {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: \`Failed to read session \${sid}; retry, or load it with session/load\` },
      });
      return;
    }
    if (sid === "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb") {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32002, message: \`Session not found: \${sid}\` },
      });
      return;
    }
    const st = { model: "gemini-4-neon", thought: "high", mode: "default" };
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: { sessionId: sid, configOptions: cfg(st) } });
    return;
  }
  if (method === "session/set_config_option") {
    const sid = String(params.sessionId ?? "");
    const st = sessions.get(sid) ?? { model: "gemini-4-neon", thought: "high", mode: "default" };
    if (params.configId === "model") st.model = String(params.value);
    if (params.configId === "thought_level") st.thought = String(params.value);
    if (params.configId === "mode") st.mode = String(params.value);
    sessions.set(sid, st);
    writeOut({ jsonrpc: "2.0", id, result: { configOptions: cfg(st) } });
    return;
  }
  if (method === "session/close") {
    sessions.delete(String(params.sessionId ?? ""));
    writeOut({ jsonrpc: "2.0", id, result: {} });
    return;
  }
  if (method === "session/prompt") {
    const sid = String(params.sessionId ?? "");
    const text = String(((params.prompt as Array<Record<string, unknown>>)?.[0]?.text) ?? "");

    if (text.includes("CASE:RICH_STREAM")) {
      // Emit immediate metadata notifications, sleep 45ms, then emit semantic thought/tools/text!
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 0, size: 1048576 } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "available_commands_update", availableCommands: [] } } });
      await Bun.sleep(45);
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Thinking without newline" } } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "tool_call", toolCallId: "t1", name: "run_command", status: "in_progress", rawInput: { CommandLine: "ls" } } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "tool_call", toolCallId: "t2", name: "run_command", status: "in_progress", rawInput: { CommandLine: "ls" } } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Part 1. " } } } });
      // Second thinking block after text -> verify closeThinking reset lastThinkingEndedWithNewline!
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "tool_call", toolCallId: "t3", name: "read_file", status: "in_progress", rawInput: { Path: "a.ts" } } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Part 2." } } } });
      writeOut({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 40596, size: 1048576 } } });
      writeOut({
        jsonrpc: "2.0",
        id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 2168, outputTokens: 55, cachedReadTokens: 38373, cachedWriteTokens: 12, thoughtTokens: 40, totalTokens: 40608 },
        },
      });
      return;
    }

    if (text.includes("CASE:ZERO_USAGE")) {
      writeOut({ jsonrpc: "2.0", id, result: { stopReason: "end_turn" } });
      return;
    }

    const stopMatch = text.match(/CASE:STOP:([a-z_]+)/);
    if (stopMatch) {
      writeOut({
        jsonrpc: "2.0",
        id,
        result: {
          stopReason: stopMatch[1],
          usage: { inputTokens: 10, outputTokens: 2, cachedReadTokens: 0, cachedWriteTokens: 0, thoughtTokens: 0, totalTokens: 12 },
        },
      });
      return;
    }

    if (text.includes("CASE:RPC_CANCEL")) {
      writeOut({ jsonrpc: "2.0", id, error: { code: -32800, message: "Request cancelled" } });
      return;
    }

    if (text.includes("CASE:ERR_DATA_429")) {
      writeOut({
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message: "Upstream busy", data: { http_status: 429 } },
      });
      return;
    }

    if (text.includes("CASE:ERR_STDERR_503")) {
      process.stderr.write('AGY_ERROR: {"http_status": 503, "status": "UNAVAILABLE"}\\n');
      writeOut({ jsonrpc: "2.0", id, error: { code: -32603, message: "Backend failed" } });
      return;
    }

    if (text.includes("CASE:ASK_PERM")) {
      const resp = await sendServerRequest("session/request_permission", {
        sessionId: sid,
        toolCall: { toolCallId: "p1", name: "run_command", title: "Run shell", rawInput: { CommandLine: "touch x" } },
        options: [
          { optionId: "allow_once", name: "Allow", kind: "allow_once" },
          { optionId: "allow_always", name: "Allow", kind: "allow_always" },
          { optionId: "reject_once", name: "Reject", kind: "reject_once" },
        ],
      });
      log({ event: "perm_decision", decision: resp.result });
      writeOut({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: JSON.stringify(resp.result) } } },
      });
      writeOut({ jsonrpc: "2.0", id, result: { stopReason: "end_turn" } });
      return;
    }

    writeOut({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: \`ACP_REPLY:\${text}\` } } },
    });
    writeOut({
      jsonrpc: "2.0",
      id,
      result: {
        stopReason: "end_turn",
        usage: { inputTokens: 100, outputTokens: 10, cachedReadTokens: 0, cachedWriteTokens: 0, thoughtTokens: 0, totalTokens: 110 },
      },
    });
  }
}
`
  );
}

function readProviderLog(logFile: string): Array<Record<string, unknown>> {
  if (!fs.existsSync(logFile)) return [];
  return fs
    .readFileSync(logFile, "utf8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line) as Record<string, unknown>);
}

const TEST_MODEL: StreamProviderModel = {
  id: "gemini-4-carbon",
  api: ANTIGRAVITY_PROVIDER_API,
  provider: ANTIGRAVITY_PROVIDER_ID,
};

async function drainStream(stream: ReturnType<typeof streamAntigravityProvider>) {
  const events: Array<{ type: string; partial?: unknown }> = [];
  for await (const ev of stream) {
    events.push({ type: ev.type, partial: "partial" in ev ? ev.partial : undefined });
  }
  return { events, message: await stream.result() };
}

describe("ACP provider transport (streamAntigravityProvider, permissions, and extension wiring)", () => {
  test("resolveProviderTransport & resolveAcpExecutionPolicy enforce defaults, print rollback, and non-yolo sideNoTools", () => {
    expect(resolveProviderTransport({})).toBe("acp");
    expect(resolveProviderTransport({ OMP_AGY_TRANSPORT: "acp" })).toBe("acp");
    expect(resolveProviderTransport({ OMP_AGY_TRANSPORT: "print" })).toBe("print");

    // sideNoTools MUST force autoApprove: false, role: "side", mode: "plan", attachMcpServers: false
    // even when OMP_AGY_ACP_PERMISSIONS=auto-approve AND headless (!hasInteractiveUi)!
    expect(
      resolveAcpExecutionPolicy({
        sideRequest: true,
        toolChoice: "none",
        hasInteractiveUi: false,
        env: { OMP_AGY_ACP_PERMISSIONS: "auto-approve" },
      })
    ).toEqual({
      role: "side",
      autoApprove: false,
      mode: "plan",
      attachMcpServers: false,
      sideNoTools: true,
    });

    // Normal side request omits mcpServers
    expect(
      resolveAcpExecutionPolicy({
        sideRequest: true,
        hasInteractiveUi: true,
        env: {},
      })
    ).toEqual({
      role: "side",
      autoApprove: false,
      mode: undefined,
      attachMcpServers: false,
      sideNoTools: false,
    });

    // Main headless request auto-approves and attaches mcpServers
    expect(
      resolveAcpExecutionPolicy({
        sideRequest: false,
        hasInteractiveUi: false,
        env: {},
      })
    ).toEqual({
      role: "main",
      autoApprove: true,
      mode: undefined,
      attachMcpServers: true,
      sideNoTools: false,
    });
  });

  test("streams thoughts + newline-safe (×N) tool progress, verified usage/contextTokens/ttft, and zero-usage undefined contextTokens", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-stream-"));
    const binary = path.join(dir, "mock-acp.ts");
    const logFile = path.join(dir, "wire.ndjson");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      const { events, message } = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          {
            systemPrompt: ["SHOULD NEVER BE SENT"],
            tools: [{ name: "bash" }],
            messages: [{ role: "user", content: "CASE:RICH_STREAM" }],
          },
          {
            cwd: dir,
            reasoning: "medium",
            binary,
            env: { ...process.env, MOCK_PROVIDER_LOG: logFile },
            acpPool: pool,
          }
        )
      );

      expect(events.some((e) => e.type.startsWith("toolcall"))).toBe(false);
      expect(events.at(-1)?.type).toBe("done");
      expect(message.stopReason).toBe("stop");
      expect(message.content).toEqual([
        {
          type: "thinking",
          thinking:
            "Thinking without newline\n[agy: run_command] ls\n[agy: run_command] ls (×2)\n",
        },
        { type: "text", text: "Part 1. " },
        { type: "thinking", thinking: "[agy: read_file] a.ts\n" },
        { type: "text", text: "Part 2." },
      ]);
      // ttft must exclude immediate metadata notifications (45ms delay before first thought chunk).
      expect(message.ttft).toBeGreaterThanOrEqual(30);
      expect(typeof message.duration).toBe("number");
      // Verified token math: input exclusive of cacheRead, output inclusive of reasoningTokens, contextTokens = usage_update.used.
      expect(message.usage).toEqual({
        input: 2168,
        output: 55,
        cacheRead: 38373,
        cacheWrite: 12,
        reasoningTokens: 40,
        totalTokens: 40608,
        contextTokens: 40596,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      });

      // Zero-usage turn keeps contextTokens === undefined (matches print-mode parity).
      const zero = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "CASE:ZERO_USAGE" }] },
          {
            cwd: dir,
            binary,
            env: { ...process.env, MOCK_PROVIDER_LOG: logFile },
            acpPool: pool,
          }
        )
      );
      expect(zero.message.stopReason).toBe("stop");
      expect(zero.message.usage.contextTokens).toBeUndefined();

      // Verify zero ToS-forbidden prompt injection on wire.
      const wireRaw = fs.readFileSync(logFile, "utf8");
      expect(wireRaw).not.toContain("SHOULD NEVER BE SENT");
      expect(wireRaw).not.toContain("systemPrompt");
    } finally {
      await pool.closeAll();
    }
  });

  test("maps complete ACP stopReason matrix, sets duration on error/abort, and extracts per-turn errorStatus from RPC data & turnStderrDelta", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-stops-"));
    const binary = path.join(dir, "mock-acp.ts");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      const runCase = (prompt: string) =>
        drainStream(
          streamAntigravityProvider(
            TEST_MODEL,
            { messages: [{ role: "user", content: prompt }] },
            { cwd: dir, binary, env: { ...process.env }, acpPool: pool }
          )
        );

      expect((await runCase("CASE:STOP:end_turn")).message.stopReason).toBe("stop");
      expect((await runCase("CASE:STOP:max_tokens")).message.stopReason).toBe("length");
      expect((await runCase("CASE:STOP:max_turn_requests")).message.stopReason).toBe("length");
      expect((await runCase("CASE:STOP:unknown_reason")).message.stopReason).toBe("stop");

      const cancelled = await runCase("CASE:STOP:cancelled");
      expect(cancelled.message.stopReason).toBe("aborted");
      expect(typeof cancelled.message.duration).toBe("number");

      const rpcCancel = await runCase("CASE:RPC_CANCEL");
      expect(rpcCancel.message.stopReason).toBe("aborted");
      expect(typeof rpcCancel.message.duration).toBe("number");

      const refusal = await runCase("CASE:STOP:refusal");
      expect(refusal.message.stopReason).toBe("error");
      expect(typeof refusal.message.duration).toBe("number");

      const err429 = await runCase("CASE:ERR_DATA_429");
      expect(err429.message.stopReason).toBe("error");
      expect(err429.message.errorStatus).toBe(429);
      expect(typeof err429.message.duration).toBe("number");

      const err503 = await runCase("CASE:ERR_STDERR_503");
      expect(err503.message.stopReason).toBe("error");
      expect(err503.message.errorStatus).toBe(503);
      expect(typeof err503.message.duration).toBe("number");
    } finally {
      await pool.closeAll();
    }
  });

  test("recovers deterministically on missing-session (-32603 & -32002) by clearing stale payload and creating a new handoff session", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-recover-"));
    const binary = path.join(dir, "mock-acp.ts");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      for (const deadId of [
        "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", // -32603 "Failed to read session"
        "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", // -32002 "Session not found"
      ]) {
        const res = await drainStream(
          streamAntigravityProvider(
            TEST_MODEL,
            {
              messages: [
                { role: "user", content: "Earlier question" },
                {
                  role: "assistant",
                  content: [{ type: "text", text: "Earlier answer" }],
                  stopReason: "stop",
                  providerPayload: { type: "antigravityHeadless", conversationId: deadId },
                },
                { role: "user", content: "Follow-up after dead UUID" },
              ],
            },
            { cwd: dir, binary, env: { ...process.env }, acpPool: pool }
          )
        );

        expect(res.message.stopReason).toBe("stop");
        expect(res.message.providerPayload?.conversationId).toBeDefined();
        expect(res.message.providerPayload?.conversationId).not.toBe(deadId);
        // Verified handoff included earlier context when re-extracted with isolateConversation: true!
        const replyText =
          res.message.content.find((b) => b.type === "text")?.text ?? "";
        expect(replyText).toContain("Earlier answer");
        expect(replyText).toContain("Follow-up after dead UUID");
      }
    } finally {
      await pool.closeAll();
    }
  });

  test("enforces shared trust-boundary validation parity pre-spawn on ACP path", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-validate-"));
    const binary = path.join(dir, "mock-acp.ts");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });

    try {
      // Nonexistent cwd
      const badCwd = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "hi" }] },
          { cwd: path.join(dir, "missing-dir"), binary, env: { ...process.env }, acpPool: pool }
        )
      );
      expect(badCwd.message.stopReason).toBe("error");
      expect(badCwd.message.errorMessage).toContain("does not exist");

      // Oversized prompt (> 8 MiB)
      const huge = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "A".repeat(MAX_PROMPT_STDIN_BYTES + 10) }] },
          { cwd: dir, binary, env: { ...process.env }, acpPool: pool }
        )
      );
      expect(huge.message.stopReason).toBe("error");
      expect(huge.message.errorMessage).toContain("safety cap");

      // Leading-dash model
      const badModel = await drainStream(
        streamAntigravityProvider(
          { ...TEST_MODEL, id: "--bad-model" },
          { messages: [{ role: "user", content: "hi" }] },
          { cwd: dir, binary, env: { ...process.env }, acpPool: pool }
        )
      );
      expect(badModel.message.stopReason).toBe("error");
      expect(badModel.message.errorMessage).toContain("Invalid model");

      // Zero spawns occurred!
      expect(pool.spawnCount).toBe(0);
    } finally {
      await pool.closeAll();
    }
  });

  test("sideNoTools forces non-yolo plan mode without mcpServers and cancels permission RPC even under auto-approve env", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-sidenotools-"));
    const binary = path.join(dir, "mock-acp.ts");
    const logFile = path.join(dir, "wire.ndjson");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    const mcpJson = JSON.stringify([{ name: "omp-delegate", command: "echo", args: [], env: [] }]);

    try {
      const res = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "CASE:ASK_PERM" }] },
          {
            cwd: dir,
            sessionId: "sess-1:side:9",
            toolChoice: "none",
            minimizeEffort: true,
            binary,
            env: {
              ...process.env,
              MOCK_PROVIDER_LOG: logFile,
              OMP_AGY_ACP_PERMISSIONS: "auto-approve",
              OMP_AGY_MCP_SERVERS_JSON: mcpJson,
            },
            acpPool: pool,
          }
        )
      );

      expect(res.message.stopReason).toBe("stop");
      expect(res.message.providerPayload).toBeUndefined();

      const events = readProviderLog(logFile);
      const spawnEv = events.find((e) => e.event === "spawn")!;
      // Must NOT pass --dangerously-skip-permissions!
      expect(spawnEv.argv).toEqual(["acp", "--stdio"]);
      // Must strip OMP_AGY_* from child env!
      expect(spawnEv.envHasMcpJson).toBe(false);
      expect(spawnEv.envHasPerms).toBe(false);
      // Side turn must pass mcpServers: []!
      const newRpc = events.find((e) => e.method === "session/new")!;
      expect((newRpc.params as Record<string, unknown>).mcpServers).toEqual([]);
      // Must set mode: plan via session/set_config_option!
      expect(
        events.some(
          (e) =>
            e.method === "session/set_config_option" &&
            (e.params as Record<string, unknown>).configId === "mode" &&
            (e.params as Record<string, unknown>).value === "plan"
        )
      ).toBe(true);
      // Permission RPC must have been cancelled fail-closed!
      const permEv = events.find((e) => e.event === "perm_decision")!;
      expect(permEv.decision).toEqual({ outcome: { outcome: "cancelled" } });
    } finally {
      await pool.closeAll();
    }
  });

  test("NoopUI classifies as headless while interactive UI serializes FIFO, disambiguates duplicate labels, and unwinds aborted waiters", async () => {
    // 1. Direct unit test of abort-aware FIFO queue + duplicate label disambiguation
    const queue = createAbortableSerialQueue();
    const callOrder: string[] = [];
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((r) => {
      releaseFirst = r;
    });

    const ui = {
      select: async (title: string, items: string[], _opts?: { signal?: AbortSignal }) => {
        callOrder.push(`start:${items.join("|")}`);
        if (callOrder.length === 1) {
          await firstGate;
          return items[1]; // Pick second disambiguated duplicate label: "Allow (allow_always)"
        }
        return items[0];
      },
    };

    const req = {
      sessionId: "s1",
      toolCall: { toolCallId: "t1", name: "run_command", rawInput: { CommandLine: "echo 1" } },
      options: [
        { optionId: "allow_once", name: "Allow", kind: "allow_once" },
        { optionId: "allow_always", name: "Allow", kind: "allow_always" },
        { optionId: "reject_once", name: "Reject", kind: "reject_once" },
      ],
    };

    const p1 = handleAcpPermissionRequest(req, {
      hasUI: true,
      ui,
      promptQueue: queue,
      sideNoTools: false,
      autoApprove: false,
    });
    const ac2 = new AbortController();
    const p2 = handleAcpPermissionRequest(req, {
      hasUI: true,
      ui,
      promptQueue: queue,
      sideNoTools: false,
      autoApprove: false,
      signal: ac2.signal,
    });
    const p3 = handleAcpPermissionRequest(req, {
      hasUI: true,
      ui,
      promptQueue: queue,
      sideNoTools: false,
      autoApprove: false,
    });

    // Abort p2 while queued behind p1 -> p2 MUST unwind immediately BEFORE releaseFirst()!
    ac2.abort();
    expect(await p2).toEqual({ outcome: { outcome: "cancelled" } });

    releaseFirst();
    expect(await p1).toEqual({ outcome: { outcome: "selected", optionId: "allow_always" } });
    expect(await p3).toEqual({ outcome: { outcome: "selected", optionId: "allow_once" } });
    expect(callOrder).toEqual([
      "start:Allow (allow_once)|Allow (allow_always)|Reject",
      "start:Allow (allow_once)|Allow (allow_always)|Reject",
    ]);

    // 2. End-to-end provider check: NoopUI (hasUI: false, select: async () => undefined) must spawn with --dangerously-skip-permissions!
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-noopui-"));
    const binary = path.join(dir, "mock-acp.ts");
    const logFile = path.join(dir, "wire.ndjson");
    createProviderMockAcpBinary(binary);
    const pool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
    let noopSelectCalls = 0;

    try {
      await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "hello" }] },
          {
            cwd: dir,
            binary,
            env: { ...process.env, MOCK_PROVIDER_LOG: logFile },
            acpPool: pool,
            uiContext: {
              hasUI: false,
              ui: {
                select: async () => {
                  noopSelectCalls += 1;
                  return undefined;
                },
              },
            },
          }
        )
      );
      const spawnEv = readProviderLog(logFile).find((e) => e.event === "spawn")!;
      expect(spawnEv.argv).toEqual(["acp", "--stdio", "--dangerously-skip-permissions"]);
      expect(noopSelectCalls).toBe(0);
    } finally {
      await pool.closeAll();
    }
  });

  test("2-arg (_event, ctx) extension wiring, DI precedence, multi-runner isolation, ephemeral direct pool, bidirectional resume, and main-only mcpServers", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-ext-"));
    const binary = path.join(dir, "mock-acp.ts");
    const logFileA = path.join(dir, "wire-a.ndjson");
    const logFileB = path.join(dir, "wire-b.ndjson");
    createProviderMockAcpBinary(binary);

    const makeHarness = () => {
      const handlers = new Map<
        string,
        Array<(event?: unknown, ctx?: OmpExtensionContext) => unknown>
      >();
      let streamSimple!: (
        m: StreamProviderModel,
        c: StreamProviderContext,
        o?: StreamProviderOptions
      ) => ReturnType<typeof streamAntigravityProvider>;
      const stubTypebox = {
        Object: (p: Record<string, unknown>) => p,
        String: () => ({}),
        Number: () => ({}),
        Boolean: () => ({}),
        Array: () => ({}),
        Optional: () => ({}),
        Union: () => ({}),
        Literal: () => ({}),
      };
      antigravitySubagentExtension({
        typebox: { Type: stubTypebox },
        on: (ev, fn) => {
          const list = handlers.get(ev) ?? [];
          list.push(fn);
          handlers.set(ev, list);
        },
        registerTool: () => {},
        registerCommand: () => {},
        registerProvider: (_name, cfg) => {
          streamSimple = cfg.streamSimple as typeof streamSimple;
        },
        unregisterProvider: () => {},
      });
      return { handlers, streamSimple };
    };

    const runnerA = makeHarness();
    const runnerB = makeHarness();

    // Runner A receives interactive 2-arg (_event, ctx) on session_start; Runner B receives NoopUI (hasUI: false).
    let runnerASelectCalls = 0;
    for (const fn of runnerA.handlers.get("session_start") ?? []) {
      fn({ type: "session_start" }, {
        hasUI: true,
        ui: {
          select: async (_title, items) => {
            runnerASelectCalls += 1;
            return items[0];
          },
        },
      });
    }
    for (const fn of runnerB.handlers.get("session_start") ?? []) {
      fn({ type: "session_start" }, {
        hasUI: false,
        ui: { select: async () => undefined },
      });
    }

    const mcpJson = JSON.stringify([{ name: "omp-delegate", command: "echo", args: ["--ok"], env: [] }]);

    try {
      // Runner A uses interactive UI (argv has NO --dangerously-skip-permissions) AND forwards mcpServers on main!
      const resA = await drainStream(
        runnerA.streamSimple(
          TEST_MODEL,
          { messages: [{ role: "user", content: "CASE:ASK_PERM" }] },
          {
            cwd: dir,
            binary,
            env: {
              ...process.env,
              MOCK_PROVIDER_LOG: logFileA,
              OMP_AGY_MCP_SERVERS_JSON: mcpJson,
            },
          }
        )
      );
      expect(runnerASelectCalls).toBe(1);
      expect(resA.message.content[0]?.type === "text" ? resA.message.content[0].text : "").toContain(
        "allow_once"
      );
      const eventsA = readProviderLog(logFileA);
      expect(eventsA.find((e) => e.event === "spawn")!.argv).toEqual(["acp", "--stdio"]);
      expect(
        (eventsA.find((e) => e.method === "session/new")!.params as Record<string, unknown>)
          .mcpServers
      ).toEqual([{ name: "omp-delegate", command: "echo", args: ["--ok"], env: [] }]);

      // Shut down Runner B -> MUST NOT clobber Runner A's warm daemon or UI!
      for (const fn of runnerB.handlers.get("session_shutdown") ?? []) {
        await fn({ type: "session_shutdown" }, {});
      }

      // Runner A still has its interactive UI and warm daemon alive (spawn count stays 1)!
      const resA2 = await drainStream(
        runnerA.streamSimple(
          TEST_MODEL,
          {
            messages: [
              { role: "user", content: "first" },
              {
                role: "assistant",
                content: [{ type: "text", text: "ok" }],
                stopReason: "stop",
                providerPayload: resA.message.providerPayload,
              },
              { role: "user", content: "second" },
            ],
          },
          {
            cwd: dir,
            binary,
            env: {
              ...process.env,
              MOCK_PROVIDER_LOG: logFileA,
              OMP_AGY_MCP_SERVERS_JSON: mcpJson,
            },
          }
        )
      );
      expect(resA2.message.stopReason).toBe("stop");
      expect(readProviderLog(logFileA).filter((e) => e.event === "spawn")).toHaveLength(1);

      // Verify DI override precedence: caller-injected acpPool + uiContext override Runner A's defaults!
      const injectedPool = new AgyAcpPool({ initTimeoutMs: 2_000, killGraceMs: 150 });
      try {
        await drainStream(
          runnerA.streamSimple(
            TEST_MODEL,
            { messages: [{ role: "user", content: "di-override" }] },
            {
              cwd: dir,
              binary,
              env: { ...process.env, MOCK_PROVIDER_LOG: logFileB },
              acpPool: injectedPool,
              uiContext: { hasUI: false },
            }
          )
        );
        expect(injectedPool.spawnCount).toBe(1);
        expect(readProviderLog(logFileB).find((e) => e.event === "spawn")!.argv).toEqual([
          "acp",
          "--stdio",
          "--dangerously-skip-permissions",
        ]);
      } finally {
        await injectedPool.closeAll();
      }

      // Verify ephemeral direct-call pool cleanup when options.acpPool is omitted:
      const directLog = path.join(dir, "wire-direct.ndjson");
      await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          { messages: [{ role: "user", content: "direct-ephemeral" }] },
          { cwd: dir, binary, env: { ...process.env, MOCK_PROVIDER_LOG: directLog } }
        )
      );
      const directPid = Number(readProviderLog(directLog).find((e) => e.event === "spawn")!.pid);
      expect(() => process.kill(directPid, 0)).toThrow();

      // Verify bidirectional print <-> acp resume compatibility via shared providerPayload!
      const printArgvDump = path.join(dir, "print-resume-argv.txt");
      const printStub = path.join(dir, "fake-print-resume.sh");
      const acpConvId = resA.message.providerPayload!.conversationId;
      makeExecutable(
        printStub,
        `#!/usr/bin/env bash
printf '%s\\n' "$@" > "${printArgvDump}"
printf '{"event":"init","conversation_id":"${acpConvId}","init":{"model":"gemini-4-carbon","cwd":"%s","tools":[],"permission_mode":"auto"}}\\n' "$PWD"
printf '%s\\n' '{"event":"result","result":{"conversation_id":"${acpConvId}","status":"SUCCESS","response":"PRINT_RESUMED","duration_seconds":0.2,"num_turns":1,"usage":{"input_tokens":50,"output_tokens":5,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":55}}}'
`
      );
      const printResumed = await drainStream(
        streamAntigravityProvider(
          TEST_MODEL,
          {
            messages: [
              { role: "user", content: "acp turn" },
              {
                role: "assistant",
                content: [{ type: "text", text: "ok" }],
                stopReason: "stop",
                providerPayload: { type: "antigravityHeadless", conversationId: acpConvId },
              },
              { role: "user", content: "continue in print" },
            ],
          },
          {
            cwd: dir,
            binary: printStub,
            env: { ...process.env, OMP_AGY_TRANSPORT: "print" },
          }
        )
      );
      expect(printResumed.message.stopReason).toBe("stop");
      expect(fs.readFileSync(printArgvDump, "utf8")).toContain(`--conversation=${acpConvId}`);
      expect(printResumed.message.providerPayload).toEqual({
        type: "antigravityHeadless",
        conversationId: acpConvId,
      });
    } finally {
      for (const fn of runnerA.handlers.get("session_shutdown") ?? []) {
        await fn({ type: "session_shutdown" }, {});
      }
      for (const fn of runnerB.handlers.get("session_shutdown") ?? []) {
        await fn({ type: "session_shutdown" }, {});
      }
    }
  });

  test("auto-attaches built-in omp-delegate MCP on main sessions only, supports opt-out, depth guard, and user override/merge", async () => {
    const dir = fs.mkdtempSync(path.join(tmpRoot, "acp-delegate-attach-"));
    const bunBin = process.execPath;

    // Main session auto-attaches omp-delegate with OMP_DELEGATE_CWD + active OMP_PROFILE
    const mainDefault = resolveAcpMcpServers({
      attachMcpServers: true,
      sessionCwd: dir,
      env: { ...process.env, OMP_PROFILE: "serious", OMP_AGY_DELEGATE_BUN: bunBin },
    });
    expect(mainDefault).toHaveLength(1);
    const delegateCfg = mainDefault[0]!;
    expect(delegateCfg.name).toBe("omp-delegate");
    expect("command" in delegateCfg && delegateCfg.command).toBe(bunBin);
    expect("args" in delegateCfg && delegateCfg.args[0]?.endsWith("omp-delegate-mcp.ts")).toBe(true);
    const envPairs = "env" in delegateCfg ? delegateCfg.env : [];
    expect(envPairs).toContainEqual({ name: "OMP_DELEGATE_CWD", value: dir });
    expect(envPairs).toContainEqual({ name: "OMP_PROFILE", value: "serious" });

    // Side session always receives []
    expect(
      resolveAcpMcpServers({
        attachMcpServers: false,
        sessionCwd: dir,
        env: { ...process.env, OMP_AGY_DELEGATE_BUN: bunBin },
      })
    ).toEqual([]);

    // Opt-out via OMP_AGY_DELEGATE_MCP=0 disables auto-attach
    expect(
      resolveAcpMcpServers({
        attachMcpServers: true,
        sessionCwd: dir,
        env: { ...process.env, OMP_AGY_DELEGATE_MCP: "0", OMP_AGY_DELEGATE_BUN: bunBin },
      })
    ).toEqual([]);

    // Recursion guard at OMP_DELEGATE_DEPTH=2 skips auto-attach
    expect(
      resolveAcpMcpServers({
        attachMcpServers: true,
        sessionCwd: dir,
        env: { ...process.env, OMP_DELEGATE_DEPTH: "2", OMP_AGY_DELEGATE_BUN: bunBin },
      })
    ).toEqual([]);

    // Extra user server merges alongside built-in omp-delegate
    const merged = resolveAcpMcpServers({
      attachMcpServers: true,
      sessionCwd: dir,
      env: {
        ...process.env,
        OMP_AGY_DELEGATE_BUN: bunBin,
        OMP_AGY_MCP_SERVERS_JSON: JSON.stringify([
          { name: "extra-tools", command: "echo", args: ["--hi"], env: [] },
        ]),
      },
    });
    expect(merged.map((s) => s.name)).toEqual(["omp-delegate", "extra-tools"]);

    // Explicit user omp-delegate overrides built-in entry
    const overridden = resolveAcpMcpServers({
      attachMcpServers: true,
      sessionCwd: dir,
      env: {
        ...process.env,
        OMP_AGY_DELEGATE_BUN: bunBin,
        OMP_AGY_MCP_SERVERS_JSON: JSON.stringify([
          { name: "omp-delegate", command: "custom-delegate", args: [], env: [] },
        ]),
      },
    });
    expect(overridden).toEqual([
      { name: "omp-delegate", command: "custom-delegate", args: [], env: [] },
    ]);
  });
});
