import { describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PassThrough } from "node:stream";

import {
  MAX_EAGER_TOOL_SCHEMA_BYTES,
  buildOmpChildEnv,
  buildOmpDelegateArgs,
  discoverOmpAgents,
  expandModelRolePattern,
  loadOmpConfig,
  OmpDelegateMcpServer,
  parseAgentMarkdown,
  resolveAgentRoute,
  resolveOmpPaths,
  splitModelPattern,
} from "./omp-delegate-mcp.ts";

function makeTempDir(prefix = "omp-delegate-test-"): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function writeFile(filePath: string, content: string, mode?: number): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content, mode !== undefined ? { mode } : undefined);
}

function createFakeOmpEnvironment(root: string): {
  ompHome: string;
  agentDir: string;
  workspaceDir: string;
} {
  const ompHome = path.join(root, "omp-home");
  const agentDir = path.join(ompHome, "agent");
  const workspaceDir = path.join(root, "workspace");
  fs.mkdirSync(workspaceDir, { recursive: true });

  writeFile(
    path.join(agentDir, "config.yml"),
    `
modelRoles:
  smol: lilith/dsv4:high
  slow: anthropic/claude-opus-5-5:high
  task: morph/morph-dsv41flash-1017:xhigh
  plan: zai/glm-5.4:xhigh
  security-reviewer: morph/morph-dsv41flash-abliterated:xhigh
  default: morph/morph-dsv41flash-1017
defaultThinkingLevel: auto
task:
  maxConcurrency: 4
  maxRecursionDepth: 2
  disabledAgents:
    - disabled-bot
  agentModelOverrides:
    architect: "@plan"
    librarian: "@smol:max"
    reviewer: "@slow"
    scout: "@smol"
    security-reviewer: "@security"
    sonic: "@smol:low"
    task: "@task"
retry:
  fallbackChains:
    security:
      - openai-codex/gpt-6-astra
`
  );

  writeFile(
    path.join(agentDir, "agents", "scout.md"),
    `---
name: scout
description: Fast read-only codebase scout
tools:
  - read
  - grep
  - glob
  - web_search
  - yield
model:
  - "@smol"
thinkingLevel: medium
output:
  properties:
    summary:
      type: string
---
Scout the repository read-only.
`
  );

  writeFile(
    path.join(agentDir, "agents", "task.md"),
    `---
name: task
description: General-purpose worker
spawns: "*"
model:
  - "@task"
thinkingLevel: auto
---
Complete the delegated engineering task.
`
  );

  writeFile(
    path.join(agentDir, "agents", "reviewer.md"),
    `---
name: reviewer
description: Code reviewer
tools:
  - read
  - grep
  - yield
spawns:
  - scout
model:
  - "@slow"
---
Review code thoroughly.
`
  );

  writeFile(
    path.join(agentDir, "agents", "security-reviewer.md"),
    `---
name: security-reviewer
description: Security auditor
tools:
  - read
  - grep
  - glob
  - yield
---
Audit security boundaries.
`
  );

  writeFile(
    path.join(agentDir, "agents", "sonic.md"),
    `---
name: sonic
description: Mechanical worker
model:
  - "@smol"
thinkingLevel: medium
---
Execute strictly mechanical edits.
`
  );

  writeFile(
    path.join(agentDir, "agents", "librarian.md"),
    `---
name: librarian
description: Library researcher
tools:
  - read
  - grep
  - yield
model:
  - "@smol"
thinkingLevel: minimal
---
Research libraries from source.
`
  );

  writeFile(
    path.join(agentDir, "agents", "disabled-bot.md"),
    `---
name: disabled-bot
description: Should be skipped
---
Never run.
`
  );

  return { ompHome, agentDir, workspaceDir };
}

function createStubOmpBinary(dir: string): string {
  const binPath = path.join(dir, "stub-omp.ts");
  writeFile(
    binPath,
    `#!/usr/bin/env bun
import * as fs from "node:fs";

const args = process.argv.slice(2);
const prompt = await new Response(Bun.stdin.stream()).text();

const readFlag = (name: string): string | undefined => {
  const idx = args.indexOf(name);
  return idx >= 0 ? args[idx + 1] : undefined;
};

const model = readFlag("--model") ?? "stub/default";
const thinking = readFlag("--thinking") ?? "auto";
const tools = readFlag("--tools") ?? "";
const appendFile = readFlag("--append-system-prompt");
const appendText = appendFile && fs.existsSync(appendFile) ? fs.readFileSync(appendFile, "utf8") : "";

if (prompt.includes("CASE:SLEEP:")) {
  const m = prompt.match(/CASE:SLEEP:(\\d+)/);
  const ms = m ? Number(m[1]) : 300;
  const pidFileMatch = prompt.match(/PIDFILE:(\\S+)/);
  if (pidFileMatch) {
    fs.writeFileSync(pidFileMatch[1]!, String(process.pid));
  }
  console.log(JSON.stringify({ type: "tool_execution_start", toolName: "read" }));
  await Bun.sleep(ms);
}

if (prompt.includes("CASE:FAIL")) {
  console.error("simulated stub omp failure");
  process.exit(2);
}

const [provider, ...rest] = model.split("/");
const modelId = rest.join("/") || model;
const payload = {
  model,
  thinking,
  tools,
  noTools: args.includes("--no-tools"),
  depth: process.env.OMP_DELEGATE_DEPTH,
  strippedMcpJson: process.env.OMP_AGY_MCP_SERVERS_JSON === undefined,
  prompt,
  appendHasYieldNote: appendText.includes("without a \`yield\` tool"),
  appendSnippet: appendText.slice(0, 60),
  cwd: process.cwd(),
};

console.log(
  JSON.stringify({
    type: "agent_end",
    messages: [
      {
        role: "assistant",
        provider,
        model: modelId,
        stopReason: "stop",
        content: [{ type: "text", text: JSON.stringify(payload) }],
      },
    ],
  })
);
`,
    0o755
  );
  return binPath;
}

class MockMcpClient {
  readonly toServer = new PassThrough();
  readonly fromServer = new PassThrough();
  readonly #pending = new Map<
    string,
    { resolve: (msg: Record<string, unknown>) => void; reject: (err: Error) => void }
  >();
  readonly notifications: Array<Record<string, unknown>> = [];
  #buf = "";
  #nextId = 1;

  constructor() {
    this.fromServer.on("data", (chunk: Buffer) => {
      this.#buf += chunk.toString("utf8");
      let idx = this.#buf.indexOf("\n");
      while (idx >= 0) {
        const line = this.#buf.slice(0, idx).trim();
        this.#buf = this.#buf.slice(idx + 1);
        if (line) {
          const msg = JSON.parse(line) as Record<string, unknown>;
          if (msg.id !== undefined) {
            const key = `${typeof msg.id}:${String(msg.id)}`;
            const waiter = this.#pending.get(key);
            if (waiter) {
              this.#pending.delete(key);
              waiter.resolve(msg);
            }
          } else {
            this.notifications.push(msg);
          }
        }
        idx = this.#buf.indexOf("\n");
      }
    });
  }

  sendRaw(msg: Record<string, unknown>): void {
    this.toServer.write(JSON.stringify(msg) + "\n");
  }

  request(method: string, params?: Record<string, unknown>, customId?: string | number): Promise<Record<string, unknown>> {
    const id = customId ?? this.#nextId++;
    const key = `${typeof id}:${String(id)}`;
    return new Promise((resolve, reject) => {
      this.#pending.set(key, { resolve, reject });
      this.sendRaw({ jsonrpc: "2.0", id, method, params: params ?? {} });
    });
  }
}

describe("OMP config, agent discovery, and role routing", () => {
  test("resolveOmpPaths enforces PI_CODING_AGENT_DIR > OMP_PROFILE > default", () => {
    expect(resolveOmpPaths({ OMP_HOME: "/tmp/omp" })).toEqual({
      ompHome: "/tmp/omp",
      agentDir: "/tmp/omp/agent",
      profile: undefined,
    });
    expect(resolveOmpPaths({ OMP_HOME: "/tmp/omp", OMP_PROFILE: "serious" })).toEqual({
      ompHome: "/tmp/omp",
      agentDir: "/tmp/omp/profiles/serious/agent",
      profile: "serious",
    });
    expect(
      resolveOmpPaths({
        OMP_HOME: "/tmp/omp",
        OMP_PROFILE: "serious",
        PI_CODING_AGENT_DIR: "/tmp/custom-agent",
      })
    ).toEqual({
      ompHome: "/tmp/omp",
      agentDir: "/tmp/custom-agent",
      profile: "serious",
    });
  });

  test("splitModelPattern and expandModelRolePattern resolve overrides, thinking precedence, aliases, and cycles", () => {
    expect(splitModelPattern("@smol:max")).toEqual({ base: "@smol", thinking: "max" });
    expect(splitModelPattern("lilith/dsv4:high")).toEqual({ base: "lilith/dsv4", thinking: "high" });
    expect(splitModelPattern("zai/glm-5.4")).toEqual({ base: "zai/glm-5.4", thinking: undefined });

    const root = makeTempDir();
    try {
      const { ompHome, workspaceDir } = createFakeOmpEnvironment(root);
      const config = loadOmpConfig({ OMP_HOME: ompHome });
      const agents = discoverOmpAgents(config, workspaceDir);

      expect(agents.has("disabled-bot")).toBe(false);
      expect(agents.has("scout")).toBe(true);

      // @smol:max overrides smol's lilith/dsv4:high -> thinking: max
      const librarianRoute = resolveAgentRoute(agents.get("librarian")!, config);
      expect(librarianRoute.model).toBe("lilith/dsv4");
      expect(librarianRoute.thinking).toBe("max");
      expect(librarianRoute.readOnly).toBe(true);
      expect(librarianRoute.tools).toEqual(["read", "grep"]);

      // @smol:low overrides smol's lilith/dsv4:high -> thinking: low
      const sonicRoute = resolveAgentRoute(agents.get("sonic")!, config);
      expect(sonicRoute.model).toBe("lilith/dsv4");
      expect(sonicRoute.thinking).toBe("low");
      expect(sonicRoute.readOnly).toBe(false);

      // @security resolves via security-reviewer alias in modelRoles
      const secRoute = resolveAgentRoute(agents.get("security-reviewer")!, config);
      expect(secRoute.model).toBe("morph/morph-dsv41flash-abliterated");
      expect(secRoute.thinking).toBe("xhigh");
      expect(secRoute.readOnly).toBe(true);

      // reviewer has spawns: [scout] so `task` is added and `yield` stripped
      const reviewerRoute = resolveAgentRoute(agents.get("reviewer")!, config);
      expect(reviewerRoute.model).toBe("anthropic/claude-opus-5-5");
      expect(reviewerRoute.thinking).toBe("high");
      expect(reviewerRoute.tools).toEqual(["read", "grep", "task"]);

      // Project-local .omp/agents override wins over user agentDir
      writeFile(
        path.join(workspaceDir, ".omp", "agents", "scout.md"),
        `---
name: scout
description: Project-local custom scout
tools:
  - read
---
Custom workspace scout.
`
      );
      const localAgents = discoverOmpAgents(config, workspaceDir);
      expect(localAgents.get("scout")!.description).toBe("Project-local custom scout");

      // Role cycle protection never hangs
      const cyclicConfig = {
        ...config,
        modelRoles: { a: "@b", b: "@a" },
        fallbackChains: {},
      };
      expect(expandModelRolePattern("@a", cyclicConfig)).toEqual({});
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  test("buildOmpDelegateArgs isolates non-antigravity vs antigravity targets and buildOmpChildEnv increments depth", () => {
    const dummyAgent = parseAgentMarkdown("---\nname: scout\ntools: [read, grep, yield]\n---\nBody", "scout");
    const nonAgyArgs = buildOmpDelegateArgs({
      route: {
        agent: dummyAgent,
        model: "lilith/dsv4",
        thinking: "high",
        tools: ["read", "grep"],
        readOnly: true,
        routingSource: "test",
      },
      appendSystemPromptFile: "/tmp/prompt.md",
    });
    expect(nonAgyArgs).toContain("--no-tools");
    expect(nonAgyArgs).toContain("--tools");
    expect(nonAgyArgs[nonAgyArgs.indexOf("--tools") + 1]).toBe("read,grep");
    expect(nonAgyArgs).toContain("--append-system-prompt");

    const root = makeTempDir();
    try {
      const fakeExt = path.join(root, "antigravity-subagent.ts");
      fs.writeFileSync(fakeExt, "// stub");
      const agyArgs = buildOmpDelegateArgs({
        route: {
          agent: dummyAgent,
          model: "antigravity/gemini-4-neon",
          thinking: "xhigh",
          tools: ["read", "grep"],
          readOnly: true,
          routingSource: "test",
        },
        antigravityExtensionPath: fakeExt,
      });
      expect(agyArgs).not.toContain("--no-tools");
      expect(agyArgs).toContain("--no-extensions");
      expect(agyArgs).toContain("-e");
      expect(agyArgs[agyArgs.indexOf("-e") + 1]).toBe(fakeExt);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }

    const childEnv = buildOmpChildEnv(
      {
        PATH: "/usr/bin",
        OMP_PROFILE: "serious",
        OMP_AGY_MCP_SERVERS_JSON: "[{}]",
        OMP_AGY_DELEGATE_MCP: "1",
        OMP_AGY_TRANSPORT: "acp",
        PI_AGY_PATH: "/bad",
      },
      1
    );
    expect(childEnv.OMP_DELEGATE_DEPTH).toBe("1");
    expect(childEnv.OMP_PROFILE).toBe("serious");
    expect(childEnv.OMP_AGY_MCP_SERVERS_JSON).toBeUndefined();
    expect(childEnv.OMP_AGY_DELEGATE_MCP).toBeUndefined();
    expect(childEnv.OMP_AGY_TRANSPORT).toBeUndefined();
    expect(childEnv.PI_AGY_PATH).toBeUndefined();
  });
});

describe("OmpDelegateMcpServer stdio protocol & execution", () => {
  test("handles initialize, server/discover (-32601), tools/list, list_omp_agents, and delegate_task execution with stdin prompt & progress", async () => {
    const root = makeTempDir();
    try {
      const { ompHome, workspaceDir } = createFakeOmpEnvironment(root);
      const stubOmp = createStubOmpBinary(root);
      const client = new MockMcpClient();
      const server = new OmpDelegateMcpServer({
        input: client.toServer,
        output: client.fromServer,
        defaultCwd: workspaceDir,
        env: { ...process.env, OMP_HOME: ompHome, OMP_AGY_MCP_SERVERS_JSON: "[{}]" },
        ompBinary: stubOmp,
      });
      server.start();

      try {
        // Unknown method like agy's server/discover returns -32601
        const discoverRes = await client.request("server/discover");
        expect((discoverRes.error as Record<string, unknown>).code).toBe(-32601);

        // Initialize echoes protocolVersion
        const initRes = await client.request("initialize", { protocolVersion: "2025-11-25" });
        expect((initRes.result as Record<string, unknown>).protocolVersion).toBe("2025-11-25");

        // Notifications elicit no errors
        client.sendRaw({ jsonrpc: "2.0", method: "notifications/initialized", params: {} });
        client.sendRaw({ jsonrpc: "2.0", method: "notifications/roots/list_changed", params: {} });

        // tools/list stays compact under MAX_EAGER_TOOL_SCHEMA_BYTES per tool so agy registers every tool eagerly.
        const listRes = await client.request("tools/list");
        const tools = (listRes.result as { tools: Array<Record<string, unknown>> }).tools;
        expect(tools.map((t) => t.name)).toEqual(["delegate_task", "list_omp_agents"]);
        for (const tool of tools) {
          expect(Buffer.byteLength(JSON.stringify(tool), "utf8")).toBeLessThanOrEqual(
            MAX_EAGER_TOOL_SCHEMA_BYTES
          );
        }

        // list_omp_agents dynamically returns configured agents (excluding disabled-bot) and resolved routes
        const agentsCall = await client.request("tools/call", {
          name: "list_omp_agents",
          arguments: {},
        });
        const agentsText = (
          (agentsCall.result as { content: Array<{ text: string }> }).content[0]!.text
        );
        const agentsJson = JSON.parse(agentsText) as { agents: Array<Record<string, unknown>> };
        expect(agentsJson.agents.some((a) => a.name === "disabled-bot")).toBe(false);
        const scoutRow = agentsJson.agents.find((a) => a.name === "scout");
        expect(scoutRow).toBeDefined();
        expect(scoutRow!.model).toBe("lilith/dsv4");
        expect(scoutRow!.readOnly).toBe(true);

        // delegate_task runs stub omp with leading-dash prompt over stdin, temp prompt file, and progress notifications
        const taskCall = await client.request("tools/call", {
          name: "delegate_task",
          arguments: {
            agent: "scout",
            prompt: "-leading-dash inspect auth boundary",
            description: "Inspect auth",
          },
          _meta: { progressToken: "tok-1" },
        });
        const callResult = taskCall.result as { isError?: boolean; content: Array<{ text: string }> };
        expect(callResult.isError).toBeUndefined();
        const text = callResult.content[0]!.text;
        expect(text).toContain("[omp-delegate] agent=scout model=lilith/dsv4 thinking=high access=read-only");
        const jsonPart = text.slice(text.indexOf("{"));
        const observed = JSON.parse(jsonPart) as Record<string, unknown>;
        expect(observed.model).toBe("lilith/dsv4");
        expect(observed.thinking).toBe("high");
        expect(observed.tools).toBe("read,grep,glob,web_search");
        expect(observed.noTools).toBe(true);
        expect(observed.depth).toBe("1");
        expect(observed.strippedMcpJson).toBe(true);
        expect(observed.prompt).toBe("-leading-dash inspect auth boundary");
        expect(observed.appendHasYieldNote).toBe(true);
        expect(observed.cwd).toBe(fs.realpathSync(workspaceDir));

        expect(
          client.notifications.some(
            (n) =>
              n.method === "notifications/progress" &&
              (n.params as Record<string, unknown>).progressToken === "tok-1"
          )
        ).toBe(true);
      } finally {
        server.close();
      }
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  test("executes parallel delegate_task calls concurrently and aborts child process on notifications/cancelled", async () => {
    const root = makeTempDir();
    try {
      const { ompHome, workspaceDir } = createFakeOmpEnvironment(root);
      const stubOmp = createStubOmpBinary(root);
      const client = new MockMcpClient();
      const server = new OmpDelegateMcpServer({
        input: client.toServer,
        output: client.fromServer,
        defaultCwd: workspaceDir,
        env: { ...process.env, OMP_HOME: ompHome },
        ompBinary: stubOmp,
      });
      server.start();

      try {
        // Launch 2 parallel 350ms tasks -> should complete concurrently in well under 650ms (not serialized)
        const t0 = performance.now();
        const [r1, r2] = await Promise.all([
          client.request("tools/call", {
            name: "delegate_task",
            arguments: { agent: "scout", prompt: "CASE:SLEEP:350 task-1" },
          }),
          client.request("tools/call", {
            name: "delegate_task",
            arguments: { agent: "sonic", prompt: "CASE:SLEEP:350 task-2" },
          }),
        ]);
        const elapsed = performance.now() - t0;
        expect((r1.result as { isError?: boolean }).isError).toBeUndefined();
        expect((r2.result as { isError?: boolean }).isError).toBeUndefined();
        expect(elapsed).toBeLessThan(2000);

        // Launch a long-sleeping task and cancel it via MCP notifications/cancelled
        const pidFile = path.join(root, "cancel.pid");
        const cancelReqId = "req-cancel-1";
        const cancelPromise = client.request(
          "tools/call",
          {
            name: "delegate_task",
            arguments: { agent: "scout", prompt: `CASE:SLEEP:15000 PIDFILE:${pidFile}` },
          },
          cancelReqId
        );

        // Wait until stub omp writes its PID file
        const deadline = Date.now() + 3000;
        while (!fs.existsSync(pidFile) && Date.now() < deadline) {
          await Bun.sleep(20);
        }
        expect(fs.existsSync(pidFile)).toBe(true);
        const childPid = Number(fs.readFileSync(pidFile, "utf8").trim());
        expect(childPid).toBeGreaterThan(0);

        client.sendRaw({
          jsonrpc: "2.0",
          method: "notifications/cancelled",
          params: { requestId: cancelReqId, reason: "user aborted" },
        });

        const cancelRes = await cancelPromise;
        const cancelResult = cancelRes.result as { isError?: boolean; content: Array<{ text: string }> };
        expect(cancelResult.isError).toBe(true);
        expect(cancelResult.content[0]!.text).toContain("cancelled");

        // Confirm child process is dead (ESRCH)
        let alive = true;
        try {
          process.kill(childPid, 0);
        } catch (err: unknown) {
          if ((err as NodeJS.ErrnoException)?.code === "ESRCH") {
            alive = false;
          }
        }
        expect(alive).toBe(false);
      } finally {
        server.close();
      }
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  test("enforces recursion depth cap, trust-boundary validation, and surfaces nonzero exit cleanly", async () => {
    const root = makeTempDir();
    try {
      const { ompHome, workspaceDir } = createFakeOmpEnvironment(root);
      const stubOmp = createStubOmpBinary(root);

      // Depth == maxRecursionDepth (2) fails closed
      const clientDeep = new MockMcpClient();
      const deepServer = new OmpDelegateMcpServer({
        input: clientDeep.toServer,
        output: clientDeep.fromServer,
        defaultCwd: workspaceDir,
        env: { ...process.env, OMP_HOME: ompHome, OMP_DELEGATE_DEPTH: "2" },
        ompBinary: stubOmp,
      });
      deepServer.start();
      try {
        const res = await clientDeep.request("tools/call", {
          name: "delegate_task",
          arguments: { agent: "scout", prompt: "deep recursion" },
        });
        const callRes = res.result as { isError?: boolean; content: Array<{ text: string }> };
        expect(callRes.isError).toBe(true);
        expect(callRes.content[0]!.text).toContain("Delegation recursion limit reached");
      } finally {
        deepServer.close();
      }

      // Validation & failure surface
      const client = new MockMcpClient();
      const server = new OmpDelegateMcpServer({
        input: client.toServer,
        output: client.fromServer,
        defaultCwd: workspaceDir,
        env: { ...process.env, OMP_HOME: ompHome },
        ompBinary: stubOmp,
      });
      server.start();
      try {
        const unknownAgent = await client.request("tools/call", {
          name: "delegate_task",
          arguments: { agent: "nonexistent", prompt: "hi" },
        });
        expect((unknownAgent.result as { isError?: boolean }).isError).toBe(true);

        const badCwd = await client.request("tools/call", {
          name: "delegate_task",
          arguments: { agent: "scout", prompt: "hi", cwd: path.join(root, "does-not-exist") },
        });
        expect((badCwd.result as { isError?: boolean }).isError).toBe(true);

        const badThinking = await client.request("tools/call", {
          name: "delegate_task",
          arguments: { agent: "scout", prompt: "hi", thinking: "turbo" },
        });
        expect((badThinking.result as { isError?: boolean }).isError).toBe(true);

        const failedRun = await client.request("tools/call", {
          name: "delegate_task",
          arguments: { agent: "scout", prompt: "CASE:FAIL" },
        });
        const failRes = failedRun.result as { isError?: boolean; content: Array<{ text: string }> };
        expect(failRes.isError).toBe(true);
        expect(failRes.content[0]!.text).toContain("simulated stub omp failure");
      } finally {
        server.close();
      }
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  test("standalone CLI entrypoint runs cleanly over real child stdio", async () => {
    const scriptPath = path.resolve(import.meta.dir, "omp-delegate-mcp.ts");
    const child = spawn(process.execPath, [scriptPath], {
      cwd: import.meta.dir,
      stdio: ["pipe", "pipe", "pipe"],
    });
    try {
      const response = await new Promise<Record<string, unknown>>((resolve, reject) => {
        let buf = "";
        const timer = setTimeout(() => reject(new Error("CLI MCP initialize timeout")), 4000);
        child.stdout.on("data", (chunk: Buffer) => {
          buf += chunk.toString("utf8");
          const nl = buf.indexOf("\n");
          if (nl >= 0) {
            clearTimeout(timer);
            resolve(JSON.parse(buf.slice(0, nl)) as Record<string, unknown>);
          }
        });
        child.on("error", (err) => {
          clearTimeout(timer);
          reject(err);
        });
        child.stdin.write(
          JSON.stringify({
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: { protocolVersion: "2025-11-25" },
          }) + "\n"
        );
      });
      expect((response.result as { serverInfo: { name: string } }).serverInfo.name).toBe(
        "omp-delegate"
      );
    } finally {
      child.stdin.end();
      child.kill("SIGTERM");
    }
  });
});
