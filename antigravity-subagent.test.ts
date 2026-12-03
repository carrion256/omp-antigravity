import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import antigravitySubagentExtension, {
  ANTIGRAVITY_MODELS,
  ANTIGRAVITY_PROVIDER_API,
  ANTIGRAVITY_PROVIDER_ID,
  AgyStreamAccumulator,
  DEFAULT_TIMEOUT_SECONDS,
  MAX_PROMPT_ARG_BYTES,
  MAX_PROMPT_STDIN_BYTES,
  MAX_TIMEOUT_SECONDS,
  buildAgyArgs,
  buildAgyEnv,
  extractProviderPrompt,
  formatProgressText,
  formatToolResult,
  isSideRequestOptions,
  isUnmodifiedExecutable,
  parseAgyErrorStatus,
  parseAgyStreamLine,
  parseSlashCommandArgs,
  resolveAgyBinary,
  resolveProviderEffort,
  runAgySubagent,
  streamAntigravityProvider,
  validateInvocationParams,
} from "./antigravity-subagent.ts";

let tmpRoot = "";

function makeExecutable(filePath: string, content: Buffer | string): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
  fs.chmodSync(filePath, 0o755);
}

beforeAll(() => {
  tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "agy-subagent-test-"));
});

afterAll(() => {
  if (tmpRoot) {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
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
  test("strips OMP file-auth marker and PI_AGY_PATH while preserving normal env", () => {
    const cleaned = buildAgyEnv({
      HOME: "/home/alice",
      PATH: "/usr/bin",
      SSH_TTY: "omp-agy-file-auth",
      PI_AGY_PATH: "/tmp/fake-shim",
    });
    expect(cleaned.HOME).toBe("/home/alice");
    expect(cleaned.SSH_TTY).toBeUndefined();
    expect(cleaned.PI_AGY_PATH).toBeUndefined();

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
      { cwd: tmpRoot, reasoning: "xhigh", binary: stub }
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
      { cwd: tmpRoot, binary: stub }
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
      { cwd: tmpRoot, binary: failZeroStepStub }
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
      { cwd: tmpRoot, signal: ac.signal, binary: hangStub }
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
      { cwd: tmpRoot, binary: stub }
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
    const handlers = new Map<string, Array<(...args: unknown[]) => unknown>>();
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

    antigravitySubagentExtension({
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
