// Compliant Google Antigravity CLI provider & subagent extension for Oh My Pi (OMP).
//
// Registers:
//   1. Provider `antigravity` (custom API `antigravity-headless-harness`) so Antigravity models
//      appear in OMP's model picker, `--model antigravity/<id>`, and `config.yml` `modelRoles`.
//      OMP acts strictly as a third-party UI over the unmodified `agy` CLI in headless mode:
//      `agy` runs its own native tools, rules/skills/MCPs, and full agent loop to completion
//      and never returns toolCall turns to OMP's external loop.
//   2. Tool `antigravity` and slash command `/agy` for delegating tasks as a subagent from
//      sessions running another model.
//
// TOS compliance invariants:
//   - Auth stays strictly inside `agy`'s own runtime (~/.gemini/antigravity-cli); zero OAuth
//     tokens are stored, extracted, or refreshed by OMP.
//   - Never injects bridge.md, --ide-mcp-port, --gemini-dir, --app-data-dir, or ACP
//     systemPrompt.append.
//   - Unregisters OMP's built-in `antigravity-cli` raw-model-proxy provider on session start.

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

import {
  AgyAcpConnectionError,
  AgyAcpPool,
  AgyAcpRpcError,
  AgyAcpSessionNotFoundError,
  discoverAgyAcpSessionCatalog,
  isAbortError,
  parseExtraMcpServersEnv,
  type AgyAcpMcpServerConfig,
  type AgyAcpPermissionDecision,
  type AgyAcpPermissionRequest,
  type AgyAcpPoolRole,
  type AgyAcpSessionCatalog,
} from "./agy-acp.ts";

export type AgyEffort = "low" | "medium" | "high" | "xhigh" | "max";
export type AgyMode = "auto" | "accept-edits" | "plan";

const VALID_EFFORTS: ReadonlySet<string> = new Set<AgyEffort>([
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
]);

const VALID_MODES: ReadonlySet<string> = new Set<AgyMode>([
  "auto",
  "accept-edits",
  "plan",
]);

const UUID_PATTERN =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const AGENT_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export const DEFAULT_TIMEOUT_SECONDS = 0;
export const MAX_TIMEOUT_SECONDS = 86400;
export const MAX_PROMPT_ARG_BYTES = 120 * 1024;
export const MAX_PROMPT_STDIN_BYTES = 8 * 1024 * 1024;
const MAX_CAPTURE_BYTES = 64 * 1024;
const PROGRESS_THROTTLE_MS = 250;
const KILL_GRACE_MS = 3000;

export interface ValidatedAgyParams {
  readonly prompt: string;
  readonly cwd: string;
  readonly model?: string;
  readonly effort?: AgyEffort;
  readonly mode?: AgyMode;
  readonly conversationId?: string;
  readonly agent?: string;
  readonly addDirs: readonly string[];
  readonly sandbox: boolean;
  readonly disableSlashCommands: boolean;
  readonly timeoutSeconds: number;
  readonly useStreamInput: boolean;
}

export interface AgyUsage {
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly thinkingTokens: number;
  readonly cacheReadTokens: number;
  readonly totalTokens: number;
}

export interface AgyInitEvent {
  readonly event: "init";
  readonly conversationId: string;
  readonly model: string;
  readonly cwd: string;
  readonly permissionMode: string;
  readonly toolCount: number;
}

export interface AgyStepUpdateEvent {
  readonly event: "step_update";
  readonly conversationId: string;
  readonly stepIndex: number;
  readonly state: string;
  readonly stepType: string;
  readonly toolName?: string;
  readonly toolParamsSummary?: string;
  readonly textDelta?: string;
  readonly durationSeconds?: number;
  readonly usage?: AgyUsage;
}

export interface AgyResultEvent {
  readonly event: "result";
  readonly conversationId: string;
  readonly status: string;
  readonly response: string;
  readonly error?: string;
  readonly durationSeconds: number;
  readonly numTurns: number;
  readonly usage?: AgyUsage;
  readonly finishedReason?: string;
}

export interface AgyRawLineEvent {
  readonly event: "raw";
  readonly text: string;
}

export type AgyStreamEvent =
  | AgyInitEvent
  | AgyStepUpdateEvent
  | AgyResultEvent
  | AgyRawLineEvent;

export interface AgyRunSummary {
  readonly ok: boolean;
  readonly binary: string;
  readonly conversationId: string;
  readonly model: string;
  readonly cwd: string;
  readonly response: string;
  readonly error?: string;
  readonly errorStatus?: number;
  readonly exitCode: number | null;
  readonly timedOut: boolean;
  readonly aborted: boolean;
  readonly durationSeconds: number;
  readonly ttftMs?: number;
  readonly numTurns: number;
  readonly toolsUsed: readonly string[];
  readonly usage?: AgyUsage;
  readonly contextTokens?: number;
  readonly stderrTail: string;
}

export interface AgyProgressSnapshot {
  readonly phase: "starting" | "running" | "tool" | "responding";
  readonly conversationId: string;
  readonly model: string;
  readonly activeTool?: string;
  readonly activeToolSummary?: string;
  readonly toolsUsed: readonly string[];
  readonly partialText: string;
  readonly elapsedSeconds: number;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNonEmptyString(value: unknown): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function asFiniteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function parseUsage(raw: unknown): AgyUsage | undefined {
  if (!isRecord(raw)) {
    return undefined;
  }
  const inputTokens = asFiniteNumber(raw.input_tokens) ?? 0;
  const outputTokens = asFiniteNumber(raw.output_tokens) ?? 0;
  const thinkingTokens = asFiniteNumber(raw.thinking_tokens) ?? 0;
  const cacheReadTokens = asFiniteNumber(raw.cache_read_tokens) ?? 0;
  const totalTokens = asFiniteNumber(raw.total_tokens) ?? inputTokens + outputTokens;
  return {
    inputTokens,
    outputTokens,
    thinkingTokens,
    cacheReadTokens,
    totalTokens,
  };
}

function appendBounded(current: string, addition: string, maxBytes: number): string {
  const combined = current + addition;
  if (Buffer.byteLength(combined, "utf8") <= maxBytes) {
    return combined;
  }
  const buf = Buffer.from(combined, "utf8");
  return buf.subarray(buf.byteLength - maxBytes).toString("utf8");
}

function summarizeToolParameters(raw: unknown): string | undefined {
  if (!isRecord(raw)) {
    return undefined;
  }
  const agentName = asNonEmptyString(raw.agent);
  if (agentName) {
    const detail = asNonEmptyString(raw.description) ?? asNonEmptyString(raw.prompt);
    const combined = detail
      ? `${agentName}: ${detail.replace(/\s+/g, " ").trim()}`
      : agentName;
    return combined.length > 100 ? `${combined.slice(0, 97)}...` : combined;
  }
  for (const key of [
    "CommandLine",
    "Path",
    "AbsolutePath",
    "TargetFile",
    "DirectoryPath",
    "Query",
    "query",
    "SearchPath",
    "Url",
    "url",
    "Prompt",
    "prompt",
    "Role",
    "ToolName",
  ]) {
    const val = raw[key];
    if (typeof val === "string" && val.trim().length > 0) {
      const oneLine = val.replace(/\s+/g, " ").trim();
      return oneLine.length > 100 ? `${oneLine.slice(0, 97)}...` : oneLine;
    }
  }
  return undefined;
}

function compareSemverDesc(a: string, b: string): number {
  const pa = a.split(".").map((n) => Number.parseInt(n, 10));
  const pb = b.split(".").map((n) => Number.parseInt(n, 10));
  const len = Math.max(pa.length, pb.length);
  for (let i = 0; i < len; i += 1) {
    const va = Number.isFinite(pa[i]) ? pa[i] : 0;
    const vb = Number.isFinite(pb[i]) ? pb[i] : 0;
    if (va !== vb) {
      return vb - va;
    }
  }
  return b.localeCompare(a);
}

/**
 * Returns true iff `filePath` is an existing executable native binary (not a `#!` wrapper script
 * and not located inside a `shim` directory).
 */
export function isUnmodifiedExecutable(filePath: string): boolean {
  let resolved: string;
  try {
    resolved = fs.realpathSync(filePath);
  } catch {
    return false;
  }
  const segments = resolved.split(path.sep);
  if (segments.includes("shim")) {
    return false;
  }
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolved);
  } catch {
    return false;
  }
  if (!stat.isFile()) {
    return false;
  }
  try {
    fs.accessSync(resolved, fs.constants.X_OK);
  } catch {
    return false;
  }
  let fd: number | undefined;
  try {
    fd = fs.openSync(resolved, "r");
    const header = Buffer.alloc(4);
    const bytesRead = fs.readSync(fd, header, 0, 4, 0);
    if (bytesRead < 2) {
      return false;
    }
    // Reject any shebang script (#!) so a shim can never be invoked recursively.
    if (header[0] === 0x23 && header[1] === 0x21) {
      return false;
    }
    return true;
  } catch {
    return false;
  } finally {
    if (fd !== undefined) {
      fs.closeSync(fd);
    }
  }
}

/**
 * Resolves the unmodified official `agy` binary:
 *  1. `AGY_BIN` environment override (fails closed if set to an invalid or script path).
 *  2. `agy` on `PATH` (skipping any shim scripts).
 *  3. Highest installed native binary under `<home>/.omp/antigravity-cli/bin/<ver>/agy`.
 */
export function resolveAgyBinary(options?: {
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly homeDir?: string;
}): string {
  const env = options?.env ?? process.env;
  const homeDir = options?.homeDir ?? os.homedir();

  const explicit = asNonEmptyString(env.AGY_BIN);
  if (explicit) {
    if (!isUnmodifiedExecutable(explicit)) {
      throw new Error(
        `AGY_BIN (${explicit}) is missing, not executable, or is a wrapper script instead of the unmodified agy binary.`
      );
    }
    return explicit;
  }

  const pathEnv = env.PATH ?? "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) {
      continue;
    }
    const candidate = path.join(dir, "agy");
    if (isUnmodifiedExecutable(candidate)) {
      return candidate;
    }
  }

  const ompBinRoot = path.join(homeDir, ".omp", "antigravity-cli", "bin");
  try {
    const entries = fs
      .readdirSync(ompBinRoot, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
      .sort(compareSemverDesc);
    for (const ver of entries) {
      const candidate = path.join(ompBinRoot, ver, "agy");
      if (isUnmodifiedExecutable(candidate)) {
        return candidate;
      }
    }
  } catch {
    // Directory may not exist on hosts that only install agy via PATH.
  }

  throw new Error(
    "Could not locate an unmodified `agy` binary on PATH or under ~/.omp/antigravity-cli/bin. Install Google Antigravity CLI or set AGY_BIN."
  );
}

/**
 * Builds the subprocess environment for `agy` without touching native `~/.gemini` auth
 * while stripping OMP-internal auth/binary override markers and extension-only control vars.
 */
const STRIPPED_AGY_ENV_KEYS: ReadonlySet<string> = new Set([
  "PI_AGY_PATH",
  "OMP_AGY_MCP_SERVERS_JSON",
  "OMP_AGY_TRANSPORT",
  "OMP_AGY_ACP_PERMISSIONS",
  "OMP_AGY_DELEGATE_MCP",
  "OMP_AGY_DELEGATE_BUN",
  "OMP_AGY_DISCOVER_MODELS",
]);

export function buildAgyEnv(
  baseEnv: Readonly<Record<string, string | undefined>> = process.env
): Record<string, string> {
  const clean: Record<string, string> = {};
  for (const [key, value] of Object.entries(baseEnv)) {
    if (value === undefined) {
      continue;
    }
    if (STRIPPED_AGY_ENV_KEYS.has(key)) {
      continue;
    }
    if (key === "SSH_TTY" && value === "omp-agy-file-auth") {
      continue;
    }
    clean[key] = value;
  }
  return clean;
}

/**
 * Validates and normalizes invocation parameters at the trust boundary.
 */
export function validateInvocationParams(
  raw: Readonly<Record<string, unknown>>,
  baseCwd: string
): ValidatedAgyParams {
  const prompt = asNonEmptyString(raw.prompt);
  if (!prompt) {
    throw new Error("`prompt` must be a non-empty string.");
  }
  const promptBytes = Buffer.byteLength(prompt, "utf8");
  if (promptBytes > MAX_PROMPT_STDIN_BYTES) {
    throw new Error(
      `Prompt is ${promptBytes} bytes, exceeding the ${MAX_PROMPT_STDIN_BYTES}-byte safety cap. Reference files by path in the prompt instead of inlining large documents.`
    );
  }
  const promptArgBytes = Buffer.byteLength(`--print=${prompt}`, "utf8");
  const useStreamInput = promptArgBytes > MAX_PROMPT_ARG_BYTES;

  const rawCwd = asNonEmptyString(raw.cwd);
  const cwd = rawCwd ? path.resolve(baseCwd, rawCwd) : path.resolve(baseCwd);
  let cwdStat: fs.Stats;
  try {
    cwdStat = fs.statSync(cwd);
  } catch {
    throw new Error(`Working directory does not exist: ${cwd}`);
  }
  if (!cwdStat.isDirectory()) {
    throw new Error(`Working directory is not a directory: ${cwd}`);
  }

  const model = asNonEmptyString(raw.model);
  if (model && model.startsWith("-")) {
    throw new Error(`Invalid model name: ${model}`);
  }

  let effort: AgyEffort | undefined;
  if (raw.effort !== undefined) {
    const rawEffort = asNonEmptyString(raw.effort);
    if (!rawEffort || !VALID_EFFORTS.has(rawEffort)) {
      throw new Error(
        `Invalid effort "${String(raw.effort)}". Expected one of: low, medium, high, xhigh, max.`
      );
    }
    effort = rawEffort as AgyEffort;
  }

  let mode: AgyMode | undefined;
  if (raw.mode !== undefined) {
    const rawMode = asNonEmptyString(raw.mode);
    if (!rawMode || !VALID_MODES.has(rawMode)) {
      throw new Error(
        `Invalid mode "${String(raw.mode)}". Expected one of: auto, accept-edits, plan.`
      );
    }
    mode = rawMode as AgyMode;
  }

  let conversationId: string | undefined;
  if (raw.conversation_id !== undefined) {
    const rawConv = asNonEmptyString(raw.conversation_id);
    if (!rawConv || !UUID_PATTERN.test(rawConv)) {
      throw new Error(
        `Invalid conversation_id "${String(raw.conversation_id)}". Expected a UUID.`
      );
    }
    conversationId = rawConv;
  }

  let agent: string | undefined;
  if (raw.agent !== undefined) {
    const rawAgent = asNonEmptyString(raw.agent);
    if (!rawAgent || !AGENT_NAME_PATTERN.test(rawAgent)) {
      throw new Error(`Invalid agent name "${String(raw.agent)}".`);
    }
    if (rawAgent.toLowerCase() === "bridge") {
      throw new Error(
        'Agent "bridge" is disallowed: Antigravity must run its own native harness and tools, not a stripped tool-proxy agent.'
      );
    }
    agent = rawAgent;
  }

  const addDirs: string[] = [];
  if (raw.add_dirs !== undefined) {
    if (!Array.isArray(raw.add_dirs)) {
      throw new Error("`add_dirs` must be an array of directory paths.");
    }
    for (const entry of raw.add_dirs) {
      const dirStr = asNonEmptyString(entry);
      if (!dirStr) {
        throw new Error("Each entry in `add_dirs` must be a non-empty string.");
      }
      const resolvedDir = path.resolve(cwd, dirStr);
      let dirStat: fs.Stats;
      try {
        dirStat = fs.statSync(resolvedDir);
      } catch {
        throw new Error(`Additional workspace directory does not exist: ${resolvedDir}`);
      }
      if (!dirStat.isDirectory()) {
        throw new Error(`Additional workspace path is not a directory: ${resolvedDir}`);
      }
      addDirs.push(resolvedDir);
    }
  }

  const sandbox = raw.sandbox === true;
  const disableSlashCommands = raw.disable_slash_commands !== false;

  let timeoutSeconds = DEFAULT_TIMEOUT_SECONDS;
  if (raw.timeout_seconds !== undefined) {
    const parsed = asFiniteNumber(raw.timeout_seconds);
    if (parsed === undefined || parsed < 0 || parsed > MAX_TIMEOUT_SECONDS) {
      throw new Error(
        `timeout_seconds must be a finite number in [0, ${MAX_TIMEOUT_SECONDS}] (0 disables timeout).`
      );
    }
    timeoutSeconds = parsed === 0 ? 0 : Math.ceil(parsed);
  }

  return {
    prompt,
    cwd,
    model,
    effort,
    mode,
    conversationId,
    agent,
    addDirs,
    sandbox,
    disableSlashCommands,
    timeoutSeconds,
    useStreamInput,
  };
}

/**
 * Builds the exact argv for unmodified `agy` in headless stream-json print mode.
 * Prompts larger than `MAX_PROMPT_ARG_BYTES` are delivered via `--input-format=stream-json`
 * over stdin to avoid Linux's 128 KiB single-argument argv limit.
 * Never passes `--gemini-dir`, `--app-data-dir`, `--ide-mcp-port`, or `--agent=bridge`.
 */
export function buildAgyArgs(params: ValidatedAgyParams): string[] {
  const args: string[] = params.useStreamInput
    ? ["--input-format=stream-json", "--output-format=stream-json"]
    : [`--print=${params.prompt}`, "--output-format=stream-json"];
  if (params.timeoutSeconds > 0) {
    args.push(`--print-timeout=${params.timeoutSeconds}s`);
  }
  if (params.disableSlashCommands) {
    args.push("--disable-slash-commands");
  }
  if (params.model) {
    args.push(`--model=${params.model}`);
  }
  if (params.effort) {
    args.push(`--effort=${params.effort}`);
  }
  if (params.mode) {
    args.push(`--mode=${params.mode}`);
  }
  if (params.conversationId) {
    args.push(`--conversation=${params.conversationId}`);
  }
  if (params.agent) {
    args.push(`--agent=${params.agent}`);
  }
  if (params.sandbox) {
    args.push("--sandbox");
  }
  for (const dir of params.addDirs) {
    args.push(`--add-dir=${dir}`);
  }
  return args;
}

/**
 * Parses a single stdout line emitted by `agy --output-format=stream-json`.
 */
export function parseAgyStreamLine(line: string): AgyStreamEvent | null {
  const trimmed = line.trim();
  if (trimmed.length === 0) {
    return null;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { event: "raw", text: trimmed };
  }

  if (!isRecord(parsed) || typeof parsed.event !== "string") {
    return { event: "raw", text: trimmed };
  }

  switch (parsed.event) {
    case "init": {
      const init = isRecord(parsed.init) ? parsed.init : {};
      const tools = Array.isArray(init.tools) ? init.tools : [];
      return {
        event: "init",
        conversationId:
          asNonEmptyString(parsed.conversation_id) ??
          asNonEmptyString(init.conversation_id) ??
          "",
        model: asNonEmptyString(init.model) ?? "",
        cwd: asNonEmptyString(init.cwd) ?? "",
        permissionMode: asNonEmptyString(init.permission_mode) ?? "",
        toolCount: tools.length,
      };
    }

    case "step_update": {
      const step = isRecord(parsed.step_update) ? parsed.step_update : {};
      const toolInfo = isRecord(step.tool_info) ? step.tool_info : undefined;
      return {
        event: "step_update",
        conversationId: asNonEmptyString(step.conversation_id) ?? "",
        stepIndex: asFiniteNumber(step.step_index) ?? -1,
        state: asNonEmptyString(step.state) ?? "",
        stepType: asNonEmptyString(step.step_type) ?? "",
        toolName:
          asNonEmptyString(step.tool_name) ??
          asNonEmptyString(toolInfo?.name),
        toolParamsSummary: summarizeToolParameters(toolInfo?.parameters),
        textDelta: typeof step.text_delta === "string" ? step.text_delta : undefined,
        durationSeconds: asFiniteNumber(step.duration_seconds),
        usage: parseUsage(step.usage),
      };
    }

    case "result": {
      const res = isRecord(parsed.result) ? parsed.result : {};
      return {
        event: "result",
        conversationId: asNonEmptyString(res.conversation_id) ?? "",
        status: asNonEmptyString(res.status) ?? "UNKNOWN",
        response: typeof res.response === "string" ? res.response : "",
        error: asNonEmptyString(res.error),
        durationSeconds: asFiniteNumber(res.duration_seconds) ?? 0,
        numTurns: asFiniteNumber(res.num_turns) ?? 0,
        usage: parseUsage(res.usage),
        finishedReason: asNonEmptyString(res.finished_reason),
      };
    }

    default:
      return { event: "raw", text: trimmed };
  }
}

export class AgyStreamAccumulator {
  conversationId = "";
  model = "";
  cwd = "";
  permissionMode = "";
  activeTool: string | undefined;
  activeToolSummary: string | undefined;
  readonly toolsUsed: string[] = [];
  readonly #completedToolSteps = new Set<number>();
  readonly #usageByStep = new Map<number, AgyUsage>();
  lastStepUsage: AgyUsage | undefined;
  readonly #textChunks: string[] = [];
  result: AgyResultEvent | undefined;
  rawLogs = "";

  ingest(event: AgyStreamEvent): boolean {
    switch (event.event) {
      case "init": {
        if (event.conversationId) {
          this.conversationId = event.conversationId;
        }
        if (event.model) {
          this.model = event.model;
        }
        if (event.cwd) {
          this.cwd = event.cwd;
        }
        if (event.permissionMode) {
          this.permissionMode = event.permissionMode;
        }
        return true;
      }

      case "step_update": {
        if (event.conversationId && !this.conversationId) {
          this.conversationId = event.conversationId;
        }
        if (event.usage) {
          const u = event.usage;
          const hasTokens =
            u.inputTokens > 0 ||
            u.outputTokens > 0 ||
            u.cacheReadTokens > 0 ||
            u.thinkingTokens > 0;
          if (hasTokens) {
            if (event.stepIndex >= 0) {
              this.#usageByStep.set(event.stepIndex, u);
            }
            this.lastStepUsage = u;
          }
        }
        if (event.stepType === "tool") {
          const name = event.toolName ?? "tool";
          if (event.state === "ACTIVE") {
            this.activeTool = name;
            this.activeToolSummary = event.toolParamsSummary;
            return true;
          }
          if (event.state === "DONE") {
            if (!this.#completedToolSteps.has(event.stepIndex)) {
              this.#completedToolSteps.add(event.stepIndex);
              this.toolsUsed.push(name);
            }
            if (this.activeTool === name) {
              this.activeTool = undefined;
              this.activeToolSummary = undefined;
            }
            return true;
          }
          return false;
        }
        if (event.stepType === "agent_response" && event.textDelta) {
          this.#textChunks.push(event.textDelta);
          return true;
        }
        return false;
      }

      case "result": {
        if (event.conversationId) {
          this.conversationId = event.conversationId;
        }
        this.result = event;
        this.activeTool = undefined;
        this.activeToolSummary = undefined;
        return true;
      }

      case "raw": {
        this.rawLogs = appendBounded(this.rawLogs, `${event.text}\n`, MAX_CAPTURE_BYTES);
        return false;
      }
    }
  }

  /**
   * Per-turn usage summed across unique `step_update` steps emitted during this run.
   * Unlike `result.usage` (which `agy` accumulates across the entire conversation),
   * this reflects only the tokens spent in the current invocation.
   */
  get turnUsage(): AgyUsage | undefined {
    if (this.#usageByStep.size === 0) {
      return undefined;
    }
    let inputTokens = 0;
    let outputTokens = 0;
    let thinkingTokens = 0;
    let cacheReadTokens = 0;
    for (const step of this.#usageByStep.values()) {
      inputTokens += step.inputTokens;
      outputTokens += step.outputTokens;
      thinkingTokens += step.thinkingTokens;
      cacheReadTokens += step.cacheReadTokens;
    }
    return {
      inputTokens,
      outputTokens,
      thinkingTokens,
      cacheReadTokens,
      totalTokens: inputTokens + outputTokens + cacheReadTokens,
    };
  }

  /**
   * Context-window occupancy of the final LLM step in this run (single-request prompt + cache + output),
   * rather than cumulative multi-step tokens summed across internal tool loops.
   */
  get contextTokens(): number | undefined {
    const last = this.lastStepUsage;
    if (!last) {
      return undefined;
    }
    return last.inputTokens + last.cacheReadTokens + last.outputTokens;
  }

  get accumulatedText(): string {
    return this.#textChunks.join("");
  }

  snapshot(elapsedSeconds: number): AgyProgressSnapshot {
    const partialText = this.accumulatedText;
    const phase: AgyProgressSnapshot["phase"] = this.activeTool
      ? "tool"
      : partialText.length > 0
        ? "responding"
        : this.conversationId
          ? "running"
          : "starting";
    return {
      phase,
      conversationId: this.conversationId,
      model: this.model,
      activeTool: this.activeTool,
      activeToolSummary: this.activeToolSummary,
      toolsUsed: [...this.toolsUsed],
      partialText,
      elapsedSeconds,
    };
  }
}

export function formatProgressText(snapshot: AgyProgressSnapshot): string {
  const headerParts = ["Antigravity"];
  if (snapshot.model) {
    headerParts.push(`(${snapshot.model})`);
  }
  headerParts.push(`[${snapshot.elapsedSeconds.toFixed(1)}s]`);
  if (snapshot.toolsUsed.length > 0) {
    headerParts.push(`tools=${snapshot.toolsUsed.length}`);
  }
  const lines = [headerParts.join(" ")];
  if (snapshot.activeTool) {
    lines.push(
      snapshot.activeToolSummary
        ? `Running ${snapshot.activeTool}: ${snapshot.activeToolSummary}`
        : `Running ${snapshot.activeTool}...`
    );
  } else if (snapshot.partialText.trim().length > 0) {
    const tail = snapshot.partialText.trim();
    lines.push(tail.length > 800 ? `...${tail.slice(-800)}` : tail);
  }
  return lines.join("\n");
}

export function formatToolResult(summary: AgyRunSummary): string {
  const metaParts: string[] = [];
  if (summary.conversationId) {
    metaParts.push(`conversation_id=${summary.conversationId}`);
  }
  if (summary.model) {
    metaParts.push(`model=${summary.model}`);
  }
  metaParts.push(`tools_used=${summary.toolsUsed.length}`);
  metaParts.push(`duration=${summary.durationSeconds.toFixed(1)}s`);
  if (summary.usage) {
    metaParts.push(
      `tokens=${summary.usage.inputTokens}in/${summary.usage.outputTokens}out`
    );
    if (summary.usage.cacheReadTokens > 0) {
      metaParts.push(`cache_read=${summary.usage.cacheReadTokens}`);
    }
  }
  const footer = `[antigravity ${metaParts.join(" ")}]`;

  if (!summary.ok) {
    const reason =
      summary.error ||
      (summary.aborted
        ? "Cancelled by caller."
        : summary.timedOut
          ? "Timed out waiting for Antigravity CLI."
          : `Antigravity CLI exited with code ${summary.exitCode ?? "unknown"}.`);
    const parts = [`Antigravity error: ${reason}`];
    if (summary.stderrTail.trim().length > 0) {
      parts.push(`stderr:\n${summary.stderrTail.trim()}`);
    }
    if (summary.response.trim().length > 0) {
      parts.push(`partial response:\n${summary.response.trim()}`);
    }
    parts.push(footer);
    return parts.join("\n\n");
  }

  const body = summary.response.trim();
  return body.length > 0 ? `${body}\n\n${footer}` : footer;
}

/**
 * Parses `/agy` slash-command arguments:
 *   `/agy [--model <m>] [--effort <e>] [--mode <m>] [--conversation <id> | --continue] [--sandbox] <prompt>`
 */
export function parseSlashCommandArgs(
  rawArgs: string,
  lastConversationId?: string
): Record<string, unknown> {
  const tokens = rawArgs.trim().match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g) ?? [];
  const parsed: Record<string, unknown> = {};
  let index = 0;

  const unquote = (token: string): string => {
    if (
      (token.startsWith('"') && token.endsWith('"')) ||
      (token.startsWith("'") && token.endsWith("'"))
    ) {
      return token.slice(1, -1);
    }
    return token;
  };

  while (index < tokens.length) {
    const tok = tokens[index];
    if (tok === "--") {
      index += 1;
      break;
    }
    if (!tok.startsWith("--")) {
      break;
    }
    const eqIdx = tok.indexOf("=");
    const flag = eqIdx >= 0 ? tok.slice(0, eqIdx) : tok;
    const inlineVal = eqIdx >= 0 ? unquote(tok.slice(eqIdx + 1)) : undefined;
    const takeValue = (): string => {
      if (inlineVal !== undefined) {
        return inlineVal;
      }
      index += 1;
      const next = tokens[index];
      if (next === undefined) {
        throw new Error(`Missing value for ${flag}`);
      }
      return unquote(next);
    };

    switch (flag) {
      case "--model":
        parsed.model = takeValue();
        break;
      case "--effort":
        parsed.effort = takeValue();
        break;
      case "--mode":
        parsed.mode = takeValue();
        break;
      case "--conversation":
        parsed.conversation_id = takeValue();
        break;
      case "--continue":
        if (!lastConversationId) {
          throw new Error(
            "No previous /agy conversation in this session to continue."
          );
        }
        parsed.conversation_id = lastConversationId;
        break;
      case "--agent":
        parsed.agent = takeValue();
        break;
      case "--sandbox":
        parsed.sandbox = true;
        break;
      case "--timeout": {
        const rawTimeout = takeValue().trim();
        parsed.timeout_seconds =
          rawTimeout.length > 0 ? Number(rawTimeout) : Number.NaN;
        break;
      }
      default:
        throw new Error(`Unknown /agy option: ${flag}`);
    }
    index += 1;
  }

  const remaining = tokens.slice(index).map(unquote).join(" ").trim();
  parsed.prompt = remaining;
  return parsed;
}

const CANONICAL_STATUS_TO_HTTP: Readonly<Record<string, number>> = {
  INVALID_ARGUMENT: 400,
  FAILED_PRECONDITION: 400,
  OUT_OF_RANGE: 400,
  UNAUTHENTICATED: 401,
  PERMISSION_DENIED: 403,
  NOT_FOUND: 404,
  ABORTED: 409,
  RESOURCE_EXHAUSTED: 429,
  INTERNAL: 500,
  UNAVAILABLE: 503,
  DEADLINE_EXCEEDED: 504,
};

/**
 * Extracts an HTTP status code from `agy`'s structured `AGY_ERROR: {...}` stderr line
 * (when present) so OMP can classify rate limits and transient outages accurately.
 */
export function parseAgyErrorStatus(stderr: string): number | undefined {
  let detected: number | undefined;
  for (const rawLine of stderr.split(/\r?\n/)) {
    const markerIdx = rawLine.indexOf("AGY_ERROR:");
    if (markerIdx < 0) {
      continue;
    }
    const jsonPart = rawLine.slice(markerIdx + "AGY_ERROR:".length).trim();
    if (!jsonPart.startsWith("{")) {
      continue;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(jsonPart);
    } catch {
      continue;
    }
    if (!isRecord(parsed)) {
      continue;
    }
    let lineStatus: number | undefined;
    for (const key of ["http_status", "httpStatus", "status_code", "http_code", "code"]) {
      const val = asFiniteNumber(parsed[key]);
      if (val !== undefined && val >= 100 && val <= 599) {
        lineStatus = Math.trunc(val);
        break;
      }
    }
    if (lineStatus === undefined) {
      for (const key of ["status", "canonical_status", "error_code", "short_error"]) {
        const str = asNonEmptyString(parsed[key])?.toUpperCase();
        if (str && CANONICAL_STATUS_TO_HTTP[str] !== undefined) {
          lineStatus = CANONICAL_STATUS_TO_HTTP[str];
          break;
        }
      }
    }
    if (lineStatus !== undefined) {
      detected = lineStatus;
    }
  }
  return detected;
}

const activeAgyTerminators = new Set<() => void>();
let processExitHookInstalled = false;

export function terminateAllActiveAgyChildren(): void {
  for (const stop of [...activeAgyTerminators]) {
    try {
      stop();
    } catch {
      // Ignore already-exited child processes during shutdown.
    }
  }
}

function ensureProcessExitCleanup(): void {
  if (processExitHookInstalled) {
    return;
  }
  processExitHookInstalled = true;
  process.once("exit", () => {
    terminateAllActiveAgyChildren();
  });
}

/**
 * Spawns the unmodified `agy` CLI in headless stream-json mode and runs it to completion.
 */
export async function runAgySubagent(
  params: ValidatedAgyParams,
  options?: {
    readonly binary?: string;
    readonly env?: Readonly<Record<string, string | undefined>>;
    readonly signal?: AbortSignal;
    readonly onProgress?: (snapshot: AgyProgressSnapshot) => void;
    readonly onEvent?: (event: AgyStreamEvent) => void;
  }
): Promise<AgyRunSummary> {
  const binary = options?.binary ?? resolveAgyBinary({ env: options?.env });
  const args = buildAgyArgs(params);
  const env = buildAgyEnv(options?.env);
  const startedAt = performance.now();

  if (options?.signal?.aborted) {
    return {
      ok: false,
      binary,
      conversationId: params.conversationId ?? "",
      model: params.model ?? "",
      cwd: params.cwd,
      response: "",
      error: "Aborted before launch.",
      exitCode: null,
      timedOut: false,
      aborted: true,
      durationSeconds: 0,
      numTurns: 0,
      toolsUsed: [],
      stderrTail: "",
    };
  }

  const child = spawn(binary, args, {
    cwd: params.cwd,
    env,
    detached: true,
    stdio: [params.useStreamInput ? "pipe" : "ignore", "pipe", "pipe"],
  });

  if (params.useStreamInput && child.stdin) {
    const line = `${JSON.stringify({
      event: "user",
      message: { role: "user", content: params.prompt },
    })}\n`;
    child.stdin.on("error", () => {
      // Ignore EPIPE if child exits before reading stdin.
    });
    child.stdin.end(line, "utf8");
  }

  const acc = new AgyStreamAccumulator();
  if (params.conversationId) {
    acc.conversationId = params.conversationId;
  }
  if (params.model) {
    acc.model = params.model;
  }

  let aborted = false;
  let watchdogTimedOut = false;
  let stderrTail = "";
  let spawnError: string | undefined;
  let killGraceTimer: ReturnType<typeof setTimeout> | undefined;
  let lastProgressAt = 0;
  let firstTokenAt: number | undefined;

  const killProcessTree = (sig: NodeJS.Signals) => {
    const pid = child.pid;
    if (pid !== undefined && pid > 0) {
      try {
        process.kill(-pid, sig);
        return;
      } catch {
        // Fallback to direct child signal if process group already exited.
      }
    }
    try {
      child.kill(sig);
    } catch {
      // Already exited.
    }
  };

  const terminateChild = () => {
    killProcessTree("SIGTERM");
    if (killGraceTimer === undefined) {
      killGraceTimer = setTimeout(() => {
        killProcessTree("SIGKILL");
      }, KILL_GRACE_MS);
      killGraceTimer.unref?.();
    }
  };

  ensureProcessExitCleanup();
  activeAgyTerminators.add(terminateChild);

  const onAbort = () => {
    aborted = true;
    terminateChild();
  };
  options?.signal?.addEventListener("abort", onAbort, { once: true });

  // Outer watchdog only when a finite timeout was requested, in case agy's internal --print-timeout hangs.
  let watchdogTimer: ReturnType<typeof setTimeout> | undefined;
  if (params.timeoutSeconds > 0) {
    const watchdogMs = (params.timeoutSeconds + 15) * 1000;
    watchdogTimer = setTimeout(() => {
      watchdogTimedOut = true;
      terminateChild();
    }, watchdogMs);
    watchdogTimer.unref?.();
  }

  const emitProgress = (force: boolean) => {
    if (!options?.onProgress) {
      return;
    }
    const now = performance.now();
    if (!force && now - lastProgressAt < PROGRESS_THROTTLE_MS) {
      return;
    }
    lastProgressAt = now;
    options.onProgress(acc.snapshot((now - startedAt) / 1000));
  };

  const handleStreamEvent = (event: AgyStreamEvent, forceProgress = false) => {
    if (
      firstTokenAt === undefined &&
      event.event === "step_update" &&
      ((event.stepType === "agent_response" && Boolean(event.textDelta)) ||
        (event.stepType === "tool" && event.state === "ACTIVE"))
    ) {
      firstTokenAt = performance.now();
    }
    options?.onEvent?.(event);
    if (acc.ingest(event)) {
      const isMajor =
        forceProgress ||
        event.event === "init" ||
        event.event === "result" ||
        (event.event === "step_update" && event.stepType === "tool");
      emitProgress(isMajor);
    }
  };

  let stdoutBuffer = "";
  const stdoutDecoder = new TextDecoder();
  const stderrDecoder = new TextDecoder();

  child.stdout?.on("data", (chunk: Buffer) => {
    stdoutBuffer += stdoutDecoder.decode(chunk, { stream: true });
    let nlIdx = stdoutBuffer.indexOf("\n");
    while (nlIdx >= 0) {
      const line = stdoutBuffer.slice(0, nlIdx);
      stdoutBuffer = stdoutBuffer.slice(nlIdx + 1);
      const event = parseAgyStreamLine(line);
      if (event) {
        handleStreamEvent(event);
      }
      nlIdx = stdoutBuffer.indexOf("\n");
    }
  });

  child.stderr?.on("data", (chunk: Buffer) => {
    stderrTail = appendBounded(
      stderrTail,
      stderrDecoder.decode(chunk, { stream: true }),
      MAX_CAPTURE_BYTES
    );
  });

  let exitCode: number | null = null;
  try {
    exitCode = await new Promise<number | null>((resolve) => {
      let settled = false;
      const finish = (code: number | null) => {
        if (settled) {
          return;
        }
        settled = true;
        resolve(code);
      };
      child.once("error", (err) => {
        spawnError = err instanceof Error ? err.message : String(err);
        finish(null);
      });
      child.once("close", (code) => {
        finish(code);
      });
    });

    stdoutBuffer += stdoutDecoder.decode();
    stderrTail = appendBounded(stderrTail, stderrDecoder.decode(), MAX_CAPTURE_BYTES);
    if (stdoutBuffer.trim().length > 0) {
      const event = parseAgyStreamLine(stdoutBuffer);
      if (event) {
        handleStreamEvent(event, true);
      }
    }
  } finally {
    activeAgyTerminators.delete(terminateChild);
    if (watchdogTimer !== undefined) {
      clearTimeout(watchdogTimer);
    }
    if (killGraceTimer !== undefined) {
      clearTimeout(killGraceTimer);
    }
    options?.signal?.removeEventListener("abort", onAbort);
  }

  const elapsedSeconds = (performance.now() - startedAt) / 1000;
  const result = acc.result;
  const timedOut = watchdogTimedOut || result?.finishedReason === "print_timeout";
  const response =
    result && result.response.length > 0 ? result.response : acc.accumulatedText;
  const ok =
    spawnError === undefined &&
    !aborted &&
    !timedOut &&
    exitCode === 0 &&
    result !== undefined &&
    result.status === "SUCCESS";

  let error: string | undefined;
  if (!ok) {
    if (spawnError !== undefined) {
      error = `Failed to launch agy binary (${binary}): ${spawnError}`;
    } else if (aborted) {
      error = "Aborted by caller.";
    } else if (watchdogTimedOut) {
      error = `Timed out after ${params.timeoutSeconds}s.`;
    } else if (result?.error) {
      error = result.error;
    } else if (timedOut) {
      error = `Timed out after ${params.timeoutSeconds}s.`;
    } else if (result && result.status !== "SUCCESS") {
      error = `Antigravity returned status ${result.status} (exit ${exitCode ?? "unknown"}).`;
    } else if (exitCode === 0 && result === undefined) {
      const rawHint = acc.rawLogs.trim() || stderrTail.trim();
      error = rawHint
        ? `Antigravity exited 0 without emitting a stream-json result event: ${rawHint.slice(0, 500)}`
        : "Antigravity exited 0 without emitting a stream-json result event.";
    } else {
      const rawHint = acc.rawLogs.trim() || stderrTail.trim();
      error = rawHint
        ? `Antigravity exited with code ${exitCode ?? "unknown"}: ${rawHint.slice(0, 500)}`
        : `Antigravity exited with code ${exitCode ?? "unknown"}.`;
    }
  }

  // Prefer per-turn summed step_update usage over conversation-cumulative result.usage.
  // When resuming an existing conversation with zero completed step_update usages, do not
  // report stale multi-turn cumulative result.usage as this turn's usage or context size.
  const turnUsage = acc.turnUsage;
  const isResumedCumulativeFallback =
    turnUsage === undefined &&
    Boolean(params.conversationId) &&
    result?.usage !== undefined &&
    ((result.numTurns ?? 0) > 1 || !ok);
  const usage = turnUsage ?? (isResumedCumulativeFallback ? undefined : result?.usage);
  const contextTokens =
    acc.contextTokens ??
    (usage && !isResumedCumulativeFallback && (result?.numTurns ?? 1) <= 1
      ? usage.inputTokens + usage.cacheReadTokens + usage.outputTokens
      : undefined);

  return {
    ok,
    binary,
    conversationId: result?.conversationId || acc.conversationId,
    model: acc.model || params.model || "",
    cwd: acc.cwd || params.cwd,
    response,
    error,
    errorStatus: ok ? undefined : parseAgyErrorStatus(stderrTail),
    exitCode,
    timedOut,
    aborted,
    durationSeconds: elapsedSeconds,
    ttftMs: firstTokenAt !== undefined ? Math.max(0, Math.round(firstTokenAt - startedAt)) : undefined,
    numTurns: result?.numTurns ?? (ok ? 1 : 0),
    toolsUsed: [...acc.toolsUsed],
    usage,
    contextTokens,
    stderrTail,
  };
}

export const ANTIGRAVITY_PROVIDER_ID = "antigravity";
export const ANTIGRAVITY_PROVIDER_API = "antigravity-headless-harness";
const ANTIGRAVITY_PAYLOAD_TYPE = "antigravityHeadless";
const MAX_HANDOFF_CONTEXT_CHARS = 24 * 1024;
const SYSTEM_REMINDER_BLOCK = /<system-reminder>[\s\S]*?<\/system-reminder>/gi;

export interface AntigravityThinkingConfig {
  readonly mode: "effort";
  readonly efforts: readonly AgyEffort[];
  readonly defaultLevel: AgyEffort;
  readonly requiresEffort: true;
  readonly supportsDisplay: true;
}

export interface AntigravityProviderModelConfig {
  readonly id: string;
  readonly name: string;
  readonly reasoning: boolean;
  readonly thinking?: AntigravityThinkingConfig;
  readonly input: readonly ["text"];
  readonly cost: {
    readonly input: number;
    readonly output: number;
    readonly cacheRead: number;
    readonly cacheWrite: number;
  };
  readonly contextWindow: number;
  readonly maxTokens: number;
}

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } as const;
const ZERO_USAGE_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } as const;
const EFFORTS_4: readonly AgyEffort[] = ["low", "medium", "high", "xhigh"];
const EFFORTS_3: readonly AgyEffort[] = ["low", "medium", "high"];

function agyModel(
  id: string,
  name: string,
  efforts?: readonly AgyEffort[],
  contextWindow = 1_000_000,
  maxTokens = 65_536
): AntigravityProviderModelConfig {
  return {
    id,
    name,
    reasoning: efforts !== undefined && efforts.length > 0,
    ...(efforts && efforts.length > 0
      ? {
          thinking: {
            mode: "effort" as const,
            efforts,
            defaultLevel: efforts.includes("high") ? ("high" as const) : efforts[efforts.length - 1]!,
            requiresEffort: true as const,
            supportsDisplay: true as const,
          },
        }
      : {}),
    input: ["text"],
    cost: ZERO_COST,
    contextWindow,
    maxTokens,
  };
}

export const ANTIGRAVITY_MODELS: readonly AntigravityProviderModelConfig[] = [
  agyModel("gemini-4-neon", "Gemini 4 Neon", EFFORTS_4),
  agyModel("gemini-4-carbon", "Gemini 4 Carbon", EFFORTS_3),
  agyModel("gemini-4-hydrogen", "Gemini 4 Hydrogen", EFFORTS_4),
  agyModel("claude-opus-5-5", "Claude Opus 5.5", EFFORTS_3, 200_000, 64_000),
  agyModel("claude-sonnet-5-5", "Claude Sonnet 5.5", EFFORTS_3, 200_000, 64_000),
  agyModel("gemini-pro-orchestrator-neon", "Orchestrator (Neon)"),
  agyModel("gemini-pro-orchestrator", "Orchestrator (Carbon)"),
  agyModel("gemini-pro-orchestrator-argon", "Orchestrator (Argon)"),
];

const MODEL_CONFIG_BY_ID: ReadonlyMap<string, AntigravityProviderModelConfig> = new Map(
  ANTIGRAVITY_MODELS.map((m) => [m.id, m])
);

const EFFORT_RANK: Readonly<Record<string, number>> = {
  minimal: 0,
  low: 1,
  medium: 2,
  high: 3,
  xhigh: 4,
  max: 5,
};

/** Dedupes, drops values `agy --effort` does not accept, and orders low -> max. */
function sortEfforts(efforts: Iterable<string>): AgyEffort[] {
  return [...new Set(efforts)]
    .filter((effort): effort is AgyEffort => VALID_EFFORTS.has(effort))
    .sort((a, b) => (EFFORT_RANK[a] ?? 0) - (EFFORT_RANK[b] ?? 0));
}

/**
 * Maps the model catalog reported by `agy acp` `session/new` to provider model configs.
 *
 * Base model ids come from the `model` config option (falling back to
 * `models.availableModels` with effort suffixes stripped). Per-model efforts come from the
 * `<model>-<effort>` variants in `models.availableModels`; when the catalog reports such
 * variants, a model listed there only bare (e.g. an orchestrator) has no `thought_level`.
 * Otherwise known ids keep their static effort metadata and unknown ids use the `thought_level`
 * options reported for the session's current model. Known ids keep their static context
 * limits; unknown ids get the default Gemini limits.
 */
export function buildAntigravityModelsFromCatalog(
  catalog: AgyAcpSessionCatalog
): AntigravityProviderModelConfig[] {
  const bases = new Map<string, string | undefined>();
  for (const option of catalog.configOptions.find((c) => c.id === "model")?.options ?? []) {
    const id = asNonEmptyString(option.value);
    if (id) {
      bases.set(id, asNonEmptyString(option.name));
    }
  }
  const basesFromConfig = bases.size > 0;

  const variantEfforts = new Map<string, Set<string>>();
  const bareIds = new Set<string>();
  for (const { modelId, name } of catalog.availableModels) {
    const dash = modelId.lastIndexOf("-");
    const base = modelId.slice(0, Math.max(0, dash));
    const effort = modelId.slice(dash + 1);
    const isVariant =
      !bases.has(modelId) &&
      dash > 0 &&
      VALID_EFFORTS.has(effort) &&
      (!basesFromConfig || bases.has(base));
    if (isVariant) {
      if (!bases.has(base)) {
        // "Gemini 4 Neon (High)" -> "Gemini 4 Neon"
        bases.set(base, name?.replace(/\s*\([^()]*\)\s*$/, "") || undefined);
      }
      const set = variantEfforts.get(base) ?? new Set<string>();
      set.add(effort);
      variantEfforts.set(base, set);
    } else {
      bareIds.add(modelId);
      if (!basesFromConfig && !bases.has(modelId)) {
        bases.set(modelId, name);
      }
    }
  }

  const thoughtLevels = sortEfforts(
    (catalog.configOptions.find((c) => c.id === "thought_level")?.options ?? []).flatMap(
      (option) => (typeof option.value === "string" ? [option.value] : [])
    )
  );

  return [...bases].map(([id, reportedName]) => {
    const known = MODEL_CONFIG_BY_ID.get(id);
    const variants = variantEfforts.get(id);
    let efforts: readonly AgyEffort[] | undefined;
    if (variants) {
      efforts = sortEfforts(variants);
    } else if (variantEfforts.size > 0 && bareIds.has(id)) {
      efforts = undefined;
    } else if (known) {
      efforts = known.thinking?.efforts;
    } else {
      efforts = thoughtLevels;
    }
    return agyModel(
      id,
      reportedName ?? known?.name ?? id,
      efforts,
      known?.contextWindow,
      known?.maxTokens
    );
  });
}

const MODEL_DISCOVERY_CWD = path.join(os.tmpdir(), "omp-agy-model-discovery");
export const MODEL_CATALOG_CACHE_TTL_MS = 60 * 60 * 1000;
const MODEL_CATALOG_CACHE_VERSION = 1;

/** `$XDG_CACHE_HOME/omp-antigravity/agy-model-catalog.json` (default `~/.cache`). */
export function resolveModelCatalogCachePath(
  env: Readonly<Record<string, string | undefined>> = process.env
): string {
  const cacheHome = asNonEmptyString(env.XDG_CACHE_HOME) ?? path.join(os.homedir(), ".cache");
  return path.join(cacheHome, "omp-antigravity", "agy-model-catalog.json");
}

function readCachedModelCatalog(
  cachePath: string,
  binaryKey: string,
  now: number
): AgyAcpSessionCatalog | undefined {
  try {
    const cached: unknown = JSON.parse(fs.readFileSync(cachePath, "utf8"));
    if (
      !isRecord(cached) ||
      cached.version !== MODEL_CATALOG_CACHE_VERSION ||
      cached.binaryKey !== binaryKey ||
      typeof cached.fetchedAt !== "number" ||
      now < cached.fetchedAt ||
      now - cached.fetchedAt >= MODEL_CATALOG_CACHE_TTL_MS ||
      !isRecord(cached.catalog) ||
      !Array.isArray(cached.catalog.configOptions) ||
      !Array.isArray(cached.catalog.availableModels)
    ) {
      return undefined;
    }
    return cached.catalog as unknown as AgyAcpSessionCatalog;
  } catch {
    return undefined;
  }
}

function writeCachedModelCatalog(
  cachePath: string,
  binaryKey: string,
  fetchedAt: number,
  catalog: AgyAcpSessionCatalog
): void {
  const tmpPath = `${cachePath}.${process.pid}.tmp`;
  try {
    fs.mkdirSync(path.dirname(cachePath), { recursive: true });
    fs.writeFileSync(
      tmpPath,
      JSON.stringify({ version: MODEL_CATALOG_CACHE_VERSION, binaryKey, fetchedAt, catalog })
    );
    fs.renameSync(tmpPath, cachePath);
  } catch {
    // A cache write failure only costs a re-discovery on the next start.
    fs.rmSync(tmpPath, { force: true });
  }
}

/**
 * Lists the models the signed-in `agy` account offers. Serves the catalog cached by a
 * previous discovery with the same `agy` binary for up to `MODEL_CATALOG_CACHE_TTL_MS`;
 * otherwise spawns one short-lived unmodified `agy acp --stdio` (`initialize` + `session/new`
 * in an empty directory, then teardown) and caches its catalog. Rejects when `agy` is missing,
 * not signed in, times out, or reports no models; failures are never cached.
 */
export async function discoverAntigravityModels(options?: {
  readonly binary?: string;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly timeoutMs?: number;
  readonly now?: number;
}): Promise<AntigravityProviderModelConfig[]> {
  const rawEnv = options?.env ?? process.env;
  const binary = options?.binary ?? resolveAgyBinary({ env: rawEnv });
  const cachePath = resolveModelCatalogCachePath(rawEnv);
  const now = options?.now ?? Date.now();
  // Path plus size and mtime, so an in-place upgrade of the same path re-discovers too.
  const binaryStat = fs.statSync(binary);
  const binaryKey = `${binary}:${binaryStat.size}:${binaryStat.mtimeMs}`;

  const cached = readCachedModelCatalog(cachePath, binaryKey, now);
  if (cached) {
    const models = buildAntigravityModelsFromCatalog(cached);
    if (models.length > 0) {
      return models;
    }
  }

  fs.mkdirSync(MODEL_DISCOVERY_CWD, { recursive: true });
  const catalog = await discoverAgyAcpSessionCatalog({
    binary,
    env: buildAgyEnv(rawEnv),
    cwd: MODEL_DISCOVERY_CWD,
    timeoutMs: options?.timeoutMs,
  });
  const models = buildAntigravityModelsFromCatalog(catalog);
  if (models.length === 0) {
    throw new Error("agy acp session/new reported no models.");
  }
  writeCachedModelCatalog(cachePath, binaryKey, now, catalog);
  return models;
}

/** Model discovery is on unless `OMP_AGY_DISCOVER_MODELS` is `0`/`false`/`off`/`no`. */
export function isModelDiscoveryEnabled(
  env: Readonly<Record<string, string | undefined>> = process.env
): boolean {
  const flag = asNonEmptyString(env.OMP_AGY_DISCOVER_MODELS)?.toLowerCase();
  return flag === undefined || !DISABLED_FLAG_VALUES.has(flag);
}

/**
 * Maps OMP's `options.reasoning` level (plus `minimizeEffort` / `disableReasoning`)
 * to a valid `agy --effort` value for `model`.
 * Returns `undefined` for models that do not support `--effort` (e.g. orchestrators).
 */
export function resolveProviderEffort(
  model: StreamProviderModel,
  requestedReasoning: string | undefined,
  options?: {
    readonly minimizeEffort?: boolean;
    readonly disableReasoning?: boolean;
  }
): AgyEffort | undefined {
  const catalogModel = MODEL_CONFIG_BY_ID.get(model.id);
  const efforts = model.thinking?.efforts ?? catalogModel?.thinking?.efforts;
  if (!efforts || efforts.length === 0) {
    return undefined;
  }

  if (options?.minimizeEffort === true || options?.disableReasoning === true) {
    return efforts[0];
  }

  const normalized = asNonEmptyString(requestedReasoning)?.toLowerCase();
  if (!normalized || normalized === "off" || normalized === "none" || normalized === "auto") {
    const def = model.thinking?.defaultLevel ?? catalogModel?.thinking?.defaultLevel;
    return def && efforts.includes(def) ? def : efforts[efforts.length - 1];
  }

  if (efforts.includes(normalized as AgyEffort)) {
    return normalized as AgyEffort;
  }

  const reqRank = EFFORT_RANK[normalized];
  if (reqRank !== undefined) {
    // Clamp below minimum -> lowest supported; above maximum -> highest supported.
    let best = efforts[0]!;
    let bestDist = Math.abs((EFFORT_RANK[best] ?? 0) - reqRank);
    for (const candidate of efforts) {
      const dist = Math.abs((EFFORT_RANK[candidate] ?? 0) - reqRank);
      if (dist < bestDist) {
        best = candidate;
        bestDist = dist;
      }
    }
    return best;
  }

  const def = model.thinking?.defaultLevel ?? catalogModel?.thinking?.defaultLevel;
  return def && efforts.includes(def) ? def : efforts[0];
}

export interface ProviderMessage {
  readonly role?: string;
  readonly content?: unknown;
  readonly providerPayload?: unknown;
  readonly stopReason?: string;
}

export interface ExtractedProviderPrompt {
  readonly prompt: string;
  readonly conversationId?: string;
}

export interface ExtractProviderPromptOptions {
  /**
   * When true (OMP ephemeral/side requests such as recap, composer-prediction,
   * compaction handoff, or completion probes), never resume the live session's
   * native `agy` conversation ID so side requests cannot pollute or collide with
   * the user's primary conversation.
   */
  readonly isolateConversation?: boolean;
}

/**
 * Returns true when OMP invoked `streamSimple` for an ephemeral/side request
 * (recap, composer-prediction, compaction handoff, completion probe, etc.)
 * rather than the user's primary conversation turn.
 */
export function isSideRequestOptions(options?: StreamProviderOptions): boolean {
  return Boolean(
    options?.parentSessionId ||
      options?.initiatorOverride === "agent" ||
      (typeof options?.sessionId === "string" && options.sessionId.includes(":side:"))
  );
}

function extractTextFromMessageContent(content: unknown): string {
  if (typeof content === "string") {
    return content.replace(SYSTEM_REMINDER_BLOCK, "").trim();
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const block of content) {
    if (isRecord(block) && block.type === "text" && typeof block.text === "string") {
      const cleaned = block.text.replace(SYSTEM_REMINDER_BLOCK, "").trim();
      if (cleaned.length > 0) {
        parts.push(cleaned);
      }
    }
  }
  return parts.join("\n").trim();
}

function extractAgyConversationId(payload: unknown): string | undefined {
  if (!isRecord(payload) || payload.type !== ANTIGRAVITY_PAYLOAD_TYPE) {
    return undefined;
  }
  const id = asNonEmptyString(payload.conversationId);
  return id && UUID_PATTERN.test(id) ? id : undefined;
}

function formatBoundedHandoffBlock(turns: readonly string[]): string {
  const joined = turns.join("\n\n");
  if (joined.length <= MAX_HANDOFF_CONTEXT_CHARS) {
    return joined;
  }
  return `...\n${joined.slice(-MAX_HANDOFF_CONTEXT_CHARS)}`;
}

/**
 * Extracts only the user prompt (and native Antigravity `conversationId` if resuming)
 * from OMP's message array. Never includes OMP's systemPrompt, tool schemas, or
 * internal `<system-reminder>` / `custom` messages.
 */
export function extractProviderPrompt(
  messages: readonly ProviderMessage[],
  options?: ExtractProviderPromptOptions
): ExtractedProviderPrompt {
  const isolate = options?.isolateConversation === true;

  let lastCompletedAgyIndex = -1;
  let resumeConversationId: string | undefined;

  if (!isolate) {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const msg = messages[i];
      if (msg?.role !== "assistant") {
        continue;
      }
      const convId = extractAgyConversationId(msg.providerPayload);
      if (!convId) {
        continue;
      }
      if (!resumeConversationId) {
        resumeConversationId = convId;
      }
      if (msg.stopReason !== "error" && msg.stopReason !== "aborted") {
        lastCompletedAgyIndex = i;
        break;
      }
    }
  }

  // Resuming an existing completed native Antigravity conversation: send only delta turns.
  if (lastCompletedAgyIndex >= 0 && resumeConversationId) {
    const delta = messages.slice(lastCompletedAgyIndex + 1);
    const hasForeignAssistant = delta.some(
      (msg) =>
        msg?.role === "assistant" &&
        extractAgyConversationId(msg.providerPayload) === undefined &&
        extractTextFromMessageContent(msg.content).length > 0
    );

    if (hasForeignAssistant) {
      let lastUserEnd = delta.length - 1;
      while (lastUserEnd >= 0 && delta[lastUserEnd]?.role !== "user") {
        lastUserEnd -= 1;
      }
      if (lastUserEnd >= 0) {
        let trailingUserStart = lastUserEnd;
        while (trailingUserStart > 0 && delta[trailingUserStart - 1]?.role === "user") {
          trailingUserStart -= 1;
        }
        const latestParts: string[] = [];
        for (let i = trailingUserStart; i <= lastUserEnd; i += 1) {
          const text = extractTextFromMessageContent(delta[i]?.content);
          if (text.length > 0) {
            latestParts.push(text);
          }
        }
        const latestPrompt = latestParts.join("\n\n").trim();
        const intermediateTurns: string[] = [];
        for (let i = 0; i < trailingUserStart; i += 1) {
          const msg = delta[i];
          if (msg?.role !== "user" && msg?.role !== "assistant") {
            continue;
          }
          if (
            msg.role === "assistant" &&
            extractAgyConversationId(msg.providerPayload) !== undefined
          ) {
            continue;
          }
          const text = extractTextFromMessageContent(msg.content);
          if (text.length > 0) {
            intermediateTurns.push(`${msg.role === "user" ? "User" : "Assistant"}: ${text}`);
          }
        }
        if (latestPrompt.length > 0) {
          if (intermediateTurns.length === 0) {
            return { prompt: latestPrompt, conversationId: resumeConversationId };
          }
          const priorBlock = formatBoundedHandoffBlock(intermediateTurns);
          return {
            prompt: `Prior turns handled by another model since our last Antigravity turn:\n\n${priorBlock}\n\nCurrent request:\n${latestPrompt}`,
            conversationId: resumeConversationId,
          };
        }
      }
    }

    const newUserParts: string[] = [];
    const developerParts: string[] = [];
    for (const msg of delta) {
      if (msg?.role === "user") {
        const text = extractTextFromMessageContent(msg.content);
        if (text.length > 0) {
          newUserParts.push(text);
        }
      } else if (msg?.role === "developer") {
        const text = extractTextFromMessageContent(msg.content);
        if (text.length > 0) {
          developerParts.push(text);
        }
      }
    }
    const prompt = (newUserParts.length > 0 ? newUserParts : developerParts)
      .join("\n\n")
      .trim();
    if (!prompt) {
      throw new Error(
        "Antigravity provider received no new user prompt to send for this turn."
      );
    }
    return { prompt, conversationId: resumeConversationId };
  }

  // Fresh native Antigravity conversation (or isolated side turn, or retry after failed first turn):
  // extract trailing user message(s), falling back to trailing developer continuation if none.
  let targetRole: "user" | "developer" = "user";
  let lastPromptEnd = messages.length - 1;
  while (lastPromptEnd >= 0 && messages[lastPromptEnd]?.role !== "user") {
    lastPromptEnd -= 1;
  }
  if (lastPromptEnd < 0) {
    targetRole = "developer";
    lastPromptEnd = messages.length - 1;
    while (lastPromptEnd >= 0 && messages[lastPromptEnd]?.role !== "developer") {
      lastPromptEnd -= 1;
    }
  }
  if (lastPromptEnd < 0) {
    throw new Error("Antigravity provider received no user message.");
  }

  let trailingPromptStart = lastPromptEnd;
  while (
    trailingPromptStart > 0 &&
    messages[trailingPromptStart - 1]?.role === targetRole
  ) {
    trailingPromptStart -= 1;
  }

  const latestPromptParts: string[] = [];
  for (let i = trailingPromptStart; i <= lastPromptEnd; i += 1) {
    const text = extractTextFromMessageContent(messages[i]?.content);
    if (text.length > 0) {
      latestPromptParts.push(text);
    }
  }
  const latestPrompt = latestPromptParts.join("\n\n").trim();
  if (!latestPrompt) {
    throw new Error("Antigravity provider received an empty user prompt.");
  }

  // If retrying a failed/aborted first Antigravity turn that already created a conversation ID,
  // resume that conversation with just the request rather than re-inlining prior handoff context.
  if (resumeConversationId) {
    return { prompt: latestPrompt, conversationId: resumeConversationId };
  }

  // If switching mid-session from another model (or running an isolated side request),
  // include a bounded plain-text handoff of earlier user/assistant messages.
  const priorTurns: string[] = [];
  for (let i = 0; i < trailingPromptStart; i += 1) {
    const msg = messages[i];
    if (msg?.role !== "user" && msg?.role !== "assistant") {
      continue;
    }
    const text = extractTextFromMessageContent(msg.content);
    if (text.length > 0) {
      priorTurns.push(`${msg.role === "user" ? "User" : "Assistant"}: ${text}`);
    }
  }

  if (priorTurns.length === 0) {
    return { prompt: latestPrompt };
  }

  const priorBlock = formatBoundedHandoffBlock(priorTurns);
  return {
    prompt: `Prior conversation context before handing off to Antigravity:\n\n${priorBlock}\n\nCurrent request:\n${latestPrompt}`,
  };
}

interface AssistantTextBlock {
  type: "text";
  text: string;
}

interface AssistantThinkingBlock {
  type: "thinking";
  thinking: string;
}

type AssistantContentBlock = AssistantTextBlock | AssistantThinkingBlock;

export interface ProviderAssistantMessage {
  role: "assistant";
  content: AssistantContentBlock[];
  api: string;
  provider: string;
  model: string;
  usage: {
    input: number;
    output: number;
    cacheRead: number;
    cacheWrite: number;
    totalTokens: number;
    contextTokens?: number;
    reasoningTokens?: number;
    cost: {
      input: number;
      output: number;
      cacheRead: number;
      cacheWrite: number;
      total: number;
    };
  };
  stopReason: "stop" | "length" | "aborted" | "error";
  timestamp: number;
  duration?: number;
  ttft?: number;
  errorMessage?: string;
  errorStatus?: number;
  providerPayload?: {
    readonly type: typeof ANTIGRAVITY_PAYLOAD_TYPE;
    readonly conversationId: string;
  };
}

export type ProviderStreamEvent =
  | { type: "start"; partial: ProviderAssistantMessage }
  | { type: "thinking_start"; contentIndex: number; partial: ProviderAssistantMessage }
  | {
      type: "thinking_delta";
      contentIndex: number;
      delta: string;
      partial: ProviderAssistantMessage;
    }
  | {
      type: "thinking_end";
      contentIndex: number;
      content: string;
      partial: ProviderAssistantMessage;
    }
  | { type: "text_start"; contentIndex: number; partial: ProviderAssistantMessage }
  | {
      type: "text_delta";
      contentIndex: number;
      delta: string;
      partial: ProviderAssistantMessage;
    }
  | {
      type: "text_end";
      contentIndex: number;
      content: string;
      partial: ProviderAssistantMessage;
    }
  | { type: "done"; reason: "stop" | "length"; message: ProviderAssistantMessage }
  | { type: "error"; reason: "aborted" | "error"; error: ProviderAssistantMessage };

/**
 * Self-contained AssistantMessageEventStream implementation matching OMP's EventStream
 * contract (`push`, `end`, `fail`, `result()`, `[Symbol.asyncIterator]()`).
 */
export class AssistantEventStream {
  readonly #queue: ProviderStreamEvent[] = [];
  #head = 0;
  readonly #waiting: Array<{
    resolve: (res: IteratorResult<ProviderStreamEvent, void>) => void;
    reject: (err: unknown) => void;
  }> = [];
  done = false;
  #failed = false;
  #failureError: unknown;
  #resultSettled = false;
  readonly #finalPromise: Promise<ProviderAssistantMessage>;
  readonly #resolveFinal: (msg: ProviderAssistantMessage) => void;
  readonly #rejectFinal: (err: unknown) => void;

  constructor() {
    let resolveFn!: (msg: ProviderAssistantMessage) => void;
    let rejectFn!: (err: unknown) => void;
    this.#finalPromise = new Promise<ProviderAssistantMessage>((res, rej) => {
      resolveFn = res;
      rejectFn = rej;
    });
    this.#finalPromise.catch(() => {});
    this.#resolveFinal = resolveFn;
    this.#rejectFinal = rejectFn;
  }

  push(event: ProviderStreamEvent): void {
    if (this.done) {
      return;
    }
    if (event.type === "done" || event.type === "error") {
      this.done = true;
      this.#resultSettled = true;
      this.#resolveFinal(event.type === "done" ? event.message : event.error);
    }
    const waiter = this.#waiting.shift();
    if (waiter) {
      waiter.resolve({ value: event, done: false });
    } else {
      this.#queue.push(event);
    }
    if (this.done) {
      while (this.#waiting.length > 0) {
        this.#waiting.shift()?.resolve({ value: undefined, done: true });
      }
    }
  }

  end(message?: ProviderAssistantMessage): void {
    this.done = true;
    if (message !== undefined) {
      this.#resultSettled = true;
      this.#resolveFinal(message);
    } else if (!this.#resultSettled) {
      this.#resultSettled = true;
      this.#rejectFinal(new Error("Antigravity stream ended without a final result."));
    }
    while (this.#waiting.length > 0) {
      this.#waiting.shift()?.resolve({ value: undefined, done: true });
    }
  }

  fail(err: unknown): void {
    if (this.done) {
      return;
    }
    this.done = true;
    this.#failed = true;
    this.#failureError = err;
    this.#resultSettled = true;
    this.#rejectFinal(err);
    while (this.#waiting.length > 0) {
      this.#waiting.shift()?.reject(err);
    }
  }

  result(): Promise<ProviderAssistantMessage> {
    return this.#finalPromise;
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<ProviderStreamEvent, void, void> {
    while (true) {
      if (this.#head < this.#queue.length) {
        const value = this.#queue[this.#head]!;
        this.#head += 1;
        if (this.#head === this.#queue.length) {
          this.#queue.length = 0;
          this.#head = 0;
        }
        yield value;
      } else if (this.#failed) {
        throw this.#failureError;
      } else if (this.done) {
        return;
      } else {
        const next = await new Promise<IteratorResult<ProviderStreamEvent, void>>(
          (resolve, reject) => {
            this.#waiting.push({ resolve, reject });
          }
        );
        if (next.done) {
          return;
        }
        yield next.value;
      }
    }
  }
}

export interface StreamProviderModel {
  readonly id: string;
  readonly api: string;
  readonly provider: string;
  readonly thinking?: {
    readonly efforts?: readonly AgyEffort[];
    readonly defaultLevel?: AgyEffort;
  };
}

export interface StreamProviderContext {
  readonly messages: readonly ProviderMessage[];
  readonly systemPrompt?: unknown;
  readonly tools?: unknown;
}

export type ProviderTransport = "acp" | "print";

export interface AcpExecutionPolicy {
  readonly role: AgyAcpPoolRole;
  readonly autoApprove: boolean;
  readonly mode?: AgyMode;
  readonly attachMcpServers: boolean;
  readonly sideNoTools: boolean;
}

export interface AbortableSerialQueue {
  enqueue<T>(task: () => Promise<T>, signal?: AbortSignal): Promise<T | undefined>;
}

export interface OmpExtensionUIContext {
  notify?: (message: string, level?: "info" | "warning" | "error") => void;
  select?: (
    title: string,
    items: string[],
    options?: { readonly signal?: AbortSignal }
  ) => Promise<string | undefined>;
}

export interface ProviderUiContext {
  readonly hasUI: boolean;
  readonly ui?: OmpExtensionUIContext;
  readonly promptQueue?: AbortableSerialQueue;
}

export interface StreamProviderOptions {
  readonly cwd?: string;
  readonly reasoning?: string;
  readonly minimizeEffort?: boolean;
  readonly disableReasoning?: boolean;
  readonly toolChoice?: unknown;
  readonly signal?: AbortSignal;
  readonly sessionId?: string;
  readonly parentSessionId?: string;
  readonly initiatorOverride?: string;
  readonly binary?: string;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly acpPool?: AgyAcpPool;
  readonly uiContext?: ProviderUiContext;
}

/**
 * Resolves the active provider transport: compliant `agy acp --stdio` by default,
 * with instant runtime rollback to `agy -p` via `OMP_AGY_TRANSPORT=print`.
 */
export function resolveProviderTransport(
  env: Readonly<Record<string, string | undefined>> = process.env
): ProviderTransport {
  return env.OMP_AGY_TRANSPORT?.trim().toLowerCase() === "print" ? "print" : "acp";
}

/**
 * Computes ACP pool role, permission approval mode, session mode, and additive MCP
 * attachment policy. Enforces non-yolo defense-in-depth for `sideNoTools` turns.
 */
export function resolveAcpExecutionPolicy(params: {
  readonly sideRequest: boolean;
  readonly toolChoice?: unknown;
  readonly hasInteractiveUi: boolean;
  readonly env?: Readonly<Record<string, string | undefined>>;
}): AcpExecutionPolicy {
  const env = params.env ?? process.env;
  const sideNoTools = params.sideRequest && params.toolChoice === "none";
  if (sideNoTools) {
    return {
      role: "side",
      autoApprove: false,
      mode: "plan",
      attachMcpServers: false,
      sideNoTools: true,
    };
  }
  const autoApprove =
    env.OMP_AGY_ACP_PERMISSIONS?.trim().toLowerCase() === "auto-approve" ||
    !params.hasInteractiveUi;
  if (params.sideRequest) {
    return {
      role: "side",
      autoApprove,
      mode: undefined,
      attachMcpServers: false,
      sideNoTools: false,
    };
  }
  return {
    role: "main",
    autoApprove,
    mode: undefined,
    attachMcpServers: true,
    sideNoTools: false,
  };
}

const DEFAULT_OMP_DELEGATE_MAX_DEPTH = 2;
const DISABLED_FLAG_VALUES: ReadonlySet<string> = new Set(["0", "false", "off", "no"]);

function isExecutableFile(candidate: string): boolean {
  try {
    const stat = fs.statSync(candidate);
    if (!stat.isFile()) {
      return false;
    }
    fs.accessSync(candidate, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

/**
 * Resolves an executable `bun` binary for running the built-in `omp-delegate-mcp.ts`
 * stdio server. Never assumes `process.execPath` is `bun` (inside compiled `omp`,
 * `process.execPath` points to `omp`).
 */
export function resolveBunBinary(
  env: Readonly<Record<string, string | undefined>> = process.env
): string | undefined {
  const explicit = asNonEmptyString(env.OMP_AGY_DELEGATE_BUN);
  if (explicit) {
    const resolved = path.resolve(explicit);
    return isExecutableFile(resolved) ? resolved : undefined;
  }

  const pathDirs = (env.PATH ?? "")
    .split(path.delimiter)
    .map((dir) => dir.trim())
    .filter((dir) => dir.length > 0);
  for (const dir of pathDirs) {
    const candidate = path.join(dir, "bun");
    if (isExecutableFile(candidate)) {
      return candidate;
    }
  }

  const homeFallback = path.join(os.homedir(), ".bun", "bin", "bun");
  if (isExecutableFile(homeFallback)) {
    return homeFallback;
  }

  const execBase = path.basename(process.execPath).toLowerCase();
  if ((execBase === "bun" || execBase === "bun.exe") && isExecutableFile(process.execPath)) {
    return process.execPath;
  }

  return undefined;
}

/**
 * Builds the built-in additive `omp-delegate` stdio MCP server config for primary ACP
 * sessions, passing the active OMP profile/workspace context. Returns `undefined` when
 * disabled (`OMP_AGY_DELEGATE_MCP=0`), past recursion depth, or when `bun`/`omp-delegate-mcp.ts`
 * is unavailable.
 */
export function resolveBuiltinOmpDelegateMcpServer(params: {
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly sessionCwd: string;
  readonly scriptPath?: string;
  readonly bunBinary?: string;
}): AgyAcpMcpServerConfig | undefined {
  const env = params.env ?? process.env;
  const toggle = env.OMP_AGY_DELEGATE_MCP?.trim().toLowerCase();
  if (toggle && DISABLED_FLAG_VALUES.has(toggle)) {
    return undefined;
  }

  const rawDepth = env.OMP_DELEGATE_DEPTH?.trim();
  const depth = rawDepth ? Number.parseInt(rawDepth, 10) : 0;
  if (Number.isFinite(depth) && depth >= DEFAULT_OMP_DELEGATE_MAX_DEPTH) {
    return undefined;
  }

  const scriptPath =
    params.scriptPath ??
    path.resolve(path.dirname(fileURLToPath(import.meta.url)), "omp-delegate-mcp.ts");
  if (!fs.existsSync(scriptPath)) {
    return undefined;
  }

  const bunBinary = params.bunBinary ?? resolveBunBinary(env);
  if (!bunBinary) {
    return undefined;
  }

  const envMap = new Map<string, string>();
  envMap.set("OMP_DELEGATE_CWD", path.resolve(params.sessionCwd));
  if (Number.isFinite(depth) && depth > 0) {
    envMap.set("OMP_DELEGATE_DEPTH", String(depth));
  }
  for (const key of ["OMP_HOME", "OMP_PROFILE", "PI_PROFILE", "PI_CODING_AGENT_DIR", "OMP_BIN"]) {
    const val = asNonEmptyString(env[key]);
    if (val) {
      envMap.set(key, val);
    }
  }
  if (!envMap.has("OMP_BIN")) {
    const execBase = path.basename(process.execPath).toLowerCase();
    if (execBase === "omp" && isExecutableFile(process.execPath)) {
      envMap.set("OMP_BIN", process.execPath);
    }
  }

  const sortedEnv = Array.from(envMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([name, value]) => ({ name, value }));

  return {
    name: "omp-delegate",
    command: bunBinary,
    args: [scriptPath],
    env: sortedEnv,
  };
}

/**
 * Resolves the complete ordered list of additive ACP `mcpServers` for a session:
 *   - Side turns ALWAYS receive `[]`.
 *   - Main turns auto-attach built-in `omp-delegate` (unless disabled or overridden by an
 *     explicit `"omp-delegate"` entry in `OMP_AGY_MCP_SERVERS_JSON`), followed by any extra
 *     user-configured servers from `OMP_AGY_MCP_SERVERS_JSON`.
 */
export function resolveAcpMcpServers(params: {
  readonly attachMcpServers: boolean;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly sessionCwd: string;
}): AgyAcpMcpServerConfig[] {
  if (!params.attachMcpServers) {
    return [];
  }
  const extraServers = parseExtraMcpServersEnv(params.env);
  const hasExplicitDelegate = extraServers.some((server) => server.name === "omp-delegate");
  if (hasExplicitDelegate) {
    return extraServers;
  }
  const builtIn = resolveBuiltinOmpDelegateMcpServer({
    env: params.env,
    sessionCwd: params.sessionCwd,
  });
  return builtIn ? [builtIn, ...extraServers] : extraServers;
}

/**
 * FIFO serial queue whose queued waiters unwind immediately when their AbortSignal fires,
 * preventing an aborted turn from stalling behind an earlier turn's modal UI prompt.
 */
export function createAbortableSerialQueue(): AbortableSerialQueue {
  let active = false;
  interface QueueWaiter {
    readonly run: () => void;
    readonly abort: () => void;
    settled: boolean;
  }
  const waiters: QueueWaiter[] = [];

  const pump = () => {
    if (active) {
      return;
    }
    while (waiters.length > 0) {
      const next = waiters.shift()!;
      if (next.settled) {
        continue;
      }
      active = true;
      next.run();
      return;
    }
  };

  return {
    enqueue<T>(task: () => Promise<T>, signal?: AbortSignal): Promise<T | undefined> {
      if (signal?.aborted) {
        return Promise.resolve(undefined);
      }

      return new Promise<T | undefined>((resolve, reject) => {
        let onAbort: (() => void) | undefined;
        const cleanupAbort = () => {
          if (onAbort && signal) {
            signal.removeEventListener("abort", onAbort);
            onAbort = undefined;
          }
        };

        const waiter: QueueWaiter = {
          settled: false,
          run: () => {
            waiter.settled = true;
            cleanupAbort();
            if (signal?.aborted) {
              active = false;
              resolve(undefined);
              pump();
              return;
            }
            Promise.resolve()
              .then(task)
              .then(
                (val) => {
                  active = false;
                  resolve(val);
                  pump();
                },
                (err) => {
                  active = false;
                  reject(err);
                  pump();
                }
              );
          },
          abort: () => {
            if (waiter.settled) {
              return;
            }
            waiter.settled = true;
            cleanupAbort();
            const idx = waiters.indexOf(waiter);
            if (idx >= 0) {
              waiters.splice(idx, 1);
            }
            resolve(undefined);
          },
        };

        if (signal) {
          onAbort = () => waiter.abort();
          signal.addEventListener("abort", onAbort, { once: true });
        }

        waiters.push(waiter);
        pump();
      });
    },
  };
}

/**
 * Deterministic ACP `session/request_permission` responder:
 *   - Fails closed (`cancelled`) on `sideNoTools`, aborted signals, missing/non-interactive UI,
 *     or dismissed/throwing prompts.
 *   - Serializes interactive `ctx.ui.select` calls through an abort-aware FIFO queue and
 *     disambiguates duplicate option labels 1:1 back to server `optionId`.
 */
export async function handleAcpPermissionRequest(
  req: AgyAcpPermissionRequest,
  opts: {
    readonly hasUI: boolean;
    readonly ui?: OmpExtensionUIContext;
    readonly promptQueue?: AbortableSerialQueue;
    readonly sideNoTools: boolean;
    readonly autoApprove: boolean;
    readonly signal?: AbortSignal;
  }
): Promise<AgyAcpPermissionDecision> {
  if (opts.sideNoTools || opts.signal?.aborted) {
    return { outcome: { outcome: "cancelled" } };
  }
  if (
    !opts.hasUI ||
    typeof opts.ui?.select !== "function" ||
    opts.autoApprove ||
    req.options.length === 0
  ) {
    return { outcome: { outcome: "cancelled" } };
  }

  const labelCounts = new Map<string, number>();
  for (const opt of req.options) {
    labelCounts.set(opt.name, (labelCounts.get(opt.name) ?? 0) + 1);
  }

  const labelToOptionId = new Map<string, string>();
  const labels: string[] = [];
  for (let i = 0; i < req.options.length; i += 1) {
    const opt = req.options[i]!;
    let label =
      (labelCounts.get(opt.name) ?? 0) > 1 ? `${opt.name} (${opt.optionId})` : opt.name;
    if (labelToOptionId.has(label)) {
      label = `${label} #${i + 1}`;
    }
    labelToOptionId.set(label, opt.optionId);
    labels.push(label);
  }

  const toolName = req.toolCall?.title ?? req.toolCall?.name ?? "tool call";
  const rawInput = req.toolCall?.rawInput ?? req.toolCall?.args;
  const paramsSummary = summarizeToolParameters(rawInput);
  const title = paramsSummary
    ? `Antigravity permission: ${toolName} (${paramsSummary})`
    : `Antigravity permission: ${toolName}`;

  const runSelect = async (): Promise<string | undefined> => {
    if (opts.signal?.aborted) {
      return undefined;
    }
    return opts.ui!.select!(title, labels, { signal: opts.signal });
  };

  try {
    const selectedLabel = opts.promptQueue
      ? await opts.promptQueue.enqueue(runSelect, opts.signal)
      : await runSelect();
    if (selectedLabel && !opts.signal?.aborted) {
      const optionId = labelToOptionId.get(selectedLabel);
      if (optionId) {
        return { outcome: { outcome: "selected", optionId } };
      }
    }
  } catch {
    // Fail closed on UI prompt errors.
  }
  return { outcome: { outcome: "cancelled" } };
}

function extractStatusFromRecord(record: Readonly<Record<string, unknown>>): number | undefined {
  for (const key of ["http_status", "httpStatus", "status_code", "http_code", "code"]) {
    const val = asFiniteNumber(record[key]);
    if (val !== undefined && val >= 100 && val <= 599) {
      return Math.trunc(val);
    }
  }
  for (const key of ["status", "canonical_status", "error_code", "short_error"]) {
    const str = asNonEmptyString(record[key])?.toUpperCase();
    if (str && CANONICAL_STATUS_TO_HTTP[str] !== undefined) {
      return CANONICAL_STATUS_TO_HTTP[str];
    }
  }
  return undefined;
}

function extractAcpErrorStatus(err: unknown): number | undefined {
  if (err instanceof AgyAcpRpcError) {
    if (isRecord(err.data)) {
      const fromData = extractStatusFromRecord(err.data);
      if (fromData !== undefined) {
        return fromData;
      }
    } else if (typeof err.data === "string") {
      const fromDataStr = parseAgyErrorStatus(err.data);
      if (fromDataStr !== undefined) {
        return fromDataStr;
      }
    }
    const fromMsg = parseAgyErrorStatus(err.message);
    if (fromMsg !== undefined) {
      return fromMsg;
    }
    for (const [canonical, status] of Object.entries(CANONICAL_STATUS_TO_HTTP)) {
      if (err.message.toUpperCase().includes(canonical)) {
        return status;
      }
    }
    if (err.turnStderrDelta) {
      return parseAgyErrorStatus(err.turnStderrDelta);
    }
    return undefined;
  }
  if (err instanceof AgyAcpConnectionError && err.turnStderrDelta) {
    return parseAgyErrorStatus(err.turnStderrDelta);
  }
  return undefined;
}

/**
 * Compliant OMP `streamSimple` provider implementation wrapping unmodified `agy`
 * as a third-party UI:
 *   - Uses compliant `agy acp --stdio` by default (`OMP_AGY_TRANSPORT=print` rolls back
 *     instantly to single-shot `agy -p` stream-json mode).
 *   - Never strips Antigravity tools, never uses `bridge.md` or `--ide-mcp-port`,
 *     never sends OMP's systemPrompt or tool definitions, and never emits toolCall
 *     turns back to OMP's external agent loop.
 *   - Streams native thinking (`agent_thought_chunk`), tool progress, and response text
 *     directly into OMP's UI.
 */
export function streamAntigravityProvider(
  model: StreamProviderModel,
  context: StreamProviderContext,
  options?: StreamProviderOptions
): AssistantEventStream {
  const stream = new AssistantEventStream();
  const startedAt = performance.now();
  const sideRequest = isSideRequestOptions(options);
  const output: ProviderAssistantMessage = {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { ...ZERO_USAGE_COST },
    },
    stopReason: "stop",
    timestamp: Date.now(),
  };

  let textIndex: number | undefined;
  let thinkingIndex: number | undefined;
  let thinkingStarted = false;
  let lastThinkingEndedWithNewline = true;
  let streamedTextLength = 0;
  let ttftRecorded = false;
  const seenActiveToolSteps = new Set<number>();
  let lastToolBaseLine: string | undefined;
  let consecutiveToolRepeat = 0;

  const markTtft = () => {
    if (!ttftRecorded) {
      ttftRecorded = true;
      output.ttft = Math.max(0, Math.round(performance.now() - startedAt));
    }
  };

  const closeText = () => {
    if (textIndex === undefined) {
      return;
    }
    const block = output.content[textIndex];
    if (block?.type === "text") {
      stream.push({
        type: "text_end",
        contentIndex: textIndex,
        content: block.text,
        partial: output,
      });
    }
    textIndex = undefined;
  };

  const closeThinking = () => {
    if (thinkingIndex === undefined) {
      return;
    }
    const block = output.content[thinkingIndex];
    if (block?.type === "thinking") {
      stream.push({
        type: "thinking_end",
        contentIndex: thinkingIndex,
        content: block.thinking,
        partial: output,
      });
    }
    thinkingIndex = undefined;
    thinkingStarted = false;
    lastThinkingEndedWithNewline = true;
  };

  const pushThinking = (delta: string) => {
    if (!delta || stream.done) {
      return;
    }
    closeText();
    if (thinkingIndex === undefined) {
      output.content.push({ type: "thinking", thinking: "" });
      thinkingIndex = output.content.length - 1;
      stream.push({ type: "thinking_start", contentIndex: thinkingIndex, partial: output });
    }
    const block = output.content[thinkingIndex];
    if (block?.type === "thinking") {
      block.thinking += delta;
      thinkingStarted = true;
      lastThinkingEndedWithNewline = delta.endsWith("\n");
      stream.push({
        type: "thinking_delta",
        contentIndex: thinkingIndex,
        delta,
        partial: output,
      });
    }
  };

  const pushToolLine = (toolName: string, paramsSummary?: string) => {
    const baseLine = paramsSummary
      ? `[agy: ${toolName}] ${paramsSummary}`
      : `[agy: ${toolName}]`;
    let renderedLine: string;
    if (baseLine === lastToolBaseLine) {
      consecutiveToolRepeat += 1;
      renderedLine = `${baseLine} (×${consecutiveToolRepeat})\n`;
    } else {
      lastToolBaseLine = baseLine;
      consecutiveToolRepeat = 1;
      renderedLine = `${baseLine}\n`;
    }
    const prefix = thinkingStarted && !lastThinkingEndedWithNewline ? "\n" : "";
    pushThinking(`${prefix}${renderedLine}`);
  };

  const pushText = (delta: string) => {
    if (!delta || stream.done) {
      return;
    }
    closeThinking();
    if (textIndex === undefined) {
      output.content.push({ type: "text", text: "" });
      textIndex = output.content.length - 1;
      stream.push({ type: "text_start", contentIndex: textIndex, partial: output });
    }
    const block = output.content[textIndex];
    if (block?.type === "text") {
      block.text += delta;
      streamedTextLength += delta.length;
      stream.push({
        type: "text_delta",
        contentIndex: textIndex,
        delta,
        partial: output,
      });
    }
  };

  const failOutput = (
    reason: "aborted" | "error",
    message: string,
    errorStatus?: number
  ) => {
    closeText();
    closeThinking();
    if (output.duration === undefined) {
      output.duration = Math.max(0, Math.round(performance.now() - startedAt));
    }
    output.stopReason = reason;
    output.errorMessage = message;
    if (errorStatus !== undefined) {
      output.errorStatus = errorStatus;
    }
    stream.push({ type: "error", reason, error: output });
  };

  const setConversationPayload = (conversationId: string) => {
    if (sideRequest || !conversationId || !UUID_PATTERN.test(conversationId)) {
      return;
    }
    output.providerPayload = {
      type: ANTIGRAVITY_PAYLOAD_TYPE,
      conversationId,
    };
  };

  stream.push({ type: "start", partial: output });

  (async () => {
    const rawEnv = options?.env ?? process.env;
    const transport = resolveProviderTransport(rawEnv);
    const uiCtx = options?.uiContext;
    const hasInteractiveUi =
      uiCtx?.hasUI === true && typeof uiCtx.ui?.select === "function";
    const policy = resolveAcpExecutionPolicy({
      sideRequest,
      toolChoice: options?.toolChoice,
      hasInteractiveUi,
      env: rawEnv,
    });

    const extracted = extractProviderPrompt(context.messages ?? [], {
      isolateConversation: sideRequest,
    });
    const baseCwd = options?.cwd ?? process.cwd();
    const effort = resolveProviderEffort(model, options?.reasoning, {
      minimizeEffort: options?.minimizeEffort,
      disableReasoning: options?.disableReasoning,
    });

    if (extracted.conversationId) {
      setConversationPayload(extracted.conversationId);
    }

    // Shared trust-boundary validation executed identically before branching into ACP or print.
    const validated = validateInvocationParams(
      {
        prompt: extracted.prompt,
        cwd: baseCwd,
        model: model.id,
        effort,
        mode: policy.mode,
        conversation_id: extracted.conversationId,
        disable_slash_commands: true,
      },
      baseCwd
    );

    if (transport === "print") {
      const summary = await runAgySubagent(validated, {
        binary: options?.binary,
        env: options?.env,
        signal: options?.signal,
        onEvent: (event) => {
          if (event.event === "init") {
            setConversationPayload(event.conversationId);
            return;
          }
          if (event.event !== "step_update") {
            return;
          }
          if (!output.providerPayload && event.conversationId) {
            setConversationPayload(event.conversationId);
          }
          if (event.stepType === "tool" && event.state === "ACTIVE") {
            if (event.stepIndex >= 0) {
              if (seenActiveToolSteps.has(event.stepIndex)) {
                return;
              }
              seenActiveToolSteps.add(event.stepIndex);
            }
            pushToolLine(event.toolName ?? "tool", event.toolParamsSummary);
          } else if (event.stepType === "agent_response" && event.textDelta) {
            pushText(event.textDelta);
          }
        },
      });

      output.duration = Math.max(0, Math.round(summary.durationSeconds * 1000));
      if (summary.ttftMs !== undefined) {
        output.ttft = summary.ttftMs;
      }

      if (summary.usage) {
        output.usage.input = summary.usage.inputTokens;
        output.usage.output = summary.usage.outputTokens;
        output.usage.cacheRead = summary.usage.cacheReadTokens;
        output.usage.cacheWrite = 0;
        if (summary.usage.thinkingTokens > 0) {
          output.usage.reasoningTokens = summary.usage.thinkingTokens;
        }
        output.usage.totalTokens =
          summary.usage.inputTokens +
          summary.usage.outputTokens +
          summary.usage.cacheReadTokens;
      }
      if (summary.contextTokens !== undefined) {
        output.usage.contextTokens = summary.contextTokens;
      }

      if (summary.conversationId) {
        setConversationPayload(summary.conversationId);
      }

      if (!summary.ok) {
        failOutput(
          summary.aborted ? "aborted" : "error",
          summary.error ?? "Antigravity CLI failed.",
          summary.errorStatus
        );
        return;
      }

      if (streamedTextLength === 0 && summary.response.length > 0) {
        pushText(summary.response);
      }

      closeText();
      closeThinking();
      output.stopReason = "stop";
      stream.push({ type: "done", reason: "stop", message: output });
      return;
    }

    // Compliant `agy acp --stdio` transport path.
    const mcpServers = resolveAcpMcpServers({
      attachMcpServers: policy.attachMcpServers,
      env: rawEnv,
      sessionCwd: validated.cwd,
    });
    const binary = options?.binary ?? resolveAgyBinary({ env: options?.env });
    const cleanedEnv = buildAgyEnv(options?.env);

    const ownsPool = options?.acpPool === undefined;
    const pool = options?.acpPool ?? new AgyAcpPool();

    const runAcpAttempt = (attemptParams: ValidatedAgyParams) =>
      pool.runPrompt({
        binary,
        env: cleanedEnv,
        role: policy.role,
        autoApprove: policy.autoApprove,
        cwd: attemptParams.cwd,
        prompt: attemptParams.prompt,
        model: attemptParams.model,
        effort: attemptParams.effort,
        mode: policy.mode,
        conversationId: attemptParams.conversationId,
        isolateConversation: sideRequest,
        mcpServers,
        signal: options?.signal,
        onSessionReady: (sid) => {
          setConversationPayload(sid);
        },
        onUpdate: (update) => {
          if (update.kind === "thought") {
            markTtft();
            pushThinking(update.text);
          } else if (update.kind === "text") {
            markTtft();
            pushText(update.text);
          } else if (update.kind === "tool") {
            markTtft();
            const toolName = update.name ?? update.title ?? "tool";
            const summary = summarizeToolParameters(update.rawInput) ??
              (update.name && update.title && update.title !== update.name
                ? update.title
                : undefined);
            pushToolLine(toolName, summary);
          }
        },
        onPermissionRequest: (req) =>
          handleAcpPermissionRequest(req, {
            hasUI: uiCtx?.hasUI === true,
            ui: uiCtx?.ui,
            promptQueue: uiCtx?.promptQueue,
            sideNoTools: policy.sideNoTools,
            autoApprove: policy.autoApprove,
            signal: options?.signal,
          }),
      });

    try {
      let result;
      try {
        result = await runAcpAttempt(validated);
      } catch (err) {
        if (
          err instanceof AgyAcpSessionNotFoundError &&
          !sideRequest &&
          validated.conversationId
        ) {
          // Deterministic self-healing when prior session UUID is missing on disk (-32002 / -32603).
          output.providerPayload = undefined;
          const recovered = extractProviderPrompt(context.messages ?? [], {
            isolateConversation: true,
          });
          const recoveredValidated = validateInvocationParams(
            {
              prompt: recovered.prompt,
              cwd: baseCwd,
              model: model.id,
              effort,
              mode: policy.mode,
              conversation_id: undefined,
              disable_slash_commands: true,
            },
            baseCwd
          );
          result = await runAcpAttempt(recoveredValidated);
        } else {
          throw err;
        }
      }

      output.duration = Math.max(0, Math.round(performance.now() - startedAt));
      setConversationPayload(result.sessionId);

      const u = result.usage;
      if (u) {
        output.usage.input = u.inputTokens;
        output.usage.output = u.outputTokens;
        output.usage.cacheRead = u.cachedReadTokens;
        output.usage.cacheWrite = u.cachedWriteTokens;
        if (u.thoughtTokens > 0) {
          output.usage.reasoningTokens = u.thoughtTokens;
        }
        output.usage.totalTokens =
          u.totalTokens ||
          u.inputTokens + u.outputTokens + u.cachedReadTokens + u.cachedWriteTokens;
      }

      const resolvedContextTokens =
        result.lastUsedContextTokens > 0
          ? result.lastUsedContextTokens
          : output.usage.totalTokens > 0
            ? output.usage.totalTokens
            : undefined;
      if (resolvedContextTokens !== undefined) {
        output.usage.contextTokens = resolvedContextTokens;
      }

      if (result.stopReason === "cancelled" || options?.signal?.aborted) {
        if (ownsPool) {
          await pool.closeAll();
        }
        failOutput("aborted", "Antigravity ACP turn cancelled.");
        return;
      }
      if (result.stopReason === "refusal") {
        if (ownsPool) {
          await pool.closeAll();
        }
        failOutput("error", "Antigravity refused the request.");
        return;
      }

      const terminalReason: "stop" | "length" =
        result.stopReason === "max_tokens" || result.stopReason === "max_turn_requests"
          ? "length"
          : "stop";

      if (ownsPool) {
        await pool.closeAll();
      }
      closeText();
      closeThinking();
      output.stopReason = terminalReason;
      stream.push({ type: "done", reason: terminalReason, message: output });
    } finally {
      if (ownsPool) {
        await pool.closeAll();
      }
    }
  })().catch((err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    const errorStatus = extractAcpErrorStatus(err);
    const isCancelRpc = err instanceof AgyAcpRpcError && err.code === -32800;
    const reason: "aborted" | "error" =
      options?.signal?.aborted || isAbortError(err) || isCancelRpc ? "aborted" : "error";
    failOutput(reason, message, errorStatus);
  });

  return stream;
}

// Minimal structural typing for OMP's runtime ExtensionAPI so this file requires zero external packages.
interface OmpTypeboxBuilder {
  Object: (props: Record<string, unknown>, opts?: Record<string, unknown>) => unknown;
  String: (opts?: Record<string, unknown>) => unknown;
  Number: (opts?: Record<string, unknown>) => unknown;
  Boolean: (opts?: Record<string, unknown>) => unknown;
  Array: (item: unknown, opts?: Record<string, unknown>) => unknown;
  Optional: (schema: unknown) => unknown;
  Union: (variants: unknown[], opts?: Record<string, unknown>) => unknown;
  Literal: (value: string) => unknown;
}

interface OmpTypeboxModule {
  Type: OmpTypeboxBuilder;
}

export interface OmpExtensionContext {
  readonly cwd?: string;
  readonly hasUI?: boolean;
  readonly ui?: OmpExtensionUIContext;
}

export interface OmpExtensionApi {
  typebox: OmpTypeboxModule;
  on: (
    event: string,
    handler: (event?: unknown, ctx?: OmpExtensionContext) => unknown
  ) => void;
  registerTool: (definition: Record<string, unknown>) => void;
  registerCommand: (name: string, definition: Record<string, unknown>) => void;
  registerProvider?: (name: string, config: Record<string, unknown>) => void;
  logger?: { readonly warn?: (message: string, meta?: Record<string, unknown>) => void };
  unregisterProvider?: (name: string) => void;
  sendMessage?: (
    message: Record<string, unknown>,
    options?: Record<string, unknown>
  ) => void;
}

export default async function antigravitySubagentExtension(pi: OmpExtensionApi): Promise<void> {
  const T = pi.typebox.Type;
  let lastSlashConversationId: string | undefined;

  // Instance-scoped UI & ACP pool state (isolated across independent ExtensionRunners).
  let activeUi: OmpExtensionUIContext | undefined;
  let activeHasUi = false;
  const uiPromptQueue = createAbortableSerialQueue();
  const acpPool = new AgyAcpPool();

  const syncUiContext = (_event?: unknown, ctx?: OmpExtensionContext) => {
    if (!ctx) {
      return;
    }
    activeHasUi = ctx.hasUI === true;
    activeUi = ctx.ui;
  };

  // Ask the signed-in `agy` which models it offers (cached, bounded); on any failure keep the
  // static roster. Skipped entirely, keeping registration synchronous, when disabled.
  let models: readonly AntigravityProviderModelConfig[] = ANTIGRAVITY_MODELS;
  if (isModelDiscoveryEnabled()) {
    try {
      models = await discoverAntigravityModels();
    } catch (err) {
      pi.logger?.warn?.("antigravity: agy model discovery failed; using the static model list", {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  // Register compliant `antigravity` provider wrapping unmodified `agy` (`agy acp --stdio`
  // default, `OMP_AGY_TRANSPORT=print` rollback) as a third-party UI: native ~/.gemini auth,
  // native tools/loop, zero OAuth in OMP.
  pi.registerProvider?.(ANTIGRAVITY_PROVIDER_ID, {
    api: ANTIGRAVITY_PROVIDER_API,
    baseUrl: "local://antigravity-cli",
    apiKey: "native-agy-auth",
    compat: { officialEndpoint: true },
    models,
    streamSimple: (
      model: StreamProviderModel,
      context: StreamProviderContext,
      options?: StreamProviderOptions
    ) =>
      streamAntigravityProvider(model, context, {
        ...options,
        acpPool: options?.acpPool ?? acpPool,
        uiContext: options?.uiContext ?? {
          hasUI: activeHasUi,
          ui: activeUi,
          promptQueue: uiPromptQueue,
        },
      }),
  });

  // Disable OMP's built-in `antigravity-cli` raw-model-proxy provider and bind live UI state.
  // OMP invokes lifecycle handlers as `(event, ctx)` — tolerate zero-arg calls in unit tests.
  pi.on("session_start", (_event, ctx) => {
    syncUiContext(_event, ctx);
    try {
      pi.unregisterProvider?.("antigravity-cli");
    } catch {
      // Ignore if already unregistered or running on a mirror registry.
    }
  });

  pi.on("session_switch", (_event, ctx) => {
    syncUiContext(_event, ctx);
  });

  pi.on("before_agent_start", (_event, ctx) => {
    syncUiContext(_event, ctx);
  });

  // Ensure detached `agy` child processes (both ACP daemons and print subagents) do not
  // outlive an OMP session shutdown.
  pi.on("session_shutdown", async (_event, _ctx) => {
    activeUi = undefined;
    activeHasUi = false;
    await acpPool.closeAll();
    terminateAllActiveAgyChildren();
  });

  const parameters = T.Object({
    prompt: T.String({
      description:
        "Self-contained task or question for the Antigravity subagent. Antigravity runs with its own native tools, rules, skills, and MCP servers, so reference files by path rather than pasting large documents.",
    }),
    cwd: T.Optional(
      T.String({
        description:
          "Working directory for Antigravity (defaults to current session cwd).",
      })
    ),
    model: T.Optional(
      T.String({
        description:
          "Optional Antigravity model ID offered by the signed-in agy account (e.g. gemini-4-neon, gemini-4-carbon, gemini-4-hydrogen, gemini-pro-orchestrator; `omp models antigravity` lists them). Pair with `effort` for reasoning level; defaults to user's Antigravity settings.",
      })
    ),
    effort: T.Optional(
      T.Union(
        [
          T.Literal("low"),
          T.Literal("medium"),
          T.Literal("high"),
          T.Literal("xhigh"),
          T.Literal("max"),
        ],
        { description: "Optional reasoning effort override." }
      )
    ),
    mode: T.Optional(
      T.Union(
        [
          T.Literal("auto"),
          T.Literal("accept-edits"),
          T.Literal("plan"),
        ],
        {
          description:
            "Antigravity execution mode: auto, accept-edits, or plan (read-only planning).",
        }
      )
    ),
    conversation_id: T.Optional(
      T.String({
        description:
          "Optional Antigravity conversation UUID returned by a previous call to continue that conversation with cached context.",
      })
    ),
    agent: T.Optional(
      T.String({
        description:
          "Optional native Antigravity custom agent name (never `bridge`).",
      })
    ),
    add_dirs: T.Optional(
      T.Array(T.String(), {
        description: "Optional additional workspace directories (--add-dir).",
      })
    ),
    sandbox: T.Optional(
      T.Boolean({
        description: "Run Antigravity with terminal sandbox restrictions (--sandbox).",
      })
    ),
    disable_slash_commands: T.Optional(
      T.Boolean({
        description:
          "Disable slash-command/skill expansion on the prompt (default true).",
      })
    ),
    timeout_seconds: T.Optional(
      T.Number({
        description: `Optional timeout in seconds (0 = unlimited, waits until turn and background tasks complete; default ${DEFAULT_TIMEOUT_SECONDS}, max ${MAX_TIMEOUT_SECONDS}).`,
      })
    ),
  });

  pi.registerTool({
    name: "antigravity",
    label: "Antigravity Subagent",
    description:
      "Delegate a task to the unmodified Google Antigravity CLI (`agy`) running inside its own runtime, native ~/.gemini authentication, built-in tools, rules, skills, and MCP servers. Antigravity runs its full agent loop to completion and returns the finished result plus a `conversation_id` you can pass on follow-up calls.",
    parameters,
    async execute(
      _toolCallId: string,
      rawParams: Record<string, unknown>,
      signal: AbortSignal | undefined,
      onUpdate:
        | ((partial: {
            content: Array<{ type: "text"; text: string }>;
            details?: Record<string, unknown>;
          }) => void)
        | undefined,
      ctx: OmpExtensionContext | undefined
    ) {
      const baseCwd = ctx?.cwd ?? process.cwd();
      let validated: ValidatedAgyParams;
      try {
        validated = validateInvocationParams(rawParams ?? {}, baseCwd);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        return {
          content: [{ type: "text", text: `Invalid antigravity tool arguments: ${message}` }],
          isError: true,
        };
      }

      const summary = await runAgySubagent(validated, {
        signal,
        onProgress: (snapshot) => {
          onUpdate?.({
            content: [{ type: "text", text: formatProgressText(snapshot) }],
            details: {
              phase: snapshot.phase,
              conversationId: snapshot.conversationId,
              model: snapshot.model,
              activeTool: snapshot.activeTool,
              toolsUsed: snapshot.toolsUsed,
              elapsedSeconds: snapshot.elapsedSeconds,
            },
          });
        },
      });

      return {
        content: [{ type: "text", text: formatToolResult(summary) }],
        details: {
          ok: summary.ok,
          binary: summary.binary,
          conversationId: summary.conversationId,
          model: summary.model,
          cwd: summary.cwd,
          exitCode: summary.exitCode,
          timedOut: summary.timedOut,
          aborted: summary.aborted,
          durationSeconds: summary.durationSeconds,
          numTurns: summary.numTurns,
          toolsUsed: summary.toolsUsed,
          usage: summary.usage,
        },
        ...(summary.ok ? {} : { isError: true }),
      };
    },
  });

  pi.registerCommand("agy", {
    description:
      "Delegate a task directly to the unmodified Antigravity CLI (`agy -p --output-format stream-json`). Usage: /agy [--model <m>] [--effort <e>] [--mode <auto|accept-edits|plan>] [--continue | --conversation <id>] <prompt>",
    async handler(rawArgs: string, ctx: OmpExtensionContext) {
      const baseCwd = ctx?.cwd ?? process.cwd();
      let validated: ValidatedAgyParams;
      try {
        const parsed = parseSlashCommandArgs(rawArgs ?? "", lastSlashConversationId);
        validated = validateInvocationParams(parsed, baseCwd);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        ctx?.ui?.notify?.(
          `Usage: /agy [--model <m>] [--effort <e>] [--mode <m>] [--continue | --conversation <id>] <prompt> (${message})`,
          "error"
        );
        return;
      }

      ctx?.ui?.notify?.(
        `Running unmodified Antigravity CLI${validated.model ? ` (${validated.model})` : ""}...`,
        "info"
      );

      const summary = await runAgySubagent(validated);
      if (summary.conversationId) {
        lastSlashConversationId = summary.conversationId;
      }

      const formatted = formatToolResult(summary);
      if (pi.sendMessage) {
        pi.sendMessage(
          {
            customType: "antigravity-subagent",
            content: formatted,
            display: true,
          },
          { triggerTurn: false }
        );
      } else {
        ctx?.ui?.notify?.(formatted, summary.ok ? "info" : "error");
      }
    },
  });
}
