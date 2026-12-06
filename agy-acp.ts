/**
 * Standalone, zero-dependency ACP (Agent Client Protocol) JSON-RPC 2.0 stdio client
 * and connection pool for unmodified Google Antigravity CLI (`agy acp --stdio`).
 *
 * Strictly acyclic module boundary:
 *   - Must NEVER import from `./antigravity-subagent.ts` or OMP internals.
 *   - Receives already-resolved `binary` and cleaned `env` from its caller.
 *   - Enforces ToS-compliant CLI argv denylist (zero OAuth extraction, zero native
 *     tool replacement, zero `--agent=bridge`, zero `--ide-mcp-port`, zero prompt injection).
 */

import { spawn, type ChildProcessByStdio } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import type { Readable, Writable } from "node:stream";
import { StringDecoder } from "node:string_decoder";

export const DEFAULT_MAX_STDERR_CAPTURE_BYTES = 256 * 1024;
export const DEFAULT_MAX_STDOUT_LINE_BYTES = 32 * 1024 * 1024;
export const DEFAULT_INIT_TIMEOUT_MS = 30_000;
export const DEFAULT_CANCEL_GRACE_MS = 5_000;
export const DEFAULT_KILL_GRACE_MS = 3_000;
export const DEFAULT_SIDE_IDLE_TTL_MS = 60_000;
export const DEFAULT_CLOSE_TIMEOUT_MS = 3_000;
export const DEFAULT_MODEL_DISCOVERY_TIMEOUT_MS = 5_000;
const MODEL_DISCOVERY_KILL_GRACE_MS = 1_000;

const MAX_NON_JSON_TAIL_BYTES = 8 * 1024;

export const FORBIDDEN_ACP_FLAGS: readonly string[] = [
  "--agent",
  "--gemini-dir",
  "--gemini_dir",
  "--app-data-dir",
  "--app_data_dir",
  "--cli_dir_name",
  "--cloud_code_endpoint",
  "--ide-mcp-port",
  "--ide_mcp_port",
  "--include-default-customizations",
  "--login",
  "--override_user_agent_name",
  "--use_stubby_auth",
];

export interface AgyAcpPoolOptions {
  readonly initTimeoutMs?: number;
  readonly cancelGraceMs?: number;
  readonly killGraceMs?: number;
  readonly sideIdleTtlMs?: number;
  readonly maxStdoutLineBytes?: number;
  readonly maxStderrCaptureBytes?: number;
  readonly closeTimeoutMs?: number;
  readonly spawnCwd?: string;
}

interface ResolvedPoolOptions {
  readonly initTimeoutMs: number;
  readonly cancelGraceMs: number;
  readonly killGraceMs: number;
  readonly sideIdleTtlMs: number;
  readonly maxStdoutLineBytes: number;
  readonly maxStderrCaptureBytes: number;
  readonly closeTimeoutMs: number;
  readonly spawnCwd?: string;
}

export interface AgyAcpEnvEntry {
  readonly name: string;
  readonly value: string;
}

export interface AgyAcpStdioMcpServer {
  readonly name: string;
  readonly command: string;
  readonly args: readonly string[];
  readonly env: readonly AgyAcpEnvEntry[];
}

export interface AgyAcpRemoteMcpServer {
  readonly type: "http" | "sse";
  readonly name: string;
  readonly url: string;
  readonly headers: readonly AgyAcpEnvEntry[];
}

export type AgyAcpMcpServerConfig = AgyAcpStdioMcpServer | AgyAcpRemoteMcpServer;

export interface AgyAcpAgentInfo {
  readonly name?: string;
  readonly version?: string;
}

export interface AgyAcpAgentCapabilities {
  readonly loadSession?: boolean;
  readonly promptCapabilities?: Readonly<Record<string, unknown>>;
  readonly sessionCapabilities?: Readonly<Record<string, unknown>>;
  readonly mcpCapabilities?: Readonly<{
    readonly http?: boolean;
    readonly sse?: boolean;
    readonly [key: string]: unknown;
  }>;
  readonly [key: string]: unknown;
}

export interface AgyAcpConfigOption {
  readonly id: string;
  readonly name?: string;
  readonly category?: string;
  readonly currentValue?: string;
  readonly options?: readonly Readonly<{ value?: string; name?: string }>[];
}

export interface AgyAcpAvailableModel {
  readonly modelId: string;
  readonly name?: string;
}

/**
 * Model catalog the signed-in `agy` account reports in its ACP `session/new` result.
 */
export interface AgyAcpSessionCatalog {
  readonly configOptions: readonly AgyAcpConfigOption[];
  readonly availableModels: readonly AgyAcpAvailableModel[];
  readonly currentModelId?: string;
}

export interface AgyAcpPermissionOption {
  readonly optionId: string;
  readonly name: string;
  readonly kind?: string;
}

export interface AgyAcpPermissionRequest {
  readonly sessionId: string;
  readonly toolCall?: Readonly<{
    readonly toolCallId?: string;
    readonly title?: string;
    readonly name?: string;
    readonly kind?: string;
    readonly rawInput?: unknown;
    readonly args?: unknown;
  }>;
  readonly options: readonly AgyAcpPermissionOption[];
}

export type AgyAcpPermissionDecision =
  | { readonly outcome: { readonly outcome: "selected"; readonly optionId: string } }
  | { readonly outcome: { readonly outcome: "cancelled" } };

export type AgyAcpPermissionHandler = (
  req: AgyAcpPermissionRequest
) => Promise<AgyAcpPermissionDecision> | AgyAcpPermissionDecision;

export type AgyAcpPromptUpdate =
  | { readonly kind: "thought"; readonly text: string }
  | { readonly kind: "text"; readonly text: string }
  | {
      readonly kind: "tool";
      readonly toolCallId: string;
      readonly name?: string;
      readonly title?: string;
      readonly status?: string;
      readonly rawInput?: unknown;
    }
  | { readonly kind: "usage"; readonly used: number; readonly size?: number };

export interface AgyAcpUsage {
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly cachedReadTokens: number;
  readonly cachedWriteTokens: number;
  readonly thoughtTokens: number;
  readonly totalTokens: number;
}

export interface AgyAcpPromptResult {
  readonly sessionId: string;
  readonly stopReason: string;
  readonly usage?: AgyAcpUsage;
  readonly lastUsedContextTokens: number;
  readonly turnStderrDelta: string;
}

export type AgyAcpPoolRole = "main" | "side";

export interface AgyAcpRunPromptParams {
  readonly binary: string;
  readonly env: Readonly<Record<string, string>>;
  readonly role: AgyAcpPoolRole;
  readonly autoApprove: boolean;
  readonly cwd: string;
  readonly prompt: string;
  readonly model?: string;
  readonly effort?: string;
  readonly mode?: string;
  readonly conversationId?: string;
  readonly isolateConversation?: boolean;
  readonly mcpServers?: readonly AgyAcpMcpServerConfig[];
  readonly signal?: AbortSignal;
  readonly onSessionReady?: (sessionId: string) => void;
  readonly onUpdate?: (update: AgyAcpPromptUpdate) => void;
  readonly onPermissionRequest?: AgyAcpPermissionHandler;
}

export class AgyAcpRpcError extends Error {
  readonly code: number;
  readonly data?: unknown;
  turnStderrDelta: string;

  constructor(code: number, message: string, data?: unknown, turnStderrDelta = "") {
    super(message);
    this.name = "AgyAcpRpcError";
    this.code = code;
    this.data = data;
    this.turnStderrDelta = turnStderrDelta;
  }
}

export class AgyAcpSessionNotFoundError extends AgyAcpRpcError {
  readonly sessionId: string;

  constructor(
    sessionId: string,
    code: number,
    message: string,
    data?: unknown,
    turnStderrDelta = ""
  ) {
    super(code, message, data, turnStderrDelta);
    this.name = "AgyAcpSessionNotFoundError";
    this.sessionId = sessionId;
  }
}

export class AgyAcpConnectionError extends Error {
  turnStderrDelta: string;
  readonly exitCode?: number | null;
  readonly signal?: NodeJS.Signals | null;
  override readonly cause?: unknown;

  constructor(
    message: string,
    options?: {
      readonly turnStderrDelta?: string;
      readonly exitCode?: number | null;
      readonly signal?: NodeJS.Signals | null;
      readonly cause?: unknown;
    }
  ) {
    super(message);
    this.name = "AgyAcpConnectionError";
    this.turnStderrDelta = options?.turnStderrDelta ?? "";
    this.exitCode = options?.exitCode;
    this.signal = options?.signal;
    this.cause = options?.cause;
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

function createAbortError(message = "Aborted"): Error {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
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

function resolvePoolOptions(options?: AgyAcpPoolOptions): ResolvedPoolOptions {
  return {
    initTimeoutMs: options?.initTimeoutMs ?? DEFAULT_INIT_TIMEOUT_MS,
    cancelGraceMs: options?.cancelGraceMs ?? DEFAULT_CANCEL_GRACE_MS,
    killGraceMs: options?.killGraceMs ?? DEFAULT_KILL_GRACE_MS,
    sideIdleTtlMs: options?.sideIdleTtlMs ?? DEFAULT_SIDE_IDLE_TTL_MS,
    maxStdoutLineBytes: options?.maxStdoutLineBytes ?? DEFAULT_MAX_STDOUT_LINE_BYTES,
    maxStderrCaptureBytes: options?.maxStderrCaptureBytes ?? DEFAULT_MAX_STDERR_CAPTURE_BYTES,
    closeTimeoutMs: options?.closeTimeoutMs ?? DEFAULT_CLOSE_TIMEOUT_MS,
    spawnCwd: options?.spawnCwd,
  };
}

function resolveStableSpawnCwd(explicit?: string): string {
  if (explicit) {
    return explicit;
  }
  const home = os.homedir();
  try {
    if (home && fs.statSync(home).isDirectory()) {
      return home;
    }
  } catch {
    // Fall back to OS tmpdir if home directory is unavailable.
  }
  return os.tmpdir();
}

/**
 * Verifies an ACP argv array contains zero ToS-forbidden flags (hyphenated or underscored).
 */
export function assertCompliantAcpArgs(args: readonly string[]): void {
  for (const arg of args) {
    const lower = arg.toLowerCase();
    for (const forbidden of FORBIDDEN_ACP_FLAGS) {
      if (lower === forbidden || lower.startsWith(`${forbidden}=`)) {
        throw new Error(
          `Forbidden Antigravity ACP flag "${arg}" is disallowed by ToS compliance policy.`
        );
      }
    }
  }
}

/**
 * Builds the exact compliant CLI argv for unmodified `agy acp --stdio`.
 */
export function buildAgyAcpArgs(options?: { readonly autoApprove?: boolean }): string[] {
  const args = ["acp", "--stdio"];
  if (options?.autoApprove === true) {
    args.push("--dangerously-skip-permissions");
  }
  assertCompliantAcpArgs(args);
  return args;
}

const BRIDGE_SPOOF_PATTERNS: readonly RegExp[] = [
  /bridge\.md/i,
  /--ide-mcp-port/i,
  /--ide_mcp_port/i,
  /--agent(?:=|\s+)bridge\b/i,
  /antigravity-cli-bridge/i,
];

function assertNoBridgeSpoof(text: string, fieldDesc: string): void {
  for (const pattern of BRIDGE_SPOOF_PATTERNS) {
    if (pattern.test(text)) {
      throw new Error(
        `Disallowed bridge-spoofing token in OMP_AGY_MCP_SERVERS_JSON (${fieldDesc}).`
      );
    }
  }
}

function parseNameValueList(raw: unknown, fieldDesc: string): AgyAcpEnvEntry[] {
  if (raw === undefined) {
    return [];
  }
  if (!Array.isArray(raw)) {
    throw new Error(`${fieldDesc} must be an array of { name, value } entries.`);
  }
  const out: AgyAcpEnvEntry[] = [];
  for (let i = 0; i < raw.length; i += 1) {
    const item = raw[i];
    if (!isRecord(item)) {
      throw new Error(`${fieldDesc}[${i}] must be an object with string "name" and "value".`);
    }
    const name = asNonEmptyString(item.name);
    if (!name || typeof item.value !== "string") {
      throw new Error(
        `${fieldDesc}[${i}] must have a non-empty string "name" and string "value".`
      );
    }
    out.push({ name, value: item.value });
  }
  return out;
}

/**
 * Parses and strictly validates additive `OMP_AGY_MCP_SERVERS_JSON` against the ACP
 * `mcpServers` schema while rejecting malformed configs and bridge-spoofing entries.
 */
export function parseExtraMcpServersEnv(
  env: Readonly<Record<string, string | undefined>> = process.env
): AgyAcpMcpServerConfig[] {
  const rawJson = env.OMP_AGY_MCP_SERVERS_JSON;
  if (rawJson === undefined || rawJson.trim().length === 0) {
    return [];
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Invalid OMP_AGY_MCP_SERVERS_JSON: failed to parse JSON (${msg}).`);
  }

  if (!Array.isArray(parsed)) {
    throw new Error("Invalid OMP_AGY_MCP_SERVERS_JSON: expected a JSON array of MCP servers.");
  }

  const servers: AgyAcpMcpServerConfig[] = [];
  const seenNames = new Set<string>();

  for (let i = 0; i < parsed.length; i += 1) {
    const entry = parsed[i];
    const prefix = `OMP_AGY_MCP_SERVERS_JSON[${i}]`;
    if (!isRecord(entry)) {
      throw new Error(`${prefix} must be an object.`);
    }

    const name = asNonEmptyString(entry.name);
    if (!name) {
      throw new Error(`${prefix}.name must be a non-empty string.`);
    }
    assertNoBridgeSpoof(name, `${prefix}.name`);
    if (seenNames.has(name)) {
      throw new Error(`${prefix}.name duplicates MCP server "${name}".`);
    }
    seenNames.add(name);

    const type = entry.type;
    if (type === "http" || type === "sse") {
      const urlStr = asNonEmptyString(entry.url);
      if (!urlStr) {
        throw new Error(`${prefix}.url must be a non-empty http/https URL.`);
      }
      assertNoBridgeSpoof(urlStr, `${prefix}.url`);
      let parsedUrl: URL;
      try {
        parsedUrl = new URL(urlStr);
      } catch {
        throw new Error(`${prefix}.url is not a valid URL: "${urlStr}".`);
      }
      if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
        throw new Error(`${prefix}.url must use http: or https: protocol.`);
      }
      const headers = parseNameValueList(entry.headers, `${prefix}.headers`);
      servers.push({ type, name, url: urlStr, headers });
      continue;
    }

    if (type !== undefined && type !== "stdio") {
      throw new Error(
        `${prefix}.type "${String(type)}" is unsupported (expected stdio, http, or sse).`
      );
    }

    const command = asNonEmptyString(entry.command);
    if (!command) {
      throw new Error(`${prefix}.command must be a non-empty string.`);
    }
    assertNoBridgeSpoof(command, `${prefix}.command`);

    let args: string[] = [];
    if (entry.args !== undefined) {
      if (!Array.isArray(entry.args) || !entry.args.every((a) => typeof a === "string")) {
        throw new Error(`${prefix}.args must be an array of strings.`);
      }
      args = [...entry.args];
    }
    for (let j = 0; j < args.length; j += 1) {
      assertNoBridgeSpoof(args[j]!, `${prefix}.args[${j}]`);
      if (args[j]!.toLowerCase() === "--agent" && args[j + 1]?.toLowerCase() === "bridge") {
        throw new Error(`Disallowed --agent bridge argument in ${prefix}.args.`);
      }
    }

    const envEntries = parseNameValueList(entry.env, `${prefix}.env`);
    servers.push({ name, command, args, env: envEntries });
  }

  return servers;
}

/**
 * Capability gate for remote MCP servers.
 * Narrowed explicitly to tagged remote entries (`http` / `sse`); fails closed ONLY
 * when `agentCapabilities.mcpCapabilities[type] === false` (omitted `mcpCapabilities`
 * is allowed because verified `agy 1.5.18`/`1.5.22` omit the field while supporting http).
 */
export function assertMcpServersSupported(
  servers: readonly AgyAcpMcpServerConfig[],
  agentCapabilities?: AgyAcpAgentCapabilities
): void {
  const mcpCaps = agentCapabilities?.mcpCapabilities;
  if (!mcpCaps) {
    return;
  }
  for (const server of servers) {
    if ("type" in server && (server.type === "http" || server.type === "sse")) {
      if (mcpCaps[server.type] === false) {
        throw new Error(
          `ACP server advertised mcpCapabilities.${server.type}=false; cannot attach MCP server "${server.name}".`
        );
      }
    }
  }
}

export function isSessionNotFoundRpcError(code: number, message: string): boolean {
  if (code === -32002) {
    return true;
  }
  return code === -32603 && /failed to read session|session not found|does not exist/i.test(message);
}

interface AttachedSessionState {
  cwd: string;
  mcpServersKey: string;
  model?: string;
  effort?: string;
  mode?: string;
  configOptions?: AgyAcpConfigOption[];
  hasModelOption: boolean;
  hasThoughtLevel: boolean;
  hasModeOption: boolean;
}

interface PendingRpc {
  readonly method: string;
  readonly resolve: (result: unknown) => void;
  readonly reject: (err: Error) => void;
  readonly timer?: ReturnType<typeof setTimeout>;
  readonly cleanupAbort?: () => void;
}

interface StderrChunk {
  readonly startOffset: number;
  readonly endOffset: number;
  readonly text: string;
}

function parseConfigOptions(raw: unknown): AgyAcpConfigOption[] | undefined {
  if (!Array.isArray(raw)) {
    return undefined;
  }
  const out: AgyAcpConfigOption[] = [];
  for (const item of raw) {
    if (!isRecord(item) || typeof item.id !== "string") {
      continue;
    }
    out.push({
      id: item.id,
      name: typeof item.name === "string" ? item.name : undefined,
      category: typeof item.category === "string" ? item.category : undefined,
      currentValue: typeof item.currentValue === "string" ? item.currentValue : undefined,
      options: Array.isArray(item.options) ? (item.options as AgyAcpConfigOption["options"]) : undefined,
    });
  }
  return out;
}

function parseSessionCatalog(result: unknown): AgyAcpSessionCatalog {
  if (!isRecord(result)) {
    return { configOptions: [], availableModels: [] };
  }
  const models = isRecord(result.models) ? result.models : undefined;
  const availableModels: AgyAcpAvailableModel[] = [];
  if (models && Array.isArray(models.availableModels)) {
    for (const item of models.availableModels) {
      if (!isRecord(item)) {
        continue;
      }
      const modelId = asNonEmptyString(item.modelId);
      if (modelId) {
        availableModels.push({ modelId, name: asNonEmptyString(item.name) });
      }
    }
  }
  return {
    configOptions: parseConfigOptions(result.configOptions) ?? [],
    availableModels,
    currentModelId: models ? asNonEmptyString(models.currentModelId) : undefined,
  };
}

function updateSessionStateFromConfigOptions(
  state: AttachedSessionState,
  configOptions: AgyAcpConfigOption[] | undefined
): void {
  if (!configOptions) {
    return;
  }
  state.configOptions = configOptions;
  const modelOpt = configOptions.find((c) => c.id === "model");
  const thoughtOpt = configOptions.find((c) => c.id === "thought_level");
  const modeOpt = configOptions.find((c) => c.id === "mode");

  state.hasModelOption = modelOpt !== undefined;
  state.hasThoughtLevel = thoughtOpt !== undefined;
  state.hasModeOption = modeOpt !== undefined;

  if (modelOpt?.currentValue) {
    state.model = modelOpt.currentValue;
  }
  if (thoughtOpt?.currentValue) {
    state.effort = thoughtOpt.currentValue;
  } else if (!thoughtOpt) {
    state.effort = undefined;
  }
  if (modeOpt?.currentValue) {
    state.mode = modeOpt.currentValue;
  }
}

function seedAttachedSessionState(
  cwd: string,
  mcpServersKey: string,
  result: unknown
): AttachedSessionState {
  const state: AttachedSessionState = {
    cwd,
    mcpServersKey,
    hasModelOption: false,
    hasThoughtLevel: false,
    hasModeOption: false,
  };
  if (!isRecord(result)) {
    return state;
  }
  const modes = isRecord(result.modes) ? result.modes : undefined;
  if (modes && typeof modes.currentModeId === "string") {
    state.mode = modes.currentModeId;
  }
  const models = isRecord(result.models) ? result.models : undefined;
  if (models && typeof models.currentModelId === "string") {
    state.model = models.currentModelId;
  }
  const configOptions = parseConfigOptions(result.configOptions);
  if (configOptions && configOptions.length > 0) {
    updateSessionStateFromConfigOptions(state, configOptions);
  }
  return state;
}

function parseAcpUsage(raw: unknown): AgyAcpUsage | undefined {
  if (!isRecord(raw)) {
    return undefined;
  }
  const inputTokens = asFiniteNumber(raw.inputTokens) ?? 0;
  const outputTokens = asFiniteNumber(raw.outputTokens) ?? 0;
  const cachedReadTokens = asFiniteNumber(raw.cachedReadTokens) ?? 0;
  const cachedWriteTokens = asFiniteNumber(raw.cachedWriteTokens) ?? 0;
  const thoughtTokens = asFiniteNumber(raw.thoughtTokens) ?? 0;
  const totalTokens =
    asFiniteNumber(raw.totalTokens) ??
    inputTokens + outputTokens + cachedReadTokens + cachedWriteTokens;
  return {
    inputTokens,
    outputTokens,
    cachedReadTokens,
    cachedWriteTokens,
    thoughtTokens,
    totalTokens,
  };
}

function hasNonEmptyInput(value: unknown): boolean {
  if (value === undefined || value === null) {
    return false;
  }
  if (typeof value === "string") {
    return value.trim().length > 0;
  }
  if (Array.isArray(value)) {
    return value.length > 0;
  }
  if (isRecord(value)) {
    return Object.keys(value).length > 0;
  }
  return true;
}

function sendSignalToProcessGroup(
  child: ChildProcessByStdio<Writable, Readable, Readable>,
  sig: NodeJS.Signals
): void {
  const pid = child.pid;
  if (pid && pid > 0) {
    try {
      process.kill(-pid, sig);
      return;
    } catch {
      // Fall back to direct child signal if process group already exited or differs.
    }
  }
  try {
    child.kill(sig);
  } catch {
    // Ignore already-dead process.
  }
}

export class AgyAcpConnection {
  readonly #child: ChildProcessByStdio<Writable, Readable, Readable>;
  readonly #options: ResolvedPoolOptions;
  readonly #pending = new Map<number, PendingRpc>();
  readonly #sessionUpdateListeners = new Map<string, (update: Record<string, unknown>) => void>();
  readonly #permissionHandlers = new Map<string, AgyAcpPermissionHandler>();
  readonly #closeListeners = new Set<() => void>();
  readonly #stdoutDecoder = new StringDecoder("utf8");
  readonly #stderrChunks: StderrChunk[] = [];
  readonly #exitPromise: Promise<void>;

  readonly attachedSessions = new Map<string, AttachedSessionState>();

  #nextRequestId = 1;
  #stdoutBuffer = "";
  #stderrTotalLength = 0;
  #stderrBufferLength = 0;
  #nonJsonTail = "";
  #closed = false;
  #exited = false;
  #exitCode: number | null = null;
  #exitSignal: NodeJS.Signals | null = null;
  #closePromise?: Promise<void>;

  agentInfo?: AgyAcpAgentInfo;
  agentCapabilities?: AgyAcpAgentCapabilities;

  private constructor(
    child: ChildProcessByStdio<Writable, Readable, Readable>,
    options: ResolvedPoolOptions
  ) {
    this.#child = child;
    this.#options = options;

    let resolveExit!: () => void;
    this.#exitPromise = new Promise<void>((resolve) => {
      resolveExit = resolve;
    });

    // Attach permanent error listeners immediately at spawn time to prevent unhandled crashes.
    this.#child.stdin.on("error", (err: NodeJS.ErrnoException) => {
      if (this.#closed) {
        return;
      }
      this.#handleFatalDisconnect(`ACP stdin error: ${err.message}`, err);
    });

    this.#child.on("error", (err: Error) => {
      this.#exited = true;
      resolveExit();
      this.#handleFatalDisconnect(`Failed to spawn or communicate with agy acp: ${err.message}`, err);
    });

    this.#child.stdout.on("data", (chunk: Buffer) => {
      this.#onStdoutData(chunk);
    });

    this.#child.stderr.on("data", (chunk: Buffer) => {
      this.#appendStderr(chunk.toString("utf8"));
    });

    this.#child.on("close", (code, sig) => {
      this.#exited = true;
      this.#exitCode = code;
      this.#exitSignal = sig;
      resolveExit();
      const tail = this.#stdoutDecoder.end();
      if (tail.length > 0 && !this.#closed) {
        this.#processStdoutText(tail);
      }
      if (this.#stdoutBuffer.trim().length > 0 && !this.#closed) {
        const line = this.#stdoutBuffer;
        this.#stdoutBuffer = "";
        this.#handleStdoutLine(line);
      }
      if (!this.#closed) {
        this.#handleFatalDisconnect(
          `agy acp process exited unexpectedly (code=${String(code)}, signal=${String(sig)})`,
          undefined,
          code,
          sig
        );
      } else {
        this.#notifyCloseListeners();
      }
    });
  }

  static async spawnAndInitialize(
    binary: string,
    args: readonly string[],
    env: Readonly<Record<string, string>>,
    options: ResolvedPoolOptions,
    onSpawned?: (conn: AgyAcpConnection) => void
  ): Promise<AgyAcpConnection> {
    assertCompliantAcpArgs(args);
    const spawnCwd = resolveStableSpawnCwd(options.spawnCwd);
    const child = spawn(binary, [...args], {
      cwd: spawnCwd,
      env: { ...env },
      detached: true,
      stdio: ["pipe", "pipe", "pipe"],
    });
    const conn = new AgyAcpConnection(child, options);
    onSpawned?.(conn);

    try {
      const initRes = await conn.request(
        "initialize",
        {
          protocolVersion: 1,
          clientCapabilities: {},
          clientInfo: { name: "omp-antigravity", version: "0.2.0" },
        },
        { timeoutMs: options.initTimeoutMs }
      );
      if (isRecord(initRes)) {
        if (isRecord(initRes.agentInfo)) {
          conn.agentInfo = {
            name: asNonEmptyString(initRes.agentInfo.name),
            version: asNonEmptyString(initRes.agentInfo.version),
          };
        }
        if (isRecord(initRes.agentCapabilities)) {
          conn.agentCapabilities = initRes.agentCapabilities as AgyAcpAgentCapabilities;
        }
      }
      return conn;
    } catch (err) {
      const stderrDelta = conn.readStderrSince(0);
      await conn.close();
      if (err instanceof AgyAcpRpcError || err instanceof AgyAcpConnectionError) {
        if (!err.turnStderrDelta) {
          err.turnStderrDelta = stderrDelta;
        }
        throw err;
      }
      throw new AgyAcpConnectionError(
        `ACP initialize failed: ${err instanceof Error ? err.message : String(err)}`,
        { turnStderrDelta: stderrDelta, cause: err }
      );
    }
  }

  get pid(): number | undefined {
    return this.#child.pid;
  }

  get nonJsonDiagnosticTail(): string {
    return this.#nonJsonTail;
  }

  isAlive(): boolean {
    return !this.#closed && !this.#exited;
  }

  onClose(listener: () => void): () => void {
    if (this.#closed) {
      listener();
      return () => {};
    }
    this.#closeListeners.add(listener);
    return () => {
      this.#closeListeners.delete(listener);
    };
  }

  getStderrWatermark(): number {
    return this.#stderrTotalLength;
  }

  readStderrSince(mark: number): string {
    const target = Math.max(0, mark);
    if (target >= this.#stderrTotalLength || this.#stderrChunks.length === 0) {
      return "";
    }
    const parts: string[] = [];
    for (const chunk of this.#stderrChunks) {
      if (chunk.endOffset <= target) {
        continue;
      }
      const sliceStart = Math.max(0, target - chunk.startOffset);
      parts.push(sliceStart === 0 ? chunk.text : chunk.text.slice(sliceStart));
    }
    return parts.join("");
  }

  registerSessionUpdateListener(
    sessionId: string,
    listener: (update: Record<string, unknown>) => void
  ): () => void {
    this.#sessionUpdateListeners.set(sessionId, listener);
    return () => {
      if (this.#sessionUpdateListeners.get(sessionId) === listener) {
        this.#sessionUpdateListeners.delete(sessionId);
      }
    };
  }

  registerPermissionHandler(
    sessionId: string,
    handler: AgyAcpPermissionHandler
  ): () => void {
    this.#permissionHandlers.set(sessionId, handler);
    return () => {
      if (this.#permissionHandlers.get(sessionId) === handler) {
        this.#permissionHandlers.delete(sessionId);
      }
    };
  }

  request(
    method: string,
    params: unknown,
    opts?: { readonly timeoutMs?: number; readonly signal?: AbortSignal }
  ): Promise<unknown> {
    if (!this.isAlive()) {
      return Promise.reject(
        new AgyAcpConnectionError(`Cannot send "${method}": ACP connection is closed.`, {
          turnStderrDelta: this.readStderrSince(0),
          exitCode: this.#exitCode,
          signal: this.#exitSignal,
        })
      );
    }
    if (opts?.signal?.aborted) {
      return Promise.reject(createAbortError(`ACP request "${method}" aborted.`));
    }

    const id = this.#nextRequestId;
    this.#nextRequestId += 1;

    return new Promise<unknown>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      let cleanupAbort: (() => void) | undefined;

      const settle = (fn: () => void) => {
        if (!this.#pending.delete(id)) {
          return;
        }
        if (timer !== undefined) {
          clearTimeout(timer);
        }
        cleanupAbort?.();
        fn();
      };

      if (opts?.timeoutMs !== undefined && opts.timeoutMs > 0) {
        timer = setTimeout(() => {
          settle(() => {
            reject(
              new AgyAcpConnectionError(
                `ACP request "${method}" timed out after ${opts.timeoutMs}ms.`,
                { turnStderrDelta: this.readStderrSince(0) }
              )
            );
          });
        }, opts.timeoutMs);
        timer.unref?.();
      }

      if (opts?.signal) {
        const onAbort = () => {
          settle(() => {
            reject(createAbortError(`ACP request "${method}" aborted.`));
          });
        };
        opts.signal.addEventListener("abort", onAbort, { once: true });
        cleanupAbort = () => opts.signal?.removeEventListener("abort", onAbort);
      }

      this.#pending.set(id, {
        method,
        resolve: (res) => settle(() => resolve(res)),
        reject: (err) => settle(() => reject(err)),
        timer,
        cleanupAbort,
      });

      this.#writeJsonLine({ jsonrpc: "2.0", id, method, params });
    });
  }

  notify(method: string, params: unknown): void {
    if (!this.isAlive()) {
      return;
    }
    this.#writeJsonLine({ jsonrpc: "2.0", method, params });
  }

  /**
   * Synchronous teardown for `process.once("exit")` only.
   */
  closeSync(): void {
    if (this.#closed) {
      return;
    }
    this.#closed = true;
    this.attachedSessions.clear();
    this.#sessionUpdateListeners.clear();
    this.#permissionHandlers.clear();
    this.#rejectAllPending(
      new AgyAcpConnectionError("ACP connection closed synchronously on process exit.", {
        turnStderrDelta: this.readStderrSince(0),
      })
    );
    try {
      this.#child.stdin.end();
    } catch {
      // Ignore already-closed stdin.
    }
    if (!this.#exited) {
      sendSignalToProcessGroup(this.#child, "SIGTERM");
    }
    this.#notifyCloseListeners();
  }

  /**
   * Graceful async teardown that awaits child exit (escalating SIGTERM -> SIGKILL
   * after `killGraceMs`) so post-close PID liveness checks deterministically see ESRCH.
   */
  close(): Promise<void> {
    if (this.#closePromise) {
      return this.#closePromise;
    }
    this.#closed = true;
    this.attachedSessions.clear();
    this.#sessionUpdateListeners.clear();
    this.#permissionHandlers.clear();
    this.#rejectAllPending(
      new AgyAcpConnectionError("ACP connection closed.", {
        turnStderrDelta: this.readStderrSince(0),
        exitCode: this.#exitCode,
        signal: this.#exitSignal,
      })
    );
    this.#notifyCloseListeners();

    this.#closePromise = (async () => {
      try {
        this.#child.stdin.end();
      } catch {
        // Ignore already-closed stdin.
      }
      if (this.#exited) {
        return;
      }

      sendSignalToProcessGroup(this.#child, "SIGTERM");

      let killTimer: ReturnType<typeof setTimeout> | undefined;
      let hardTimeoutTimer: ReturnType<typeof setTimeout> | undefined;
      try {
        const hardTimeout = new Promise<void>((resolve) => {
          killTimer = setTimeout(() => {
            if (!this.#exited) {
              sendSignalToProcessGroup(this.#child, "SIGKILL");
            }
            hardTimeoutTimer = setTimeout(resolve, 2_000);
            hardTimeoutTimer.unref?.();
          }, this.#options.killGraceMs);
          killTimer.unref?.();
        });
        await Promise.race([this.#exitPromise, hardTimeout]);
      } finally {
        if (killTimer !== undefined) {
          clearTimeout(killTimer);
        }
        if (hardTimeoutTimer !== undefined) {
          clearTimeout(hardTimeoutTimer);
        }
      }
    })();

    return this.#closePromise;
  }

  #writeJsonLine(payload: Record<string, unknown>): void {
    try {
      this.#child.stdin.write(`${JSON.stringify(payload)}\n`);
    } catch (err) {
      if (!this.#closed) {
        this.#handleFatalDisconnect(
          `ACP stdin write failed: ${err instanceof Error ? err.message : String(err)}`,
          err
        );
      }
    }
  }

  #appendStderr(text: string): void {
    if (!text) {
      return;
    }
    const startOffset = this.#stderrTotalLength;
    const endOffset = startOffset + text.length;
    this.#stderrTotalLength = endOffset;
    this.#stderrChunks.push({ startOffset, endOffset, text });
    this.#stderrBufferLength += text.length;

    const maxBytes = this.#options.maxStderrCaptureBytes;
    while (this.#stderrBufferLength > maxBytes && this.#stderrChunks.length > 0) {
      const oldest = this.#stderrChunks[0]!;
      const excess = this.#stderrBufferLength - maxBytes;
      if (oldest.text.length <= excess) {
        this.#stderrChunks.shift();
        this.#stderrBufferLength -= oldest.text.length;
      } else {
        this.#stderrChunks[0] = {
          startOffset: oldest.startOffset + excess,
          endOffset: oldest.endOffset,
          text: oldest.text.slice(excess),
        };
        this.#stderrBufferLength -= excess;
      }
    }
  }

  #appendNonJsonTail(line: string): void {
    const next = this.#nonJsonTail.length > 0 ? `${this.#nonJsonTail}\n${line}` : line;
    this.#nonJsonTail =
      next.length > MAX_NON_JSON_TAIL_BYTES ? next.slice(-MAX_NON_JSON_TAIL_BYTES) : next;
  }

  #onStdoutData(chunk: Buffer): void {
    if (this.#closed) {
      return;
    }
    const text = this.#stdoutDecoder.write(chunk);
    if (text.length > 0) {
      this.#processStdoutText(text);
    }
  }

  #processStdoutText(text: string): void {
    let cursor = 0;
    while (cursor < text.length && !this.#closed) {
      const nlIndex = text.indexOf("\n", cursor);
      if (nlIndex === -1) {
        const piece = text.slice(cursor);
        if (this.#stdoutBuffer.length + piece.length > this.#options.maxStdoutLineBytes) {
          this.#stdoutBuffer = "";
          this.#handleFatalDisconnect(
            `ACP stdout line exceeded maxStdoutLineBytes (${this.#options.maxStdoutLineBytes}).`
          );
          return;
        }
        this.#stdoutBuffer += piece;
        return;
      }

      const piece = text.slice(cursor, nlIndex);
      if (this.#stdoutBuffer.length + piece.length > this.#options.maxStdoutLineBytes) {
        this.#stdoutBuffer = "";
        this.#handleFatalDisconnect(
          `ACP stdout line exceeded maxStdoutLineBytes (${this.#options.maxStdoutLineBytes}).`
        );
        return;
      }
      const line = this.#stdoutBuffer + piece;
      this.#stdoutBuffer = "";
      cursor = nlIndex + 1;
      this.#handleStdoutLine(line);
    }
  }

  #handleStdoutLine(rawLine: string): void {
    const trimmed = rawLine.trim();
    if (trimmed.length === 0) {
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      this.#appendNonJsonTail(trimmed);
      return;
    }

    if (!isRecord(parsed)) {
      this.#appendNonJsonTail(trimmed);
      return;
    }

    const hasMethod = typeof parsed.method === "string";
    const id = parsed.id;
    const hasId = typeof id === "number" || typeof id === "string";

    // Server-to-client request: both `id` (string | number) and `method` present.
    if (hasMethod && hasId) {
      void this.#handleServerRequest(id, parsed.method as string, parsed.params);
      return;
    }

    // Response to our client request.
    if (typeof id === "number" && !hasMethod) {
      const pending = this.#pending.get(id);
      if (!pending) {
        return;
      }
      if (isRecord(parsed.error)) {
        const code = asFiniteNumber(parsed.error.code) ?? -32603;
        const message =
          asNonEmptyString(parsed.error.message) ?? `ACP RPC error ${code} for ${pending.method}`;
        pending.reject(new AgyAcpRpcError(code, message, parsed.error.data));
      } else {
        pending.resolve(parsed.result);
      }
      return;
    }

    // Server notification.
    if (hasMethod && !hasId) {
      this.#handleNotification(parsed.method as string, parsed.params);
    }
  }

  async #handleServerRequest(
    id: string | number,
    method: string,
    params: unknown
  ): Promise<void> {
    if (method === "session/request_permission") {
      let decision: AgyAcpPermissionDecision = { outcome: { outcome: "cancelled" } };
      try {
        const parsedReq = this.#parsePermissionRequest(params);
        if (parsedReq) {
          const handler = this.#permissionHandlers.get(parsedReq.sessionId);
          if (handler) {
            const result = await handler(parsedReq);
            if (result && isRecord(result.outcome)) {
              decision = result;
            }
          }
        }
      } catch {
        decision = { outcome: { outcome: "cancelled" } };
      }
      if (this.isAlive()) {
        this.#writeJsonLine({ jsonrpc: "2.0", id, result: decision });
      }
      return;
    }

    if (this.isAlive()) {
      this.#writeJsonLine({
        jsonrpc: "2.0",
        id,
        error: {
          code: -32601,
          message: `Method not found: ${method}`,
        },
      });
    }
  }

  #parsePermissionRequest(params: unknown): AgyAcpPermissionRequest | undefined {
    if (!isRecord(params)) {
      return undefined;
    }
    const sessionId = asNonEmptyString(params.sessionId);
    if (!sessionId) {
      return undefined;
    }
    const rawOptions = Array.isArray(params.options) ? params.options : [];
    const options: AgyAcpPermissionOption[] = [];
    for (const item of rawOptions) {
      if (!isRecord(item)) {
        continue;
      }
      const optionId = asNonEmptyString(item.optionId);
      const name = asNonEmptyString(item.name) ?? optionId;
      if (optionId && name) {
        options.push({
          optionId,
          name,
          kind: asNonEmptyString(item.kind),
        });
      }
    }
    const rawToolCall = isRecord(params.toolCall) ? params.toolCall : undefined;
    const toolCall = rawToolCall
      ? {
          toolCallId: asNonEmptyString(rawToolCall.toolCallId),
          title: asNonEmptyString(rawToolCall.title),
          name: asNonEmptyString(rawToolCall.name),
          kind: asNonEmptyString(rawToolCall.kind),
          rawInput: rawToolCall.rawInput,
          args: rawToolCall.args,
        }
      : undefined;
    return { sessionId, toolCall, options };
  }

  #handleNotification(method: string, params: unknown): void {
    if (method !== "session/update" || !isRecord(params)) {
      return;
    }
    const sessionId = asNonEmptyString(params.sessionId);
    const update = isRecord(params.update) ? params.update : undefined;
    if (!sessionId || !update) {
      return;
    }

    if (update.sessionUpdate === "config_option_update") {
      const state = this.attachedSessions.get(sessionId);
      const nextConfig = parseConfigOptions(update.configOptions);
      if (state && nextConfig) {
        updateSessionStateFromConfigOptions(state, nextConfig);
      }
    }

    const listener = this.#sessionUpdateListeners.get(sessionId);
    if (listener) {
      try {
        listener(update);
      } catch {
        // Isolate listener failures from JSON-RPC reader loop.
      }
    }
  }

  #handleFatalDisconnect(
    message: string,
    cause?: unknown,
    exitCode?: number | null,
    sig?: NodeJS.Signals | null
  ): void {
    const wasClosed = this.#closed;
    this.#closed = true;
    this.attachedSessions.clear();
    this.#sessionUpdateListeners.clear();
    this.#permissionHandlers.clear();
    this.#rejectAllPending(
      new AgyAcpConnectionError(message, {
        turnStderrDelta: this.readStderrSince(0),
        exitCode: exitCode ?? this.#exitCode,
        signal: sig ?? this.#exitSignal,
        cause,
      })
    );
    if (!wasClosed) {
      if (!this.#exited) {
        sendSignalToProcessGroup(this.#child, "SIGTERM");
      }
      this.#notifyCloseListeners();
    }
  }

  #rejectAllPending(err: Error): void {
    for (const [, pending] of [...this.#pending]) {
      pending.reject(err);
    }
    this.#pending.clear();
  }

  #notifyCloseListeners(): void {
    for (const listener of [...this.#closeListeners]) {
      this.#closeListeners.delete(listener);
      try {
        listener();
      } catch {
        // Ignore close listener errors.
      }
    }
  }
}

interface PendingSpawnEntry {
  readonly promise: Promise<AgyAcpConnection>;
  waiters: number;
  aborted: boolean;
  conn?: AgyAcpConnection;
}

interface LockWaiter {
  readonly resolve: () => void;
  readonly reject: (err: Error) => void;
  readonly cleanupAbort?: () => void;
  settled: boolean;
}

interface SessionLockEntry {
  locked: boolean;
  readonly queue: LockWaiter[];
}

const activeAcpPools = new Set<AgyAcpPool>();
const activeDiscoveryConnections = new Set<AgyAcpConnection>();
let acpExitHookInstalled = false;

function ensureAcpExitCleanup(): void {
  if (acpExitHookInstalled) {
    return;
  }
  acpExitHookInstalled = true;
  process.once("exit", () => {
    for (const pool of [...activeAcpPools]) {
      try {
        pool.closeAllSync();
      } catch {
        // Ignore errors during process exit teardown.
      }
    }
    for (const conn of [...activeDiscoveryConnections]) {
      try {
        conn.closeSync();
      } catch {
        // Ignore errors during process exit teardown.
      }
    }
  });
}

function buildEnvFingerprint(env: Readonly<Record<string, string>>): string {
  const keys = Object.keys(env).sort();
  const pairs: Array<[string, string]> = [];
  for (const key of keys) {
    pairs.push([key, env[key]!]);
  }
  return JSON.stringify(pairs);
}

function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) {
    return promise;
  }
  if (signal.aborted) {
    return Promise.reject(createAbortError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => {
      reject(createAbortError());
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      }
    );
  });
}

export class AgyAcpPool {
  readonly #options: ResolvedPoolOptions;
  readonly #connections = new Map<string, AgyAcpConnection>();
  readonly #pendingSpawns = new Map<string, PendingSpawnEntry>();
  readonly #inFlight = new WeakMap<AgyAcpConnection, number>();
  readonly #idleTimers = new Map<AgyAcpConnection, ReturnType<typeof setTimeout>>();
  readonly #sessionLocks = new Map<string, SessionLockEntry>();

  #spawnCount = 0;

  constructor(options?: AgyAcpPoolOptions) {
    this.#options = resolvePoolOptions(options);
  }

  get spawnCount(): number {
    return this.#spawnCount;
  }

  getActivePids(): number[] {
    const pids = new Set<number>();
    for (const conn of this.#connections.values()) {
      if (conn.isAlive() && conn.pid !== undefined) {
        pids.add(conn.pid);
      }
    }
    for (const pending of this.#pendingSpawns.values()) {
      if (pending.conn?.isAlive() && pending.conn.pid !== undefined) {
        pids.add(pending.conn.pid);
      }
    }
    return [...pids];
  }

  async runPrompt(params: AgyAcpRunPromptParams): Promise<AgyAcpPromptResult> {
    if (params.signal?.aborted) {
      throw createAbortError("Aborted before launching ACP turn.");
    }

    const mcpServers = params.mcpServers ?? [];
    const key = this.#poolKey(params.binary, params.role, params.autoApprove, params.env);
    const conn = await this.#acquireConnection(key, params);

    this.#incrementInFlight(conn);
    const stderrMark = conn.getStderrWatermark();
    let sessionId: string | undefined;
    let releaseLock: (() => void) | undefined;
    let removeUpdateListener: (() => void) | undefined;
    let removePermissionHandler: (() => void) | undefined;

    const toolEmitState = new Map<string, { emitted: boolean }>();
    let lastUsedContextTokens = 0;

    try {
      if (params.conversationId) {
        releaseLock = await this.#acquireSessionLock(params.conversationId, params.signal);
        sessionId = await this.#ensureSession(conn, {
          conversationId: params.conversationId,
          cwd: params.cwd,
          mcpServers,
          signal: params.signal,
        });
      } else {
        sessionId = await this.#ensureSession(conn, {
          conversationId: undefined,
          cwd: params.cwd,
          mcpServers,
          signal: params.signal,
        });
        releaseLock = await this.#acquireSessionLock(sessionId, params.signal);
      }

      if (params.onPermissionRequest) {
        removePermissionHandler = conn.registerPermissionHandler(
          sessionId,
          params.onPermissionRequest
        );
      }

      removeUpdateListener = conn.registerSessionUpdateListener(sessionId, (update) => {
        const updateType = update.sessionUpdate;
        if (updateType === "agent_thought_chunk") {
          const content = isRecord(update.content) ? update.content : undefined;
          if (content?.type === "text" && typeof content.text === "string" && content.text.length > 0) {
            params.onUpdate?.({ kind: "thought", text: content.text });
          }
          return;
        }
        if (updateType === "agent_message_chunk") {
          const content = isRecord(update.content) ? update.content : undefined;
          if (content?.type === "text" && typeof content.text === "string" && content.text.length > 0) {
            params.onUpdate?.({ kind: "text", text: content.text });
          }
          return;
        }
        if (updateType === "tool_call" || updateType === "tool_call_update") {
          const toolCallId = asNonEmptyString(update.toolCallId);
          if (!toolCallId) {
            return;
          }
          const state = toolEmitState.get(toolCallId) ?? { emitted: false };
          if (state.emitted) {
            return;
          }
          const rawInput = update.rawInput !== undefined ? update.rawInput : update.args;
          const status = asNonEmptyString(update.status);
          const hasInput = hasNonEmptyInput(rawInput);
          const isActiveOrTerminal =
            status === "in_progress" || status === "completed" || status === "failed";
          if (hasInput || isActiveOrTerminal) {
            state.emitted = true;
            toolEmitState.set(toolCallId, state);
            params.onUpdate?.({
              kind: "tool",
              toolCallId,
              name: asNonEmptyString(update.name),
              title: asNonEmptyString(update.title),
              status,
              rawInput,
            });
          } else {
            toolEmitState.set(toolCallId, state);
          }
          return;
        }
        if (updateType === "usage_update") {
          const used = asFiniteNumber(update.used);
          const size = asFiniteNumber(update.size);
          if (used !== undefined && used > 0) {
            lastUsedContextTokens = Math.trunc(used);
            params.onUpdate?.({
              kind: "usage",
              used: lastUsedContextTokens,
              size: size !== undefined ? Math.trunc(size) : undefined,
            });
          }
        }
      });

      params.onSessionReady?.(sessionId);

      await this.#applySessionConfig(conn, sessionId, {
        model: params.model,
        effort: params.effort,
        mode: params.mode,
        signal: params.signal,
      });

      const promptRes = await this.#executePromptWithCancel(
        key,
        conn,
        sessionId,
        params.prompt,
        params.signal
      );

      const resultRecord = isRecord(promptRes) ? promptRes : {};
      const stopReason = asNonEmptyString(resultRecord.stopReason) ?? "end_turn";
      const usage = parseAcpUsage(resultRecord.usage);

      return {
        sessionId,
        stopReason,
        usage,
        lastUsedContextTokens,
        turnStderrDelta: conn.readStderrSince(stderrMark),
      };
    } catch (err) {
      const turnStderrDelta = conn.readStderrSince(stderrMark);
      if (err instanceof AgyAcpRpcError || err instanceof AgyAcpConnectionError) {
        err.turnStderrDelta = turnStderrDelta;
        throw err;
      }
      throw err;
    } finally {
      removeUpdateListener?.();
      removePermissionHandler?.();
      if (params.isolateConversation && sessionId && conn.isAlive()) {
        try {
          await conn.request(
            "session/close",
            { sessionId },
            { timeoutMs: this.#options.closeTimeoutMs }
          );
        } catch {
          // Best-effort cleanup for isolated side sessions.
        }
        conn.attachedSessions.delete(sessionId);
      }
      releaseLock?.();
      this.#decrementInFlight(key, conn, params.role);
    }
  }

  closeAllSync(): void {
    activeAcpPools.delete(this);
    for (const timer of this.#idleTimers.values()) {
      clearTimeout(timer);
    }
    this.#idleTimers.clear();

    const toClose = new Set<AgyAcpConnection>();
    for (const conn of this.#connections.values()) {
      toClose.add(conn);
    }
    for (const pending of this.#pendingSpawns.values()) {
      pending.aborted = true;
      if (pending.conn) {
        toClose.add(pending.conn);
      }
    }
    this.#connections.clear();
    this.#pendingSpawns.clear();

    for (const conn of toClose) {
      conn.closeSync();
    }
  }

  async closeAll(): Promise<void> {
    activeAcpPools.delete(this);
    for (const timer of this.#idleTimers.values()) {
      clearTimeout(timer);
    }
    this.#idleTimers.clear();

    const toClose = new Set<AgyAcpConnection>();
    for (const conn of this.#connections.values()) {
      toClose.add(conn);
    }
    for (const pending of this.#pendingSpawns.values()) {
      pending.aborted = true;
      if (pending.conn) {
        toClose.add(pending.conn);
      }
    }
    this.#connections.clear();
    this.#pendingSpawns.clear();

    await Promise.allSettled([...toClose].map((conn) => conn.close()));
  }

  #poolKey(
    binary: string,
    role: AgyAcpPoolRole,
    autoApprove: boolean,
    env: Readonly<Record<string, string>>
  ): string {
    return `${binary}\0${role}\0${autoApprove ? "yolo" : "prompt"}\0${buildEnvFingerprint(env)}`;
  }

  async #acquireConnection(
    key: string,
    params: AgyAcpRunPromptParams
  ): Promise<AgyAcpConnection> {
    const existing = this.#connections.get(key);
    if (existing?.isAlive()) {
      return existing;
    }
    if (existing) {
      this.#connections.delete(key);
    }

    let pending = this.#pendingSpawns.get(key);
    if (!pending) {
      activeAcpPools.add(this);
      ensureAcpExitCleanup();

      const args = buildAgyAcpArgs({ autoApprove: params.autoApprove });
      const entry: PendingSpawnEntry = {
        promise: Promise.resolve(undefined as unknown as AgyAcpConnection),
        waiters: 0,
        aborted: false,
      };
      this.#spawnCount += 1;

      const spawnPromise = AgyAcpConnection.spawnAndInitialize(
        params.binary,
        args,
        params.env,
        this.#options,
        (conn) => {
          entry.conn = conn;
          if (entry.aborted) {
            void conn.close();
          }
        }
      ).then(
        async (conn) => {
          if (this.#pendingSpawns.get(key) === entry) {
            this.#pendingSpawns.delete(key);
          }
          if (entry.aborted) {
            await conn.close();
            throw createAbortError("ACP spawn aborted because all waiters cancelled.");
          }
          this.#connections.set(key, conn);
          conn.onClose(() => {
            if (this.#connections.get(key) === conn) {
              this.#connections.delete(key);
            }
            const timer = this.#idleTimers.get(conn);
            if (timer !== undefined) {
              clearTimeout(timer);
              this.#idleTimers.delete(conn);
            }
          });
          return conn;
        },
        (err) => {
          if (this.#pendingSpawns.get(key) === entry) {
            this.#pendingSpawns.delete(key);
          }
          throw err;
        }
      );

      // Prevent unhandled rejection when all waiters abort before spawnPromise settles.
      spawnPromise.catch(() => {});

      entry.promise = spawnPromise;
      this.#pendingSpawns.set(key, entry);
      pending = entry;
    }

    pending.waiters += 1;
    try {
      return await raceWithAbort(pending.promise, params.signal);
    } catch (err) {
      pending.waiters = Math.max(0, pending.waiters - 1);
      if (pending.waiters === 0 && this.#pendingSpawns.get(key) === pending) {
        pending.aborted = true;
        this.#pendingSpawns.delete(key);
        if (pending.conn) {
          await pending.conn.close();
        }
      }
      throw err;
    }
  }

  #incrementInFlight(conn: AgyAcpConnection): void {
    const timer = this.#idleTimers.get(conn);
    if (timer !== undefined) {
      clearTimeout(timer);
      this.#idleTimers.delete(conn);
    }
    this.#inFlight.set(conn, (this.#inFlight.get(conn) ?? 0) + 1);
  }

  #decrementInFlight(key: string, conn: AgyAcpConnection, role: AgyAcpPoolRole): void {
    const next = Math.max(0, (this.#inFlight.get(conn) ?? 1) - 1);
    this.#inFlight.set(conn, next);
    if (role === "side" && next === 0 && conn.isAlive()) {
      const existing = this.#idleTimers.get(conn);
      if (existing !== undefined) {
        clearTimeout(existing);
      }
      const timer = setTimeout(() => {
        this.#idleTimers.delete(conn);
        if ((this.#inFlight.get(conn) ?? 0) === 0 && conn.isAlive()) {
          if (this.#connections.get(key) === conn) {
            this.#connections.delete(key);
          }
          void conn.close();
        }
      }, this.#options.sideIdleTtlMs);
      timer.unref?.();
      this.#idleTimers.set(conn, timer);
    }
  }

  #acquireSessionLock(sessionId: string, signal?: AbortSignal): Promise<() => void> {
    if (signal?.aborted) {
      return Promise.reject(createAbortError("Aborted while acquiring ACP session lock."));
    }

    let entry = this.#sessionLocks.get(sessionId);
    if (!entry) {
      entry = { locked: false, queue: [] };
      this.#sessionLocks.set(sessionId, entry);
    }

    const createRelease = (lockEntry: SessionLockEntry) => {
      let released = false;
      return () => {
        if (released) {
          return;
        }
        released = true;
        while (lockEntry.queue.length > 0) {
          const next = lockEntry.queue.shift()!;
          if (next.settled) {
            continue;
          }
          next.settled = true;
          next.cleanupAbort?.();
          next.resolve();
          return;
        }
        lockEntry.locked = false;
        if (this.#sessionLocks.get(sessionId) === lockEntry) {
          this.#sessionLocks.delete(sessionId);
        }
      };
    };

    if (!entry.locked) {
      entry.locked = true;
      return Promise.resolve(createRelease(entry));
    }

    const lockEntry = entry;
    return new Promise<() => void>((resolve, reject) => {
      let cleanupAbort: (() => void) | undefined;
      const waiter: LockWaiter = {
        resolve: () => resolve(createRelease(lockEntry)),
        reject,
        settled: false,
      };
      if (signal) {
        const onAbort = () => {
          if (waiter.settled) {
            return;
          }
          waiter.settled = true;
          const idx = lockEntry.queue.indexOf(waiter);
          if (idx >= 0) {
            lockEntry.queue.splice(idx, 1);
          }
          reject(createAbortError("Aborted while waiting for ACP session lock."));
        };
        signal.addEventListener("abort", onAbort, { once: true });
        cleanupAbort = () => signal.removeEventListener("abort", onAbort);
        (waiter as { cleanupAbort?: () => void }).cleanupAbort = cleanupAbort;
      }
      lockEntry.queue.push(waiter);
    });
  }

  async #ensureSession(
    conn: AgyAcpConnection,
    params: {
      readonly conversationId?: string;
      readonly cwd: string;
      readonly mcpServers: readonly AgyAcpMcpServerConfig[];
      readonly signal?: AbortSignal;
    }
  ): Promise<string> {
    assertMcpServersSupported(params.mcpServers, conn.agentCapabilities);
    const mcpServersKey = JSON.stringify(params.mcpServers);

    if (params.conversationId) {
      const existing = conn.attachedSessions.get(params.conversationId);
      if (existing) {
        if (existing.cwd === params.cwd && existing.mcpServersKey === mcpServersKey) {
          return params.conversationId;
        }
        try {
          await conn.request(
            "session/close",
            { sessionId: params.conversationId },
            { timeoutMs: this.#options.closeTimeoutMs, signal: params.signal }
          );
        } catch (err) {
          if (isAbortError(err)) {
            throw err;
          }
          // Best-effort close on drift before resuming with updated cwd/mcpServers.
        }
        conn.attachedSessions.delete(params.conversationId);
      }

      try {
        const res = await conn.request(
          "session/resume",
          {
            sessionId: params.conversationId,
            cwd: params.cwd,
            mcpServers: params.mcpServers,
          },
          { signal: params.signal }
        );
        const resumedId =
          (isRecord(res) ? asNonEmptyString(res.sessionId) : undefined) ?? params.conversationId;
        conn.attachedSessions.set(
          resumedId,
          seedAttachedSessionState(params.cwd, mcpServersKey, res)
        );
        return resumedId;
      } catch (err) {
        if (err instanceof AgyAcpRpcError && isSessionNotFoundRpcError(err.code, err.message)) {
          throw new AgyAcpSessionNotFoundError(
            params.conversationId,
            err.code,
            err.message,
            err.data,
            err.turnStderrDelta
          );
        }
        throw err;
      }
    }

    const res = await conn.request(
      "session/new",
      {
        cwd: params.cwd,
        mcpServers: params.mcpServers,
      },
      { signal: params.signal }
    );
    const sessionId = isRecord(res) ? asNonEmptyString(res.sessionId) : undefined;
    if (!sessionId) {
      throw new AgyAcpConnectionError("ACP session/new did not return a valid sessionId.");
    }
    conn.attachedSessions.set(sessionId, seedAttachedSessionState(params.cwd, mcpServersKey, res));
    return sessionId;
  }

  async #applySessionConfig(
    conn: AgyAcpConnection,
    sessionId: string,
    params: {
      readonly model?: string;
      readonly effort?: string;
      readonly mode?: string;
      readonly signal?: AbortSignal;
    }
  ): Promise<void> {
    const state = conn.attachedSessions.get(sessionId);
    if (!state) {
      return;
    }

    if (state.hasModelOption) {
      let modelChanged = false;
      if (params.model && params.model !== state.model) {
        const res = await conn.request(
          "session/set_config_option",
          { sessionId, configId: "model", value: params.model },
          { signal: params.signal }
        );
        modelChanged = true;
        if (isRecord(res)) {
          updateSessionStateFromConfigOptions(state, parseConfigOptions(res.configOptions));
        }
        state.model = params.model;
      }

      if (
        params.effort &&
        state.hasThoughtLevel &&
        (modelChanged || params.effort !== state.effort)
      ) {
        const res = await conn.request(
          "session/set_config_option",
          { sessionId, configId: "thought_level", value: params.effort },
          { signal: params.signal }
        );
        if (isRecord(res)) {
          updateSessionStateFromConfigOptions(state, parseConfigOptions(res.configOptions));
        }
        state.effort = params.effort;
      }

      if (params.mode && params.mode !== state.mode) {
        if (state.hasModeOption) {
          const res = await conn.request(
            "session/set_config_option",
            { sessionId, configId: "mode", value: params.mode },
            { signal: params.signal }
          );
          if (isRecord(res)) {
            updateSessionStateFromConfigOptions(state, parseConfigOptions(res.configOptions));
          }
          state.mode = params.mode;
        } else {
          await conn.request(
            "session/set_mode",
            { sessionId, modeId: params.mode },
            { signal: params.signal }
          );
          state.mode = params.mode;
        }
      }
      return;
    }

    // Legacy fallback when the server does not advertise `configOptions`.
    if (params.model) {
      const targetModelId = params.effort ? `${params.model}-${params.effort}` : params.model;
      if (targetModelId !== state.model) {
        await conn.request(
          "session/set_model",
          { sessionId, modelId: targetModelId },
          { signal: params.signal }
        );
        state.model = targetModelId;
        state.effort = params.effort;
      }
    }

    if (params.mode && params.mode !== state.mode) {
      await conn.request(
        "session/set_mode",
        { sessionId, modeId: params.mode },
        { signal: params.signal }
      );
      state.mode = params.mode;
    }
  }

  async #executePromptWithCancel(
    key: string,
    conn: AgyAcpConnection,
    sessionId: string,
    prompt: string,
    signal?: AbortSignal
  ): Promise<unknown> {
    if (signal?.aborted) {
      throw createAbortError("Aborted before ACP session/prompt.");
    }

    let cancelGraceTimer: ReturnType<typeof setTimeout> | undefined;
    let cancelTeardownPromise: Promise<void> | undefined;

    const triggerCancel = () => {
      if (conn.isAlive()) {
        conn.notify("session/cancel", { sessionId });
      }
      if (cancelGraceTimer === undefined) {
        cancelGraceTimer = setTimeout(() => {
          if (this.#connections.get(key) === conn) {
            this.#connections.delete(key);
          }
          cancelTeardownPromise = conn.close();
        }, this.#options.cancelGraceMs);
        cancelGraceTimer.unref?.();
      }
    };

    const onAbort = () => triggerCancel();
    signal?.addEventListener("abort", onAbort, { once: true });

    try {
      return await conn.request("session/prompt", {
        sessionId,
        prompt: [{ type: "text", text: prompt }],
      });
    } finally {
      signal?.removeEventListener("abort", onAbort);
      if (cancelGraceTimer !== undefined) {
        clearTimeout(cancelGraceTimer);
      }
      if (cancelTeardownPromise) {
        await cancelTeardownPromise;
      }
    }
  }
}

/**
 * Reads the signed-in account's model catalog from one short-lived unmodified
 * `agy acp --stdio` process: `initialize`, `session/new` (no MCP servers), best-effort
 * `session/close`, then process teardown. The whole exchange is bounded by `timeoutMs`;
 * any failure (missing binary, auth error, timeout, protocol error) rejects.
 */
export async function discoverAgyAcpSessionCatalog(params: {
  readonly binary: string;
  readonly env: Readonly<Record<string, string>>;
  readonly cwd: string;
  readonly timeoutMs?: number;
}): Promise<AgyAcpSessionCatalog> {
  const timeoutMs = params.timeoutMs ?? DEFAULT_MODEL_DISCOVERY_TIMEOUT_MS;
  const deadline = Date.now() + timeoutMs;
  const options = resolvePoolOptions({
    initTimeoutMs: timeoutMs,
    killGraceMs: MODEL_DISCOVERY_KILL_GRACE_MS,
    closeTimeoutMs: MODEL_DISCOVERY_KILL_GRACE_MS,
  });
  ensureAcpExitCleanup();
  let spawned = undefined as AgyAcpConnection | undefined;
  try {
    // spawnAndInitialize tears the process down itself when `initialize` fails.
    const conn = await AgyAcpConnection.spawnAndInitialize(
      params.binary,
      buildAgyAcpArgs(),
      params.env,
      options,
      (child) => {
        spawned = child;
        activeDiscoveryConnections.add(child);
      }
    );
    const result = await conn.request(
      "session/new",
      { cwd: params.cwd, mcpServers: [] },
      { timeoutMs: Math.max(1, deadline - Date.now()) }
    );
    const sessionId = isRecord(result) ? asNonEmptyString(result.sessionId) : undefined;
    if (!sessionId) {
      throw new AgyAcpConnectionError("ACP session/new did not return a valid sessionId.");
    }
    try {
      await conn.request("session/close", { sessionId }, { timeoutMs: options.closeTimeoutMs });
    } catch {
      // Best-effort: the process is torn down below regardless.
    }
    return parseSessionCatalog(result);
  } finally {
    if (spawned) {
      await spawned.close();
      activeDiscoveryConnections.delete(spawned);
    }
  }
}
