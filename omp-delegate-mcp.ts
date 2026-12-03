#!/usr/bin/env bun
/**
 * Standalone, zero-dependency stdio MCP server exposing Oh My Pi (OMP) subagent
 * delegation (`delegate_task` and `list_omp_agents`) to Google Antigravity CLI (`agy`)
 * as an additive MCP server.
 *
 * Design invariants:
 *   - Strictly additive: never removes or replaces Antigravity's native tools.
 *   - Reads live OMP routing from `<agentDir>/config.yml` (`modelRoles`,
 *     `task.agentModelOverrides`, `retry.fallbackChains`, `task.maxConcurrency`,
 *     `task.maxRecursionDepth`, `task.disabledAgents`) and `agents/*.md`
 *     (project `.omp/agents/*.md` > active profile `<agentDir>/agents/*.md` > `~/.omp/agent/agents/*.md`).
 *   - Executes delegated subagents via `omp -p --no-session --no-title --mode=json`,
 *     delivering prompts over stdin (no ARG_MAX limits) and isolating read-only
 *     agents via `--no-tools --tools <filtered>`.
 *   - Supports concurrent parallel `tools/call` execution bounded by `task.maxConcurrency`,
 *     MCP `notifications/progress`, and MCP `notifications/cancelled` process-group cleanup.
 */

import { spawn, type ChildProcessByStdio } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { Readable, Writable } from "node:stream";
import { StringDecoder } from "node:string_decoder";
import { fileURLToPath } from "node:url";

export const MCP_SERVER_NAME = "omp-delegate";
export const MCP_SERVER_VERSION = "1.0.0";
export const DEFAULT_PROTOCOL_VERSION = "2025-11-25";
export const DEFAULT_DELEGATE_TIMEOUT_SECONDS = 600;
export const MAX_DELEGATE_TIMEOUT_SECONDS = 3600;
export const DEFAULT_MAX_CONCURRENCY = 8;
export const DEFAULT_MAX_RECURSION_DEPTH = 2;
export const MAX_PROMPT_BYTES = 2 * 1024 * 1024;
export const MAX_STDERR_BYTES = 64 * 1024;
export const KILL_GRACE_MS = 500;

export const VALID_THINKING_LEVELS = [
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
  "auto",
] as const;

export type OmpThinkingLevel = (typeof VALID_THINKING_LEVELS)[number];

const THINKING_LEVEL_SET: ReadonlySet<string> = new Set(VALID_THINKING_LEVELS);

/** Built-in OMP tools accepted by `--tools` in headless `-p` mode (`ask` & internal `yield` omitted). */
export const HEADLESS_OMP_BUILTIN_TOOLS: ReadonlySet<string> = new Set([
  "read",
  "edit",
  "write",
  "bash",
  "grep",
  "glob",
  "find",
  "eval",
  "task",
  "wait",
  "todo",
  "web_search",
  "lsp",
  "ast_edit",
  "debug",
  "ast_grep",
  "github",
  "gitlab",
  "checkpoint",
  "rewind",
  "context_notes",
  "new_context",
  "retain",
  "recall",
  "reflect",
  "memory_edit",
  "learn",
  "manage_skill",
  "security_scan",
]);

export const DEFAULT_FULL_TOOLS: readonly string[] = [
  "read",
  "edit",
  "write",
  "bash",
  "grep",
  "glob",
  "find",
  "ast_edit",
  "ast_grep",
  "web_search",
  "task",
  "wait",
  "todo",
];

const WRITE_CAPABLE_TOOLS: ReadonlySet<string> = new Set([
  "edit",
  "write",
  "bash",
  "ast_edit",
  "eval",
]);

const ROLE_ALIAS_FALLBACKS: Readonly<Record<string, readonly string[]>> = {
  advisor: ["slow"],
  memory: ["tiny", "smol"],
  tiny: ["smol"],
  widget: ["smol"],
  security: ["security-reviewer"],
  "security-reviewer": ["security"],
};

const STRIPPED_CHILD_ENV_KEYS: ReadonlySet<string> = new Set([
  "PI_AGY_PATH",
  "OMP_AGY_MCP_SERVERS_JSON",
  "OMP_AGY_TRANSPORT",
  "OMP_AGY_ACP_PERMISSIONS",
  "OMP_AGY_DELEGATE_MCP",
]);

export interface OmpConfig {
  readonly agentDir: string;
  readonly ompHome: string;
  readonly modelRoles: Readonly<Record<string, string>>;
  readonly defaultThinkingLevel?: OmpThinkingLevel;
  readonly agentModelOverrides: Readonly<Record<string, readonly string[]>>;
  readonly disabledAgents: ReadonlySet<string>;
  readonly maxConcurrency: number;
  readonly maxRecursionDepth: number;
  readonly maxEffort?: OmpThinkingLevel;
  readonly fallbackChains: Readonly<Record<string, readonly string[]>>;
}

export interface OmpAgentDefinition {
  readonly name: string;
  readonly description: string;
  readonly model: readonly string[];
  readonly thinkingLevel?: OmpThinkingLevel;
  readonly tools?: readonly string[];
  readonly spawns?: "*" | readonly string[];
  readonly hasOutputSchema: boolean;
  readonly systemPromptBody: string;
  readonly sourcePath?: string;
}

export interface ResolvedAgentRoute {
  readonly agent: OmpAgentDefinition;
  readonly model?: string;
  readonly thinking?: OmpThinkingLevel;
  readonly tools: readonly string[];
  readonly readOnly: boolean;
  readonly routingSource: string;
}

export interface DelegatedTaskRequest {
  readonly agent: string;
  readonly prompt: string;
  readonly cwd: string;
  readonly description?: string;
  readonly model?: string;
  readonly thinking?: OmpThinkingLevel;
  readonly timeoutSeconds: number;
}

export interface DelegatedTaskResult {
  readonly ok: boolean;
  readonly agent: string;
  readonly model?: string;
  readonly thinking?: OmpThinkingLevel;
  readonly readOnly: boolean;
  readonly response: string;
  readonly durationMs: number;
  readonly exitCode: number | null;
  readonly error?: string;
  readonly aborted?: boolean;
  readonly timedOut?: boolean;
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

function parseYaml(text: string): unknown {
  const bunYaml = (globalThis as { Bun?: { YAML?: { parse?: (s: string) => unknown } } }).Bun
    ?.YAML?.parse;
  if (typeof bunYaml !== "function") {
    throw new Error("omp-delegate-mcp requires Bun runtime with Bun.YAML.parse.");
  }
  return bunYaml(text);
}

function normalizeThinkingLevel(value: unknown): OmpThinkingLevel | undefined {
  const str = asNonEmptyString(value)?.toLowerCase();
  return str && THINKING_LEVEL_SET.has(str) ? (str as OmpThinkingLevel) : undefined;
}

function normalizeStringList(value: unknown): string[] {
  if (typeof value === "string") {
    return value
      .split(",")
      .map((item) => item.trim())
      .filter((item) => item.length > 0);
  }
  if (Array.isArray(value)) {
    const out: string[] = [];
    for (const item of value) {
      if (typeof item === "string") {
        for (const piece of item.split(",")) {
          const trimmed = piece.trim();
          if (trimmed.length > 0) {
            out.push(trimmed);
          }
        }
      }
    }
    return out;
  }
  return [];
}

/**
 * Resolves the active OMP home and agent configuration directory using OMP's own
 * precedence (`PI_CODING_AGENT_DIR` > `OMP_PROFILE` / `PI_PROFILE` > `~/.omp/agent`).
 */
export function resolveOmpPaths(
  env: Readonly<Record<string, string | undefined>> = process.env
): { readonly ompHome: string; readonly agentDir: string; readonly profile?: string } {
  const ompHome = asNonEmptyString(env.OMP_HOME)
    ? path.resolve(env.OMP_HOME!.trim())
    : path.join(os.homedir(), ".omp");

  const explicitAgentDir = asNonEmptyString(env.PI_CODING_AGENT_DIR);
  const rawProfile = asNonEmptyString(env.OMP_PROFILE) ?? asNonEmptyString(env.PI_PROFILE);
  const profile = rawProfile && rawProfile !== "default" ? rawProfile : undefined;

  if (explicitAgentDir) {
    return { ompHome, agentDir: path.resolve(explicitAgentDir), profile };
  }
  if (profile) {
    return { ompHome, agentDir: path.join(ompHome, "profiles", profile, "agent"), profile };
  }
  return { ompHome, agentDir: path.join(ompHome, "agent") };
}

/**
 * Resolves the `omp` executable binary path.
 */
export function resolveOmpBinary(
  env: Readonly<Record<string, string | undefined>> = process.env
): string {
  const explicit = asNonEmptyString(env.OMP_BIN);
  if (explicit) {
    const resolved = path.resolve(explicit);
    try {
      fs.accessSync(resolved, fs.constants.X_OK);
      return resolved;
    } catch {
      throw new Error(`OMP_BIN is not executable: ${resolved}`);
    }
  }

  const pathDirs = (env.PATH ?? "")
    .split(path.delimiter)
    .map((dir) => dir.trim())
    .filter((dir) => dir.length > 0);

  for (const dir of pathDirs) {
    const candidate = path.join(dir, "omp");
    try {
      const stat = fs.statSync(candidate);
      if (stat.isFile()) {
        fs.accessSync(candidate, fs.constants.X_OK);
        return candidate;
      }
    } catch {
      // keep scanning
    }
  }

  const localFallback = path.join(os.homedir(), ".local", "bin", "omp");
  try {
    fs.accessSync(localFallback, fs.constants.X_OK);
    return localFallback;
  } catch {
    throw new Error(
      "Could not locate executable `omp` binary on PATH or at ~/.local/bin/omp. Set OMP_BIN."
    );
  }
}

/**
 * Reads and normalizes `<agentDir>/config.yml` (or `config.yaml`).
 */
export function loadOmpConfig(
  env: Readonly<Record<string, string | undefined>> = process.env
): OmpConfig {
  const { ompHome, agentDir } = resolveOmpPaths(env);
  const defaults: OmpConfig = {
    agentDir,
    ompHome,
    modelRoles: {},
    agentModelOverrides: {},
    disabledAgents: new Set(),
    maxConcurrency: DEFAULT_MAX_CONCURRENCY,
    maxRecursionDepth: DEFAULT_MAX_RECURSION_DEPTH,
    fallbackChains: {},
  };

  let rawText: string | undefined;
  for (const fileName of ["config.yml", "config.yaml"]) {
    const candidate = path.join(agentDir, fileName);
    if (fs.existsSync(candidate)) {
      try {
        rawText = fs.readFileSync(candidate, "utf8");
        break;
      } catch {
        // try next
      }
    }
  }
  if (!rawText) {
    return defaults;
  }

  let parsed: unknown;
  try {
    parsed = parseYaml(rawText);
  } catch {
    return defaults;
  }
  if (!isRecord(parsed)) {
    return defaults;
  }

  const modelRoles: Record<string, string> = {};
  if (isRecord(parsed.modelRoles)) {
    for (const [role, value] of Object.entries(parsed.modelRoles)) {
      const target = asNonEmptyString(value);
      if (target) {
        modelRoles[role.trim()] = target;
      }
    }
  }

  const taskCfg = isRecord(parsed.task) ? parsed.task : {};
  const agentModelOverrides: Record<string, string[]> = {};
  if (isRecord(taskCfg.agentModelOverrides)) {
    for (const [agentName, value] of Object.entries(taskCfg.agentModelOverrides)) {
      const patterns = normalizeStringList(value);
      if (patterns.length > 0) {
        agentModelOverrides[agentName.trim()] = patterns;
      }
    }
  }

  const disabledAgents = new Set<string>(normalizeStringList(taskCfg.disabledAgents));

  const rawMaxConc =
    typeof taskCfg.maxConcurrency === "number" && Number.isFinite(taskCfg.maxConcurrency)
      ? Math.trunc(taskCfg.maxConcurrency)
      : DEFAULT_MAX_CONCURRENCY;
  const maxConcurrency = Math.min(32, Math.max(1, rawMaxConc));

  const rawMaxDepth =
    typeof taskCfg.maxRecursionDepth === "number" && Number.isFinite(taskCfg.maxRecursionDepth)
      ? Math.trunc(taskCfg.maxRecursionDepth)
      : DEFAULT_MAX_RECURSION_DEPTH;
  const maxRecursionDepth = Math.min(10, Math.max(0, rawMaxDepth));

  const fallbackChains: Record<string, string[]> = {};
  if (isRecord(parsed.retry) && isRecord(parsed.retry.fallbackChains)) {
    for (const [role, value] of Object.entries(parsed.retry.fallbackChains)) {
      const chain = normalizeStringList(value);
      if (chain.length > 0) {
        fallbackChains[role.trim()] = chain;
      }
    }
  }

  return {
    agentDir,
    ompHome,
    modelRoles,
    defaultThinkingLevel: normalizeThinkingLevel(parsed.defaultThinkingLevel),
    agentModelOverrides,
    disabledAgents,
    maxConcurrency,
    maxRecursionDepth,
    maxEffort: normalizeThinkingLevel(taskCfg.maxEffort),
    fallbackChains,
  };
}

/**
 * Parses an OMP agent markdown file (`---` YAML frontmatter + prompt body).
 */
export function parseAgentMarkdown(
  content: string,
  fallbackName: string,
  sourcePath?: string
): OmpAgentDefinition {
  const fmMatch = content.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  let frontmatter: Record<string, unknown> = {};
  let body = content.trim();

  if (fmMatch) {
    try {
      const parsed = parseYaml(fmMatch[1] ?? "");
      if (isRecord(parsed)) {
        frontmatter = parsed;
      }
    } catch {
      // Treat malformed frontmatter gracefully as empty metadata.
    }
    body = (fmMatch[2] ?? "").trim();
  }

  const name = asNonEmptyString(frontmatter.name) ?? fallbackName;
  const description =
    asNonEmptyString(frontmatter.description) ??
    body
      .split(/\r?\n/)
      .map((line) => line.trim())
      .find((line) => line.length > 0) ??
    `OMP ${name} subagent`;

  const model = normalizeStringList(frontmatter.model);
  const thinkingLevel = normalizeThinkingLevel(frontmatter.thinkingLevel);

  let tools: string[] | undefined;
  if (frontmatter.tools !== undefined) {
    tools = normalizeStringList(frontmatter.tools);
  }

  let spawns: "*" | string[] | undefined;
  if (frontmatter.spawns === "*") {
    spawns = "*";
  } else if (frontmatter.spawns !== undefined) {
    const list = normalizeStringList(frontmatter.spawns);
    if (list.length > 0) {
      spawns = list;
    }
  }

  return {
    name,
    description,
    model,
    thinkingLevel,
    tools,
    spawns,
    hasOutputSchema: frontmatter.output !== undefined,
    systemPromptBody: body,
    sourcePath,
  };
}

const FALLBACK_TASK_AGENT: OmpAgentDefinition = {
  name: "task",
  description: "General-purpose OMP subagent with full capabilities for delegated multi-step tasks",
  model: ["@task"],
  thinkingLevel: "auto",
  spawns: "*",
  hasOutputSchema: false,
  systemPromptBody:
    "You are a worker agent for delegated tasks. Complete the assigned work accurately and concisely.",
};

/**
 * Discovers active OMP agents across:
 *   1. `~/.omp/agent/agents/*.md` (fallback when profile has no local agents dir)
 *   2. `<agentDir>/agents/*.md` (active profile / agentDir)
 *   3. `<cwd>/.omp/agents/*.md` (project-local overrides)
 */
export function discoverOmpAgents(
  config: OmpConfig,
  cwd?: string
): Map<string, OmpAgentDefinition> {
  const dirs: string[] = [];
  const defaultAgentsDir = path.join(config.ompHome, "agent", "agents");
  const profileAgentsDir = path.join(config.agentDir, "agents");

  if (path.resolve(defaultAgentsDir) !== path.resolve(profileAgentsDir)) {
    dirs.push(defaultAgentsDir);
  }
  dirs.push(profileAgentsDir);

  if (cwd) {
    dirs.push(path.join(path.resolve(cwd), ".omp", "agents"));
  }

  const agents = new Map<string, OmpAgentDefinition>();
  for (const dir of dirs) {
    if (!fs.existsSync(dir)) {
      continue;
    }
    let entries: string[];
    try {
      entries = fs.readdirSync(dir).filter((f) => f.endsWith(".md")).sort();
    } catch {
      continue;
    }
    for (const file of entries) {
      const fullPath = path.join(dir, file);
      try {
        const raw = fs.readFileSync(fullPath, "utf8");
        const stem = path.basename(file, ".md");
        const def = parseAgentMarkdown(raw, stem, fullPath);
        if (!config.disabledAgents.has(def.name)) {
          agents.set(def.name, def);
        }
      } catch {
        // skip unreadable file
      }
    }
  }

  if (agents.size === 0 && !config.disabledAgents.has("task")) {
    agents.set("task", FALLBACK_TASK_AGENT);
  }

  return agents;
}

/**
 * Splits a model or role selector into `{ base, thinking }` when it ends with
 * `:<validThinkingLevel>` (e.g. `@smol:max`, `lilith/dsv4:high`).
 */
export function splitModelPattern(pattern: string): {
  readonly base: string;
  readonly thinking?: OmpThinkingLevel;
} {
  const trimmed = pattern.trim();
  const lastColon = trimmed.lastIndexOf(":");
  if (lastColon > 0) {
    const suffix = trimmed.slice(lastColon + 1).trim().toLowerCase();
    if (THINKING_LEVEL_SET.has(suffix)) {
      return {
        base: trimmed.slice(0, lastColon).trim(),
        thinking: suffix as OmpThinkingLevel,
      };
    }
  }
  return { base: trimmed };
}

function extractRoleName(base: string): string | undefined {
  if (base === "default") {
    return "default";
  }
  if (base.startsWith("@") && base.length > 1) {
    return base.slice(1);
  }
  if (base.startsWith("pi/") && base.length > 3) {
    return base.slice(3);
  }
  return undefined;
}

/**
 * Expands `@role[:level]`, `pi/<role>[:level]`, or `default` against OMP's
 * `modelRoles`, role alias fallbacks, and `retry.fallbackChains`.
 */
export function expandModelRolePattern(
  pattern: string,
  config: OmpConfig,
  visited: Set<string> = new Set()
): { readonly model?: string; readonly thinking?: OmpThinkingLevel } {
  const trimmed = pattern.trim();
  if (!trimmed) {
    return {};
  }
  const { base, thinking: outerThinking } = splitModelPattern(trimmed);
  const role = extractRoleName(base);
  if (!role) {
    return { model: base, thinking: outerThinking };
  }
  if (visited.has(role)) {
    return {};
  }
  const nextVisited = new Set(visited);
  nextVisited.add(role);

  const candidates: string[] = [];
  if (config.modelRoles[role]) {
    candidates.push(config.modelRoles[role]);
  }
  for (const alias of ROLE_ALIAS_FALLBACKS[role] ?? []) {
    if (config.modelRoles[alias]) {
      candidates.push(config.modelRoles[alias]);
    }
  }
  const chain = config.fallbackChains[role];
  if (chain && chain.length > 0) {
    candidates.push(chain[0]!);
  }
  if (role !== "default" && config.modelRoles.default) {
    candidates.push(config.modelRoles.default);
  }

  for (const candidate of candidates) {
    const expanded = expandModelRolePattern(candidate, config, nextVisited);
    if (expanded.model) {
      return {
        model: expanded.model,
        thinking: outerThinking ?? expanded.thinking,
      };
    }
  }
  return {};
}

/**
 * Resolves the concrete `(model, thinking, tools, readOnly)` execution route for an agent.
 */
export function resolveAgentRoute(
  agent: OmpAgentDefinition,
  config: OmpConfig,
  overrides?: { readonly model?: string; readonly thinking?: OmpThinkingLevel }
): ResolvedAgentRoute {
  let chosenPattern: string | undefined;
  let routingSource = "default";

  if (overrides?.model) {
    chosenPattern = overrides.model;
    routingSource = "request.model";
  } else if (config.agentModelOverrides[agent.name]?.[0]) {
    chosenPattern = config.agentModelOverrides[agent.name]![0];
    routingSource = `task.agentModelOverrides.${agent.name}`;
  } else if (agent.model[0]) {
    chosenPattern = agent.model[0];
    routingSource = `agent.${agent.name}.model`;
  } else if (config.modelRoles.default) {
    chosenPattern = config.modelRoles.default;
    routingSource = "modelRoles.default";
  }

  const expanded = chosenPattern ? expandModelRolePattern(chosenPattern, config) : {};
  const thinking =
    overrides?.thinking ??
    expanded.thinking ??
    agent.thinkingLevel ??
    config.defaultThinkingLevel;

  let tools: string[];
  if (agent.tools !== undefined) {
    const filtered = new Set<string>();
    for (const tool of agent.tools) {
      if (HEADLESS_OMP_BUILTIN_TOOLS.has(tool)) {
        filtered.add(tool);
      }
    }
    if (agent.spawns === "*" || (Array.isArray(agent.spawns) && agent.spawns.length > 0)) {
      filtered.add("task");
    }
    tools = Array.from(filtered);
  } else {
    tools = [...DEFAULT_FULL_TOOLS];
  }

  const readOnly = !tools.some((tool) => WRITE_CAPABLE_TOOLS.has(tool));

  return {
    agent,
    model: expanded.model,
    thinking,
    tools,
    readOnly,
    routingSource,
  };
}

/**
 * Builds the `omp -p` CLI arguments for a resolved delegated subagent route.
 */
export function buildOmpDelegateArgs(params: {
  readonly route: ResolvedAgentRoute;
  readonly appendSystemPromptFile?: string;
  readonly antigravityExtensionPath?: string;
}): string[] {
  const args: string[] = ["-p", "--no-session", "--no-title", "--mode=json", "--auto-approve"];

  if (params.route.model) {
    args.push("--model", params.route.model);
  }
  if (params.route.thinking) {
    args.push("--thinking", params.route.thinking);
  }

  const targetsAntigravity = Boolean(
    params.route.model && params.route.model.toLowerCase().startsWith("antigravity/")
  );

  if (targetsAntigravity) {
    args.push("--no-extensions", "--no-lsp");
    if (params.antigravityExtensionPath && fs.existsSync(params.antigravityExtensionPath)) {
      args.push("-e", params.antigravityExtensionPath);
    }
    if (params.route.tools.length > 0) {
      args.push("--tools", params.route.tools.join(","));
    }
  } else {
    args.push("--no-tools");
    if (params.route.tools.length > 0) {
      args.push("--tools", params.route.tools.join(","));
    }
  }

  if (params.appendSystemPromptFile) {
    args.push("--append-system-prompt", params.appendSystemPromptFile);
  }

  return args;
}

/**
 * Builds a clean environment for child `omp -p` subagents, preserving active profile/auth
 * while incrementing `OMP_DELEGATE_DEPTH` and stripping internal extension control vars.
 */
export function buildOmpChildEnv(
  baseEnv: Readonly<Record<string, string | undefined>>,
  nextDepth: number
): Record<string, string> {
  const clean: Record<string, string> = {};
  for (const [key, value] of Object.entries(baseEnv)) {
    if (value === undefined || STRIPPED_CHILD_ENV_KEYS.has(key)) {
      continue;
    }
    clean[key] = value;
  }
  clean.OMP_DELEGATE_DEPTH = String(nextDepth);
  return clean;
}

/**
 * Parses current recursion depth from `OMP_DELEGATE_DEPTH`.
 */
export function parseDelegateDepth(
  env: Readonly<Record<string, string | undefined>> = process.env
): number {
  const raw = env.OMP_DELEGATE_DEPTH?.trim();
  if (!raw) {
    return 0;
  }
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
}

/**
 * Abort-aware counting semaphore to enforce OMP's `task.maxConcurrency`.
 */
export class AbortableSemaphore {
  #inUse = 0;
  readonly #waiters: Array<{
    readonly grant: () => void;
    readonly abort: () => void;
    settled: boolean;
  }> = [];

  async run<T>(
    limit: number,
    fn: () => Promise<T>,
    signal?: AbortSignal
  ): Promise<T> {
    if (signal?.aborted) {
      throw createAbortError("Delegated task cancelled before starting.");
    }
    const maxSlots = Math.max(1, limit);
    if (this.#inUse >= maxSlots) {
      await new Promise<void>((resolve, reject) => {
        const waiter = {
          settled: false,
          grant: () => {
            if (waiter.settled) return;
            waiter.settled = true;
            signal?.removeEventListener("abort", onAbort);
            resolve();
          },
          abort: () => {
            if (waiter.settled) return;
            waiter.settled = true;
            const idx = this.#waiters.indexOf(waiter);
            if (idx >= 0) this.#waiters.splice(idx, 1);
            reject(createAbortError("Delegated task cancelled while queued."));
          },
        };
        const onAbort = () => waiter.abort();
        signal?.addEventListener("abort", onAbort, { once: true });
        this.#waiters.push(waiter);
      });
    }

    this.#inUse += 1;
    try {
      return await fn();
    } finally {
      this.#inUse -= 1;
      const next = this.#waiters.shift();
      next?.grant();
    }
  }
}

function createAbortError(message: string): Error {
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

function killProcessGroup(pid: number | undefined, sig: NodeJS.Signals): void {
  if (typeof pid !== "number" || pid <= 0) {
    return;
  }
  try {
    if (process.platform !== "win32") {
      process.kill(-pid, sig);
    } else {
      process.kill(pid, sig);
    }
  } catch {
    try {
      process.kill(pid, sig);
    } catch {
      // already exited
    }
  }
}

function extractTextFromContentBlocks(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const block of content) {
    if (isRecord(block) && block.type === "text" && typeof block.text === "string") {
      parts.push(block.text);
    }
  }
  return parts.join("");
}

/**
 * Executes a single delegated OMP subagent via `omp -p --mode=json` with stdin prompt delivery.
 */
export async function runDelegatedOmpTask(
  request: DelegatedTaskRequest,
  options: {
    readonly config: OmpConfig;
    readonly route: ResolvedAgentRoute;
    readonly env?: Readonly<Record<string, string | undefined>>;
    readonly ompBinary?: string;
    readonly antigravityExtensionPath?: string;
    readonly signal?: AbortSignal;
    readonly onProgress?: (progress: number, message: string) => void;
  }
): Promise<DelegatedTaskResult> {
  const startedAt = performance.now();
  const baseEnv = options.env ?? process.env;
  const currentDepth = parseDelegateDepth(baseEnv);

  if (currentDepth >= options.config.maxRecursionDepth) {
    return {
      ok: false,
      agent: request.agent,
      model: options.route.model,
      thinking: options.route.thinking,
      readOnly: options.route.readOnly,
      response: "",
      durationMs: Math.round(performance.now() - startedAt),
      exitCode: null,
      error: `Delegation recursion limit reached (depth=${currentDepth}, task.maxRecursionDepth=${options.config.maxRecursionDepth}). Complete this step directly instead of delegating further.`,
    };
  }

  let ompBinary: string;
  try {
    ompBinary = options.ompBinary ?? resolveOmpBinary(baseEnv);
  } catch (err) {
    return {
      ok: false,
      agent: request.agent,
      model: options.route.model,
      thinking: options.route.thinking,
      readOnly: options.route.readOnly,
      response: "",
      durationMs: Math.round(performance.now() - startedAt),
      exitCode: null,
      error: err instanceof Error ? err.message : String(err),
    };
  }

  let tempDir: string | undefined;
  let promptFile: string | undefined;
  const appendLines: string[] = [];
  if (options.route.agent.systemPromptBody.length > 0) {
    appendLines.push(options.route.agent.systemPromptBody);
  }
  if (
    options.route.agent.hasOutputSchema ||
    options.route.agent.tools?.includes("yield")
  ) {
    appendLines.push(
      "Note: You are executing as a standalone delegated OMP subagent without a `yield` tool. Return your complete structured findings directly in your final response."
    );
  }
  if (appendLines.length > 0) {
    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "omp-delegate-"));
    promptFile = path.join(tempDir, `${options.route.agent.name}.md`);
    fs.writeFileSync(promptFile, appendLines.join("\n\n") + "\n", { mode: 0o600 });
  }

  const args = buildOmpDelegateArgs({
    route: options.route,
    appendSystemPromptFile: promptFile,
    antigravityExtensionPath: options.antigravityExtensionPath,
  });
  const childEnv = buildOmpChildEnv(baseEnv, currentDepth + 1);

  return await new Promise<DelegatedTaskResult>((resolve) => {
    let settled = false;
    let aborted = false;
    let timedOut = false;
    let progressStep = 0;
    let resolvedModel = options.route.model;
    let finalAssistantText = "";
    let streamedFallbackText = "";
    let assistantErrorMsg: string | undefined;
    let stderrBuf = "";

    const cleanupTemp = () => {
      if (tempDir) {
        try {
          fs.rmSync(tempDir, { recursive: true, force: true });
        } catch {
          // ignore
        }
        tempDir = undefined;
      }
    };

    const child: ChildProcessByStdio<Writable, Readable, Readable> = spawn(ompBinary, args, {
      cwd: request.cwd,
      env: childEnv,
      detached: process.platform !== "win32",
      stdio: ["pipe", "pipe", "pipe"],
    });

    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const terminateChild = () => {
      killProcessGroup(child.pid, "SIGTERM");
      if (!killTimer) {
        killTimer = setTimeout(() => {
          killProcessGroup(child.pid, "SIGKILL");
        }, KILL_GRACE_MS);
        killTimer.unref?.();
      }
    };

    const timeoutTimer = setTimeout(() => {
      timedOut = true;
      terminateChild();
    }, request.timeoutSeconds * 1000);
    timeoutTimer.unref?.();

    const onAbort = () => {
      aborted = true;
      terminateChild();
    };
    if (options.signal?.aborted) {
      onAbort();
    } else {
      options.signal?.addEventListener("abort", onAbort, { once: true });
    }

    const finish = (result: DelegatedTaskResult) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timeoutTimer);
      if (killTimer) {
        clearTimeout(killTimer);
      }
      options.signal?.removeEventListener("abort", onAbort);
      cleanupTemp();
      resolve(result);
    };

    child.stdin.on("error", () => {
      // Ignore EPIPE when child exits early.
    });
    try {
      child.stdin.end(request.prompt);
    } catch {
      // handled by close/error
    }

    const stdoutDecoder = new StringDecoder("utf8");
    let stdoutLineBuf = "";
    const handleStdoutLine = (rawLine: string) => {
      const trimmed = rawLine.trim();
      if (!trimmed.startsWith("{")) {
        return;
      }
      let ev: unknown;
      try {
        ev = JSON.parse(trimmed);
      } catch {
        return;
      }
      if (!isRecord(ev)) {
        return;
      }
      const evType = asNonEmptyString(ev.type);
      if (evType === "message_update" && isRecord(ev.assistantMessageEvent)) {
        const ame = ev.assistantMessageEvent;
        if (ame.type === "text_delta" && typeof ame.delta === "string") {
          streamedFallbackText += ame.delta;
        }
      } else if (evType === "tool_execution_start") {
        const toolName = asNonEmptyString(ev.toolName) ?? "tool";
        progressStep += 1;
        options.onProgress?.(progressStep, `${request.agent}: running ${toolName}`);
      } else if (
        (evType === "message_end" || evType === "turn_end") &&
        isRecord(ev.message) &&
        ev.message.role === "assistant"
      ) {
        const msg = ev.message;
        const provider = asNonEmptyString(msg.provider);
        const modelId = asNonEmptyString(msg.model);
        if (provider && modelId) {
          resolvedModel = `${provider}/${modelId}`;
        }
        const text = extractTextFromContentBlocks(msg.content).trim();
        if (text.length > 0) {
          finalAssistantText = text;
        }
        if (msg.stopReason === "error" || msg.stopReason === "aborted") {
          const errMsg = asNonEmptyString(msg.errorMessage);
          if (errMsg) {
            assistantErrorMsg = errMsg;
          }
        }
      } else if (evType === "agent_end" && Array.isArray(ev.messages)) {
        for (let i = ev.messages.length - 1; i >= 0; i -= 1) {
          const msg = ev.messages[i];
          if (isRecord(msg) && msg.role === "assistant") {
            const provider = asNonEmptyString(msg.provider);
            const modelId = asNonEmptyString(msg.model);
            if (provider && modelId) {
              resolvedModel = `${provider}/${modelId}`;
            }
            const text = extractTextFromContentBlocks(msg.content).trim();
            if (text.length > 0) {
              finalAssistantText = text;
            }
            if (msg.stopReason === "error" || msg.stopReason === "aborted") {
              const errMsg = asNonEmptyString(msg.errorMessage);
              if (errMsg) {
                assistantErrorMsg = errMsg;
              }
            }
            break;
          }
        }
      }
    };

    child.stdout.on("data", (chunk: Buffer) => {
      stdoutLineBuf += stdoutDecoder.write(chunk);
      let idx = stdoutLineBuf.indexOf("\n");
      while (idx >= 0) {
        const line = stdoutLineBuf.slice(0, idx);
        stdoutLineBuf = stdoutLineBuf.slice(idx + 1);
        handleStdoutLine(line);
        idx = stdoutLineBuf.indexOf("\n");
      }
    });

    child.stderr.on("data", (chunk: Buffer) => {
      const piece = chunk.toString("utf8");
      stderrBuf += piece;
      if (stderrBuf.length > MAX_STDERR_BYTES) {
        stderrBuf = stderrBuf.slice(-MAX_STDERR_BYTES);
      }
    });

    child.on("error", (err) => {
      finish({
        ok: false,
        agent: request.agent,
        model: resolvedModel,
        thinking: options.route.thinking,
        readOnly: options.route.readOnly,
        response: "",
        durationMs: Math.round(performance.now() - startedAt),
        exitCode: null,
        error: `Failed to spawn omp (${ompBinary}): ${err.message}`,
      });
    });

    child.on("close", (code, sig) => {
      stdoutLineBuf += stdoutDecoder.end();
      if (stdoutLineBuf.trim().length > 0) {
        handleStdoutLine(stdoutLineBuf);
      }
      const durationMs = Math.round(performance.now() - startedAt);
      const responseText = (finalAssistantText || streamedFallbackText).trim();

      if (aborted) {
        finish({
          ok: false,
          agent: request.agent,
          model: resolvedModel,
          thinking: options.route.thinking,
          readOnly: options.route.readOnly,
          response: responseText,
          durationMs,
          exitCode: code,
          aborted: true,
          error: `Delegated OMP agent "${request.agent}" was cancelled.`,
        });
        return;
      }

      if (timedOut) {
        finish({
          ok: false,
          agent: request.agent,
          model: resolvedModel,
          thinking: options.route.thinking,
          readOnly: options.route.readOnly,
          response: responseText,
          durationMs,
          exitCode: code,
          timedOut: true,
          error: `Delegated OMP agent "${request.agent}" timed out after ${request.timeoutSeconds}s.`,
        });
        return;
      }

      if (code !== 0 || assistantErrorMsg) {
        const stderrTail = stderrBuf.trim().slice(-1500);
        const reason =
          assistantErrorMsg ??
          (stderrTail.length > 0
            ? stderrTail
            : `omp exited with ${code !== null ? `code ${code}` : `signal ${sig ?? "unknown"}`}`);
        finish({
          ok: false,
          agent: request.agent,
          model: resolvedModel,
          thinking: options.route.thinking,
          readOnly: options.route.readOnly,
          response: responseText,
          durationMs,
          exitCode: code,
          error: reason,
        });
        return;
      }

      finish({
        ok: true,
        agent: request.agent,
        model: resolvedModel,
        thinking: options.route.thinking,
        readOnly: options.route.readOnly,
        response: responseText || "(OMP subagent completed with empty response.)",
        durationMs,
        exitCode: code,
      });
    });
  });
}

/**
 * Per-tool serialized JSON byte ceiling verified empirically against unmodified `agy`
 * (`1.5.18` & `1.5.22`): ACP per-session MCP tools above ~280-300 bytes are dropped from
 * eager tool registration (and non-eager ACP per-session tools are not enabled in
 * `call_mcp_tool`). Keeping each tool schema <= 270 bytes guarantees eager direct calls.
 */
export const MAX_EAGER_TOOL_SCHEMA_BYTES = 270;

function buildDelegateToolDefinition(): Record<string, unknown> {
  return {
    name: "delegate_task",
    description: "Delegate to OMP subagent (task/scout/sonic/etc; parallel OK).",
    inputSchema: {
      type: "object",
      properties: {
        agent: { type: "string" },
        prompt: { type: "string" },
        cwd: { type: "string" },
      },
      required: ["agent", "prompt"],
    },
  };
}

function buildListAgentsToolDefinition(): Record<string, unknown> {
  return {
    name: "list_omp_agents",
    description: "List OMP subagents, read/write scope, and routed models.",
    inputSchema: {
      type: "object",
      properties: {
        cwd: { type: "string" },
      },
    },
  };
}

export interface OmpDelegateMcpServerOptions {
  readonly input: Readable;
  readonly output: Writable;
  readonly defaultCwd?: string;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly ompBinary?: string;
  readonly antigravityExtensionPath?: string;
  readonly runTask?: typeof runDelegatedOmpTask;
}

/**
 * Minimal, spec-compliant stdio MCP server (JSON-RPC 2.0 newline-delimited)
 * supporting concurrent `tools/call` execution, progress notifications, and
 * `notifications/cancelled` child termination.
 */
export class OmpDelegateMcpServer {
  readonly #input: Readable;
  readonly #output: Writable;
  readonly #defaultCwd: string;
  readonly #env: Readonly<Record<string, string | undefined>>;
  readonly #ompBinary?: string;
  readonly #antigravityExtensionPath?: string;
  readonly #runTask: typeof runDelegatedOmpTask;
  readonly #semaphore = new AbortableSemaphore();
  readonly #inFlight = new Map<string, AbortController>();
  readonly #decoder = new StringDecoder("utf8");
  #lineBuf = "";
  #closed = false;

  constructor(options: OmpDelegateMcpServerOptions) {
    this.#input = options.input;
    this.#output = options.output;
    this.#defaultCwd = options.defaultCwd ? path.resolve(options.defaultCwd) : process.cwd();
    this.#env = options.env ?? process.env;
    this.#ompBinary = options.ompBinary;
    this.#antigravityExtensionPath = options.antigravityExtensionPath;
    this.#runTask = options.runTask ?? runDelegatedOmpTask;
  }

  start(): void {
    this.#input.on("data", (chunk: Buffer) => {
      if (this.#closed) return;
      this.#lineBuf += this.#decoder.write(chunk);
      let idx = this.#lineBuf.indexOf("\n");
      while (idx >= 0) {
        const line = this.#lineBuf.slice(0, idx);
        this.#lineBuf = this.#lineBuf.slice(idx + 1);
        this.#handleLine(line);
        idx = this.#lineBuf.indexOf("\n");
      }
    });

    const onClose = () => this.close();
    this.#input.on("end", onClose);
    this.#input.on("close", onClose);
    this.#output.on("error", () => {
      // Ignore EPIPE when host closes stdio.
    });
  }

  close(): void {
    if (this.#closed) {
      return;
    }
    this.#closed = true;
    for (const controller of this.#inFlight.values()) {
      controller.abort();
    }
    this.#inFlight.clear();
  }

  #send(message: Record<string, unknown>): void {
    if (this.#closed) {
      return;
    }
    try {
      this.#output.write(JSON.stringify(message) + "\n");
    } catch {
      // stdout closed
    }
  }

  #sendResult(id: string | number, result: unknown): void {
    this.#send({ jsonrpc: "2.0", id, result });
  }

  #sendError(id: string | number, code: number, message: string): void {
    this.#send({ jsonrpc: "2.0", id, error: { code, message } });
  }

  #sendProgress(progressToken: string | number | undefined, progress: number, message: string): void {
    if (progressToken === undefined) {
      return;
    }
    this.#send({
      jsonrpc: "2.0",
      method: "notifications/progress",
      params: { progressToken, progress, message },
    });
  }

  #handleLine(rawLine: string): void {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      return;
    }
    if (!isRecord(parsed)) {
      return;
    }

    const method = asNonEmptyString(parsed.method);
    const id =
      typeof parsed.id === "string" || typeof parsed.id === "number" ? parsed.id : undefined;
    const params = isRecord(parsed.params) ? parsed.params : {};

    if (!method) {
      return;
    }

    if (method === "notifications/initialized" || method === "notifications/roots/list_changed") {
      return;
    }

    if (method === "notifications/cancelled") {
      const reqId = params.requestId;
      if (typeof reqId === "string" || typeof reqId === "number") {
        const key = `${typeof reqId}:${String(reqId)}`;
        const controller = this.#inFlight.get(key);
        controller?.abort();
      }
      return;
    }

    // Ignore any other notifications (no id).
    if (id === undefined) {
      return;
    }

    if (method === "initialize") {
      const protocolVersion =
        asNonEmptyString(params.protocolVersion) ?? DEFAULT_PROTOCOL_VERSION;
      this.#sendResult(id, {
        protocolVersion,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: MCP_SERVER_NAME, version: MCP_SERVER_VERSION },
      });
      return;
    }

    if (method === "ping") {
      this.#sendResult(id, {});
      return;
    }

    if (method === "tools/list") {
      this.#sendResult(id, {
        tools: [
          buildDelegateToolDefinition(),
          buildListAgentsToolDefinition(),
        ],
      });
      return;
    }

    if (method === "tools/call") {
      // Dispatch asynchronously without blocking stdin so parallel delegate_task calls run concurrently.
      void this.#handleToolCall(id, params);
      return;
    }

    this.#sendError(id, -32601, `Method not found: ${method}`);
  }

  async #handleToolCall(id: string | number, params: Record<string, unknown>): Promise<void> {
    const toolName = asNonEmptyString(params.name);
    const args = isRecord(params.arguments) ? params.arguments : {};
    const meta = isRecord(params._meta) ? params._meta : {};
    const progressToken =
      typeof meta.progressToken === "string" || typeof meta.progressToken === "number"
        ? meta.progressToken
        : undefined;

    if (toolName === "list_omp_agents") {
      const rawCwd = asNonEmptyString(args.cwd);
      const cwd = rawCwd ? path.resolve(this.#defaultCwd, rawCwd) : this.#defaultCwd;
      const config = loadOmpConfig(this.#env);
      const agents = discoverOmpAgents(config, cwd);
      const rows = Array.from(agents.values())
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((agent) => {
          const route = resolveAgentRoute(agent, config);
          return {
            name: agent.name,
            description: agent.description,
            model: route.model ?? null,
            thinking: route.thinking ?? null,
            routingSource: route.routingSource,
            readOnly: route.readOnly,
            tools: route.tools,
            spawns: agent.spawns ?? null,
          };
        });
      this.#sendResult(id, {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              {
                agentDir: config.agentDir,
                maxConcurrency: config.maxConcurrency,
                maxRecursionDepth: config.maxRecursionDepth,
                currentDepth: parseDelegateDepth(this.#env),
                agents: rows,
              },
              null,
              2
            ),
          },
        ],
      });
      return;
    }

    if (toolName !== "delegate_task") {
      this.#sendResult(id, {
        isError: true,
        content: [{ type: "text", text: `Unknown tool: ${toolName ?? "(missing)"}` }],
      });
      return;
    }

    const requestKey = `${typeof id}:${String(id)}`;
    const controller = new AbortController();
    this.#inFlight.set(requestKey, controller);

    try {
      const config = loadOmpConfig(this.#env);
      const rawCwd = asNonEmptyString(args.cwd);
      const cwd = rawCwd ? path.resolve(this.#defaultCwd, rawCwd) : this.#defaultCwd;

      let cwdStat: fs.Stats;
      try {
        cwdStat = fs.statSync(cwd);
      } catch {
        this.#sendResult(id, {
          isError: true,
          content: [{ type: "text", text: `Working directory does not exist: ${cwd}` }],
        });
        return;
      }
      if (!cwdStat.isDirectory()) {
        this.#sendResult(id, {
          isError: true,
          content: [{ type: "text", text: `Working directory is not a directory: ${cwd}` }],
        });
        return;
      }

      const agents = discoverOmpAgents(config, cwd);
      const agentName = asNonEmptyString(args.agent);
      if (!agentName) {
        this.#sendResult(id, {
          isError: true,
          content: [
            {
              type: "text",
              text: `\`agent\` is required. Available OMP agents: ${Array.from(agents.keys()).sort().join(", ")}`,
            },
          ],
        });
        return;
      }

      const agentDef = agents.get(agentName);
      if (!agentDef) {
        this.#sendResult(id, {
          isError: true,
          content: [
            {
              type: "text",
              text: `Unknown OMP agent "${agentName}". Available agents: ${Array.from(agents.keys()).sort().join(", ")}`,
            },
          ],
        });
        return;
      }

      const prompt = asNonEmptyString(args.prompt);
      if (!prompt) {
        this.#sendResult(id, {
          isError: true,
          content: [{ type: "text", text: "`prompt` must be a non-empty string." }],
        });
        return;
      }
      const promptBytes = Buffer.byteLength(prompt, "utf8");
      if (promptBytes > MAX_PROMPT_BYTES) {
        this.#sendResult(id, {
          isError: true,
          content: [
            {
              type: "text",
              text: `Prompt is ${promptBytes} bytes, exceeding the ${MAX_PROMPT_BYTES}-byte safety limit.`,
            },
          ],
        });
        return;
      }

      const modelOverride = asNonEmptyString(args.model);
      if (modelOverride && modelOverride.startsWith("-")) {
        this.#sendResult(id, {
          isError: true,
          content: [{ type: "text", text: "`model` must not start with '-'." }],
        });
        return;
      }

      let thinkingOverride: OmpThinkingLevel | undefined;
      if (args.thinking !== undefined) {
        thinkingOverride = normalizeThinkingLevel(args.thinking);
        if (!thinkingOverride) {
          this.#sendResult(id, {
            isError: true,
            content: [
              {
                type: "text",
                text: `Invalid \`thinking\` level. Expected one of: ${VALID_THINKING_LEVELS.join(", ")}`,
              },
            ],
          });
          return;
        }
      }

      let timeoutSeconds = DEFAULT_DELEGATE_TIMEOUT_SECONDS;
      if (args.timeout_seconds !== undefined) {
        if (
          typeof args.timeout_seconds !== "number" ||
          !Number.isFinite(args.timeout_seconds) ||
          args.timeout_seconds <= 0 ||
          args.timeout_seconds > MAX_DELEGATE_TIMEOUT_SECONDS
        ) {
          this.#sendResult(id, {
            isError: true,
            content: [
              {
                type: "text",
                text: `\`timeout_seconds\` must be a number between 1 and ${MAX_DELEGATE_TIMEOUT_SECONDS}.`,
              },
            ],
          });
          return;
        }
        timeoutSeconds = Math.max(1, Math.round(args.timeout_seconds));
      }

      const route = resolveAgentRoute(agentDef, config, {
        model: modelOverride,
        thinking: thinkingOverride,
      });

      const description = asNonEmptyString(args.description);
      const label = description ? `${agentName} (${description})` : agentName;
      this.#sendProgress(
        progressToken,
        0,
        `Starting OMP ${label} via ${route.model ?? "default"}${route.thinking ? `:${route.thinking}` : ""}`
      );

      const result = await this.#semaphore.run(
        config.maxConcurrency,
        () =>
          this.#runTask(
            {
              agent: agentName,
              prompt,
              cwd,
              description,
              model: modelOverride,
              thinking: thinkingOverride,
              timeoutSeconds,
            },
            {
              config,
              route,
              env: this.#env,
              ompBinary: this.#ompBinary,
              antigravityExtensionPath: this.#antigravityExtensionPath,
              signal: controller.signal,
              onProgress: (step, msg) => this.#sendProgress(progressToken, step, msg),
            }
          ),
        controller.signal
      );

      const headerParts = [
        `[omp-delegate] agent=${result.agent}`,
        `model=${result.model ?? "default"}`,
        result.thinking ? `thinking=${result.thinking}` : undefined,
        `access=${result.readOnly ? "read-only" : "read/write"}`,
        `duration=${(result.durationMs / 1000).toFixed(1)}s`,
      ].filter((part): part is string => part !== undefined);

      if (!result.ok) {
        const errorBody = [
          headerParts.join(" "),
          `Error: ${result.error ?? "OMP subagent failed."}`,
          result.response ? `\nPartial response:\n${result.response}` : undefined,
        ]
          .filter((part): part is string => part !== undefined)
          .join("\n");
        this.#sendResult(id, {
          isError: true,
          content: [{ type: "text", text: errorBody }],
        });
        return;
      }

      this.#sendResult(id, {
        content: [
          {
            type: "text",
            text: `${headerParts.join(" ")}\n\n${result.response}`,
          },
        ],
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.#sendResult(id, {
        isError: true,
        content: [{ type: "text", text: `OMP delegation failed: ${msg}` }],
      });
    } finally {
      this.#inFlight.delete(requestKey);
    }
  }
}

if (import.meta.main) {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const extPath = path.join(scriptDir, "antigravity-subagent.ts");
  const defaultCwd =
    asNonEmptyString(process.env.OMP_DELEGATE_CWD) ?? process.cwd();

  const server = new OmpDelegateMcpServer({
    input: process.stdin,
    output: process.stdout,
    defaultCwd,
    env: process.env,
    antigravityExtensionPath: fs.existsSync(extPath) ? extPath : undefined,
  });
  server.start();

  const onSignal = () => {
    server.close();
    process.exit(0);
  };
  process.once("SIGTERM", onSignal);
  process.once("SIGINT", onSignal);
}
