# omp-antigravity

An [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) extension that integrates the unmodified Google Antigravity CLI (`agy`) within the permitted bounds of the [Google Antigravity Additional Terms of Service](https://antigravity.google/terms).

## Why

Google's Antigravity Terms of Service prohibit extracting Antigravity OAuth tokens outside the official runtime and prohibit repurposing the Antigravity harness as a raw model proxy for an external agent loop, while expressly permitting:

- wrapping the unmodified Antigravity harness with a third-party user interface,
- calling the unmodified Antigravity harness as a tool or subagent from another harness, and
- using the Antigravity CLI in headless or ACP mode (`agy acp --stdio` / `agy -p`).

This extension runs the unmodified `agy` binary with Antigravity's own authentication (`~/.gemini/antigravity-cli`), built-in tools, rules, skills, MCP servers, and agent loop:

- **Zero OAuth extraction or refresh in OMP** — `agy` owns its login natively; OMP's built-in `antigravity-cli` provider is unregistered on `session_start`.
- **No tool-loop hijacking** — never creates `bridge.md`, never attaches `--ide-mcp-port`, never forwards OMP's system prompt or tool definitions (`_meta.antigravity.systemPrompt.append` is never sent), and never emits `toolCall` turns back to OMP's external loop.
- **No oversized system-prompt 429s** — Antigravity runs with its own lean prompt and native `~/.gemini/config` customizations rather than OMP's appended system prompt.

## What it registers in OMP

1. **Provider `antigravity`** (`api: antigravity-headless-harness`):
   - Speaks standard ACP JSON-RPC 2.0 over stdio (`agy acp --stdio`) by default via `agy-acp.ts`, keeping one warm `"main"` daemon per OMP session (eliminating per-turn cold starts) and routing ephemeral background requests (`recap`, `composer-prediction`, `compaction:handoff`) onto a separate 60 s idle-reaped `"side"` daemon pool.
   - Exposes the Antigravity models the signed-in `agy` account offers, with OMP's native reasoning/effort switch (`--thinking`, `:low`/`:medium`/`:high`/`:xhigh`, and OMP's TUI thinking toggle) mapped via ACP `session/set_config_option` (`model` + `thought_level`, with `session/set_model` fallback). See [Model discovery](#model-discovery).
   - Streams native thinking (`agent_thought_chunk`) and deduplicated native tool activity (`[agy: <tool>] ...`) into OMP's `thinking` display, streams response text live, reports single-step context occupancy from ACP `usage_update.used`, supports graceful `session/cancel`, and bridges interactive `session/request_permission` prompts through OMP's `ctx.ui.select` when a TUI is active.
   - Persists `conversationId` in OMP session history (`providerPayload.type = "antigravityHeadless"`) so follow-up turns and `omp -c` / `-r` resume the native Antigravity session across processes via `session/resume` (and self-heal via a bounded plain-text handoff if the prior Antigravity conversation was deleted on disk).
   - Attaches the built-in additive `omp-delegate` stdio MCP server (`omp-delegate-mcp.ts`) on primary `"main"` ACP sessions (never on `"side"` turns), exposing `delegate_task` and `list_omp_agents` to Antigravity without touching or replacing Antigravity's native tools. Delegated calls route live through the active OMP profile's `config.yml` (`modelRoles`, `task.agentModelOverrides`, `retry.fallbackChains`, `task.maxConcurrency`, `task.maxRecursionDepth`) and `agents/*.md` definitions (supporting parallel calls and OMP's `orchestrate` keyword workflow).
   - Supports instant rollback to single-shot `agy -p` stream-json mode via `OMP_AGY_TRANSPORT=print` with bidirectional `conversationId` resumption.
   - Note: Because Antigravity executes its own harness rather than proxying OMP's loop, turns running on `antigravity/*` use Antigravity's native tools/rules/skills/MCPs plus the additive `omp-delegate` MCP server (and any extra servers in `OMP_AGY_MCP_SERVERS_JSON` or `~/.gemini/config/mcp_config.json`).
   - Known ACP difference: `agy acp` does not accept `--disable-slash-commands` (print-mode only). OMP intercepts OMP slash commands before invoking the provider; if you need literal `--disable-slash-commands` behavior for raw prompts starting with a native `agy` slash command (such as `/plan` or `/goal`), set `OMP_AGY_TRANSPORT=print`.
2. **Tool `antigravity`**:
   - Runs single-shot unmodified `agy -p --output-format=stream-json` so sessions running any other model in OMP can delegate self-contained tasks to Antigravity as a subagent.
   - Supports `prompt`, `cwd`, `model`, `effort`, `mode` (`auto` | `accept-edits` | `plan`), `conversation_id`, `agent` (explicitly rejecting `bridge`), `add_dirs`, `sandbox`, `disable_slash_commands`, and `timeout_seconds`.
3. **Slash command `/agy`**:
   - Delegates directly from the OMP composer over single-shot `agy -p`:
     ```text
     /agy [--model <id>] [--effort <level>] [--mode <auto|accept-edits|plan>] [--continue | --conversation <uuid>] [--sandbox] <prompt>
     ```

## Configuration Environment Variables

- `OMP_AGY_TRANSPORT`: `"acp"` (default) or `"print"` (instant rollback to single-shot `agy -p --output-format=stream-json`, preserving `conversationId` resumption).
- `OMP_AGY_ACP_PERMISSIONS`: set to `"auto-approve"` to pass `--dangerously-skip-permissions` even in interactive OMP TUI sessions. In headless `omp -p` (where `ctx.hasUI === false`), auto-approve is enabled automatically for parity with `agy -p`. Read-only `toolChoice === "none"` side turns always stay non-yolo in `mode: "plan"` with fail-closed `cancelled` permission responses.
- `OMP_AGY_DELEGATE_MCP`: built-in `omp-delegate` MCP server toggle on primary `"main"` ACP sessions (enabled by default; set to `"0"`/`"false"`/`"off"` to disable). An explicit entry named `"omp-delegate"` in `OMP_AGY_MCP_SERVERS_JSON` overrides the built-in entry.
- `OMP_AGY_DELEGATE_BUN`: optional explicit path to the `bun` executable used to launch `omp-delegate-mcp.ts` (otherwise auto-discovered on `PATH` / `~/.bun/bin/bun`).
- `OMP_AGY_MCP_SERVERS_JSON`: optional JSON array of extra additive ACP `mcpServers` entries attached to primary `"main"` sessions only (never attached to ephemeral `"side"` sessions, never replacing native `agy` tools, and stripped from child process environments):
  - Stdio server: `{"name":"omp-delegate","command":"/path/to/server","args":["--stdio"],"env":[{"name":"KEY","value":"VAL"}]}`
  - Remote HTTP/SSE server: `{"type":"http","name":"docs","url":"https://example.com/mcp","headers":[{"name":"Authorization","value":"Bearer ..."}]}`
- `OMP_AGY_DISCOVER_MODELS`: model discovery toggle (enabled by default; set to `"0"`/`"false"`/`"off"`/`"no"` to always register the static model list).

## Requirements

- [Oh My Pi (`omp`)](https://github.com/can1357/oh-my-pi)
- Official Google Antigravity CLI (`agy`) installed on `PATH` (or pointed to via `AGY_BIN`) and signed in natively via `agy`
- `bun` (for running the test suite; OMP itself bundles Bun)

## Install

```bash
git clone https://github.com/carrion256/omp-antigravity.git
cd omp-antigravity
./install.sh
```

`install.sh` is idempotent and:

1. Restores any previously shadowed `agy.real` binaries under `~/.omp` back to unmodified `agy`.
2. Removes extracted `antigravity-cli` OAuth rows from OMP's `agent.db` and removes OMP's staged `antigravity-oauth-token` and `bridge.md` files (never touching `~/.gemini/`).
3. Symlinks `antigravity-subagent.ts` (and never `agy-acp.ts` or `omp-delegate-mcp.ts`, which OMP resolves via symlink realpath relative to the repository) into `~/.omp/agent/extensions/` and every existing `~/.omp/profiles/*/agent/extensions/` directory.
4. Runs post-install checks and `bun test`.

Set `OMP_HOME` or `GEMINI_HOME` to override default `~/.omp` / `~/.gemini` paths.

## Usage

```bash
# Use Antigravity directly as an OMP model/provider with OMP's native thinking switch
omp --model antigravity/gemini-4-neon --thinking xhigh
omp --model antigravity/gemini-4-carbon --thinking low

# Continue a saved OMP session (resumes native agy session via ACP session/resume)
omp -c --model antigravity/gemini-4-neon --thinking high

# Instant fallback to single-shot agy -p transport
OMP_AGY_TRANSPORT=print omp --model antigravity/gemini-4-carbon --thinking low

# Run full unit & mock-ACP integration test suite
bun test
```

> Note: On the CLI, pass `--thinking <level>` rather than a `:level` suffix on `--model` for extension-registered providers (OMP parses `:level` on `--model` before extension providers load; `:level` selectors such as `antigravity/gemini-4-neon:xhigh` work in `config.yml` `modelRoles` and inside `/model`).

## Model discovery

Which models `agy` serves depends on the signed-in account: for example a Gemini Enterprise seat offers `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon` and `gemini-pro-orchestrator`, while a free consumer account offers only `gemini-4-hydrogen`. When the extension loads, it asks the unmodified `agy` which models the account offers instead of advertising a fixed list:

1. It spawns one short-lived `agy acp --stdio` (the same binary and argv the transport uses, with `agy`'s own login), sends `initialize` and `session/new` (`cwd` is an empty scratch directory, `mcpServers: []`), reads the reported catalog, closes the session and stops the process. `initialize` plus `session/new` are bounded to 5 seconds, followed by a brief teardown (about 1 s for `session/close`, then SIGTERM/SIGKILL).
2. Base model ids come from the `model` config option. Per-model efforts come from the `<model>-<effort>` variants in `models.availableModels` (`gemini-4-neon-xhigh`, …); a model listed only bare (the orchestrator) has no `thought_level`. Known ids keep their context limits; unknown ids get the default Gemini limits (1M context, 65,536 output tokens).
3. The raw catalog is cached for one hour in `$XDG_CACHE_HOME/omp-antigravity/agy-model-catalog.json` (default `~/.cache/...`), keyed by the resolved `agy` binary's path, size and modification time, so most OMP starts (and subagents) do not spawn `agy` and an `agy` upgrade re-discovers. Delete that file to re-discover immediately, e.g. after switching `agy` accounts.
4. If `agy` is missing, not signed in, times out, or reports no models, the provider registers the static list below and reports the error through OMP's extension logger (`pi.logger.warn`). Failures are not cached.

Static fallback list:

- `antigravity/gemini-4-neon` (`low`, `medium`, `high`, `xhigh`)
- `antigravity/gemini-4-carbon` (`low`, `medium`, `high`)
- `antigravity/gemini-4-hydrogen` (`low`, `medium`, `high`, `xhigh`)
- `antigravity/claude-opus-5-5` (`low`, `medium`, `high`)
- `antigravity/claude-sonnet-5-5` (`low`, `medium`, `high`)
- `antigravity/gemini-pro-orchestrator-neon`, `antigravity/gemini-pro-orchestrator`, `antigravity/gemini-pro-orchestrator-argon` (fixed orchestrator models; no `thought_level`)

`omp models antigravity` shows the list in effect.

## Binary resolution

`antigravity-subagent.ts` resolves the unmodified `agy` executable in order:

1. `AGY_BIN` environment variable (fails closed if missing, non-executable, or a `#!` wrapper script)
2. `agy` on `PATH` (skipping any `#!` wrapper scripts or paths containing `shim`)
3. Highest installed version under `~/.omp/antigravity-cli/bin/<version>/agy`
