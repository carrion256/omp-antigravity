# omp-antigravity

An [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) extension that integrates the unmodified Google Antigravity CLI (`agy`) within the permitted bounds of the [Google Antigravity Additional Terms of Service](https://antigravity.google/terms).

## Why

Google's Antigravity Terms of Service prohibit extracting Antigravity OAuth tokens outside the official runtime and prohibit repurposing the Antigravity harness as a raw model proxy for an external agent loop, while expressly permitting:

- wrapping the unmodified Antigravity harness with a third-party user interface,
- calling the unmodified Antigravity harness as a tool or subagent from another harness, and
- using the Antigravity CLI in headless mode (`agy -p`).

This extension runs the unmodified `agy` binary in headless streaming JSON mode (`agy --print=<prompt> --output-format=stream-json`) with Antigravity's own authentication (`~/.gemini/antigravity-cli`), built-in tools, rules, skills, MCP servers, and agent loop:

- **Zero OAuth extraction or refresh in OMP** — `agy` owns its login natively; OMP's built-in `antigravity-cli` provider is unregistered on `session_start`.
- **No tool-loop hijacking** — never creates `bridge.md`, never attaches `--ide-mcp-port`, never forwards OMP's system prompt or tool definitions, and never emits `toolCall` turns back to OMP's external loop.
- **No oversized system-prompt 429s** — Antigravity runs with its own lean prompt and native `~/.gemini/config` customizations rather than OMP's appended system prompt.

## What it registers in OMP

1. **Provider `antigravity`** (`api: antigravity-headless-harness`):
   - Exposes base Antigravity models with OMP's native reasoning/effort switch (`--thinking`, `:low`/`:medium`/`:high`/`:xhigh`, and OMP's TUI thinking toggle) mapped directly to `agy --effort`:
     - `antigravity/gemini-4-neon` (`low`, `medium`, `high`, `xhigh`)
     - `antigravity/gemini-4-carbon` (`low`, `medium`, `high`)
     - `antigravity/gemini-4-hydrogen` (`low`, `medium`, `high`, `xhigh`)
     - `antigravity/claude-opus-5-5` (`low`, `medium`, `high`)
     - `antigravity/claude-sonnet-5-5` (`low`, `medium`, `high`)
     - `antigravity/gemini-pro-orchestrator-neon`, `antigravity/gemini-pro-orchestrator`, `antigravity/gemini-pro-orchestrator-argon` (fixed orchestrator models; no `--effort`)
   - Streams Antigravity's native tool activity into OMP's `thinking` display (`[agy: <tool>] ...`) and streams final response text live into the transcript.
   - Persists `conversationId` in OMP session history (`providerPayload.type = "antigravityHeadless"`) so follow-up turns and `omp -c` / `-r` resume the native Antigravity conversation via `--conversation` with warm prompt caching.
   - Note: Because Antigravity executes its own harness rather than proxying OMP's loop, turns running on `antigravity/*` use Antigravity's native tools/rules/skills/MCPs rather than OMP-only built-in tools.
2. **Tool `antigravity`**:
   - Lets sessions running any other model in OMP delegate self-contained tasks to unmodified `agy` as a subagent.
   - Supports `prompt`, `cwd`, `model`, `effort`, `mode` (`auto` | `accept-edits` | `plan`), `conversation_id`, `agent` (explicitly rejecting `bridge`), `add_dirs`, `sandbox`, `disable_slash_commands`, and `timeout_seconds`.
3. **Slash command `/agy`**:
   - Delegates directly from the OMP composer:
     ```text
     /agy [--model <id>] [--effort <level>] [--mode <auto|accept-edits|plan>] [--continue | --conversation <uuid>] [--sandbox] <prompt>
     ```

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
3. Symlinks `antigravity-subagent.ts` into `~/.omp/agent/extensions/` and every existing `~/.omp/profiles/*/agent/extensions/` directory.
4. Runs post-install checks and `bun test`.

Set `OMP_HOME` or `GEMINI_HOME` to override default `~/.omp` / `~/.gemini` paths.

## Usage

```bash
# Use Antigravity directly as an OMP model/provider with OMP's native thinking switch
omp --model antigravity/gemini-4-neon --thinking xhigh
omp --model antigravity/gemini-4-carbon --thinking low

# Or continue a saved OMP session (automatically resumes native agy --conversation)
omp -c --model antigravity/gemini-4-neon --thinking high

# Run unit tests
bun test antigravity-subagent.test.ts
```

> Note: On the CLI, pass `--thinking <level>` rather than a `:level` suffix on `--model` for extension-registered providers (OMP parses `:level` on `--model` before extension providers load; `:level` selectors such as `antigravity/gemini-4-neon:xhigh` work in `config.yml` `modelRoles` and inside `/model`).

## Binary resolution

`antigravity-subagent.ts` resolves the unmodified `agy` executable in order:

1. `AGY_BIN` environment variable (fails closed if missing, non-executable, or a `#!` wrapper script)
2. `agy` on `PATH` (skipping any `#!` wrapper scripts or paths containing `shim`)
3. Highest installed version under `~/.omp/antigravity-cli/bin/<version>/agy`
