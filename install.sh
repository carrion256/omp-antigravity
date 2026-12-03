#!/usr/bin/env bash
# Install the TOS-compliant Google Antigravity provider & subagent extension for
# Oh My Pi (OMP) and clean up any legacy binary-shadowing / OAuth-extraction state.
#
# Idempotent: safe to re-run after OMP updates.
# Never modifies ~/.gemini/ (Antigravity's own native login and configuration).
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OMP_HOME="${OMP_HOME:-$HOME/.omp}"
GEMINI_HOME="${GEMINI_HOME:-$HOME/.gemini}"
EXT_SRC="$SCRIPT_DIR/antigravity-subagent.ts"
ACP_SRC="$SCRIPT_DIR/agy-acp.ts"
MCP_SRC="$SCRIPT_DIR/omp-delegate-mcp.ts"
EXT_NAME="antigravity-subagent.ts"

[ -f "$EXT_SRC" ] || { echo "missing extension source: $EXT_SRC" >&2; exit 1; }
[ -f "$ACP_SRC" ] || { echo "missing ACP transport source: $ACP_SRC" >&2; exit 1; }
[ -f "$MCP_SRC" ] || { echo "missing OMP delegate MCP source: $MCP_SRC" >&2; exit 1; }

# 1. Restore unmodified `agy` binaries in every OMP CLI bin root (if shadowed previously).
restored=0
for root in "$OMP_HOME/antigravity-cli/bin" "$OMP_HOME"/profiles/*/antigravity-cli/bin; do
  [ -d "$root" ] || continue
  for ver_dir in "$root"/*/; do
    [ -d "$ver_dir" ] || continue
    real_bin="${ver_dir}agy.real"
    bin="${ver_dir}agy"
    if [ -f "$real_bin" ]; then
      mv -f "$real_bin" "$bin"
      chmod 755 "$bin"
      echo "restored unmodified binary: $bin"
      restored=$((restored + 1))
    fi
    if [ -f "$bin" ] && head -c 2 "$bin" | grep -q '^#!'; then
      echo "ERROR: $bin is still a script shim with no agy.real backup" >&2
      exit 1
    fi
  done
done

# 2. Remove legacy prompt-spilling shim files and context cache if present.
if [ -f "$SCRIPT_DIR/agy-shim.py" ]; then
  rm -f "$SCRIPT_DIR/agy-shim.py"
  echo "removed legacy binary shim: $SCRIPT_DIR/agy-shim.py"
fi
if [ -d "$SCRIPT_DIR/context" ]; then
  rm -rf "$SCRIPT_DIR/context"
  echo "removed legacy spilled prompt cache: $SCRIPT_DIR/context"
fi

# 3. Purge extracted `antigravity-cli` OAuth credentials from OMP SQLite DBs
#    and remove OMP's staged token copies and tool-stripping bridge.md files.
if command -v python3 >/dev/null 2>&1; then
  OMP_HOME="$OMP_HOME" python3 - <<'PY'
import os
import sqlite3
from pathlib import Path

omp_home = Path(os.environ["OMP_HOME"])
candidates = [omp_home / "agent" / "agent.db"]
profiles_root = omp_home / "profiles"
if profiles_root.is_dir():
    for p in sorted(profiles_root.iterdir()):
        db = p / "agent" / "agent.db"
        if db.exists():
            candidates.append(db)

seen: set[Path] = set()
for candidate in candidates:
    real = candidate.resolve()
    if real in seen or not real.is_file():
        continue
    seen.add(real)
    conn = sqlite3.connect(str(real), timeout=30.0)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "auth_credentials" not in tables:
            continue
        with conn:
            ids = [
                row[0]
                for row in conn.execute(
                    "SELECT id FROM auth_credentials WHERE provider = ?",
                    ("antigravity-cli",),
                )
            ]
            if not ids:
                continue
            placeholders = ",".join("?" for _ in ids)
            for aux_table in (
                "auth_credential_refresh_leases",
                "auth_credential_blocks",
                "auth_credential_block_mirror_guard",
            ):
                if aux_table in tables:
                    conn.execute(
                        f"DELETE FROM {aux_table} WHERE credential_id IN ({placeholders})",
                        ids,
                    )
            cur = conn.execute(
                "DELETE FROM auth_credentials WHERE provider = ?",
                ("antigravity-cli",),
            )
            print(f"purged {cur.rowcount} antigravity-cli credential row(s) from {real}")
    finally:
        conn.close()
PY
fi

removed_artifacts=0
for gemini_root in "$OMP_HOME/antigravity-cli/gemini" "$OMP_HOME"/profiles/*/antigravity-cli/gemini; do
  [ -d "$gemini_root" ] || continue
  for acct_dir in "$gemini_root"/*/; do
    [ -d "$acct_dir" ] || continue
    for artifact in \
      "${acct_dir}antigravity-cli/antigravity-oauth-token" \
      "${acct_dir}config/agents/bridge.md"; do
      if [ -e "$artifact" ]; then
        rm -f "$artifact"
        echo "removed OMP proxy artifact: $artifact"
        removed_artifacts=$((removed_artifacts + 1))
      fi
    done
  done
done

# 4. Install the compliant extension into OMP default + profile extension dirs.
installed=0
EXT_DIRS=("$OMP_HOME/agent/extensions")
for prof_ext in "$OMP_HOME"/profiles/*/agent/extensions; do
  [ -d "$prof_ext" ] && EXT_DIRS+=("$prof_ext")
done

for ext_dir in "${EXT_DIRS[@]}"; do
  mkdir -p "$ext_dir"
  dest="$ext_dir/$EXT_NAME"
  ln -sfn "$EXT_SRC" "$dest"
  echo "installed extension: $dest -> $EXT_SRC"
  installed=$((installed + 1))
done

# 5. Post-install verification.
echo "--- verification ---"
for ext_dir in "${EXT_DIRS[@]}"; do
  for helper in agy-acp.ts omp-delegate-mcp.ts; do
    if [ -e "$ext_dir/$helper" ] || [ -L "$ext_dir/$helper" ]; then
      echo "FAIL: helper module must not be placed inside OMP extensions dir: $ext_dir/$helper" >&2
      exit 1
    fi
  done
done
if [ -d "$OMP_HOME" ]; then
  shadow_count=$(find "$OMP_HOME" -maxdepth 5 -name 'agy.real' 2>/dev/null | wc -l)
  [ "$shadow_count" -eq 0 ] || { echo "FAIL: $shadow_count agy.real shadow(s) remain" >&2; exit 1; }

  staged_count=$(find "$OMP_HOME" -maxdepth 6 \( -name 'bridge.md' -o -name 'antigravity-oauth-token' \) 2>/dev/null | wc -l)
  [ "$staged_count" -eq 0 ] || { echo "FAIL: $staged_count OMP proxy artifact(s) remain" >&2; exit 1; }
fi

if [ -f "$GEMINI_HOME/antigravity-cli/antigravity-oauth-token" ]; then
  echo "native agy auth intact: $GEMINI_HOME/antigravity-cli/antigravity-oauth-token"
else
  echo "NOTE: $GEMINI_HOME/antigravity-cli/antigravity-oauth-token not found; sign in natively with 'agy' (or OS keyring)." >&2
fi

if command -v bun >/dev/null 2>&1 && [ -f "$SCRIPT_DIR/antigravity-subagent.test.ts" ]; then
  bun test "$SCRIPT_DIR"
fi

echo "done: restored=$restored removed_artifacts=$removed_artifacts installed_extensions=$installed"
