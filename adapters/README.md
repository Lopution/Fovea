# Coding-Agent Adapters

All adapters talk to a single local `fovea serve` daemon (`http://127.0.0.1:8787` by default, configurable via `FOVEA_URL` or `SPOTLIGHT_LOCAL_URL`) and fail 100% open if the daemon is offline.

## 1. Pi (`@earendil-works/pi-coding-agent` 1.10+)

Copy or load [`pi/fovea-pi-ext.ts`](pi/fovea-pi-ext.ts) as a Pi extension:

```bash
pi -e /path/to/fovea/adapters/pi/fovea-pi-ext.ts ...
```

What it does:
- Injects a concise `## Tool Output Shaping` system rule via `before_agent_start` (cache-stable).
- Shapes `read`, `grep`, `find`, and `bash` outputs in place (`outline`, `docs`, deterministic 0 ms `tests`, lossless `dump`, `seen`, calibrated `window`).
- Tracks per-session `ShapeState` (folded spans, hidden/collapsed witness lines, conversation identifiers) and resets cleanly on compaction (`session_compact`) and `edit`/`write`.
- Returns targeted ranged reads, folded-span expansions (`<=12K`), diffs (`<=12K`), and spill page-backs verbatim (with lossless `\r` progress collapse on noisy logs).

## 2. Antigravity (`PostToolUse` Hook)

Register [`antigravity/fovea-shaper.py`](antigravity/fovea-shaper.py) under `PostToolUse` in your `hooks.json`:

```json
{
  "fovea-shaper": {
    "PostToolUse": [
      {
        "matcher": "read_file|view_file|run_command|call_mcp_tool|read_resource",
        "hooks": [
          {
            "type": "command",
            "command": "python3 /path/to/fovea/adapters/antigravity/fovea-shaper.py",
            "timeout": 18
          }
        ]
      }
    ]
  }
}
```

Run its built-in self-test anytime:

```bash
python3 adapters/antigravity/fovea-shaper.py --self-test
```

## 3. `oh-my-pi` & MCP Clients

- **`oh-my-pi` drop-in**: `fovea serve` exposes `POST /v1/spotlight` (identity / `gzip` / `zstd`, 1..32 probes) on the same wire protocol.
- **MCP clients (Claude Code, Codex, Cursor, Antigravity, etc.)**: point any Streamable HTTP MCP client at `http://127.0.0.1:8787/mcp` for `spotlight_read`, `spotlight_find`, `spotlight_search`, and `spotlight_rank`.
