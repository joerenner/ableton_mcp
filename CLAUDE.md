# Ableton MCP

MCP server for controlling Ableton Live from Claude Code.

## Architecture

```
Claude Code → stdio → MCP Server (Python/FastMCP) → TCP:9877 → Remote Script → LOM → Ableton Live
```

- **Remote Script** (`remote_script/AbletonMCP/`): Runs inside Ableton's embedded Python (stdlib only). TCP socket server, thread-safe command queue, processes commands on main thread via `update_display()`.
- **MCP Server** (`src/ableton_mcp/`): FastMCP server exposing tools. Communicates with Remote Script over TCP.

## Setup

```bash
# Install remote script (auto-detects Ableton version)
./scripts/install_remote_script.sh

# Install MCP server
pip install -e .
```

Then restart Ableton → Preferences → Link/Tempo/MIDI → Control Surface → select "AbletonMCP".

## Running

The MCP server is configured in `.mcp.json` and starts automatically when Claude Code uses Ableton tools. To test manually:

```bash
python -m ableton_mcp
```

## Key Constraints

- Remote Script uses **only stdlib** (Ableton's embedded Python)
- All LOM calls happen on Ableton's main thread via `update_display()` queue
- `MAX_COMMANDS_PER_TICK = 5` to avoid blocking Ableton
- Warp marker APIs require Live 11+
- `arrangement_clips` requires Live 11+

## Clip Addressing

- Session view: `track_index` + `clip_index`
- Arrangement view: `track_index` + `clip_index` + `arrangement=True`
