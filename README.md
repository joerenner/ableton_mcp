# Ableton MCP

A [Model Context Protocol](https://modelcontextprotocol.io/) server that lets Claude Code control Ableton Live programmatically. Exposes 18 tools for manipulating sessions, tracks, clips, warp markers, and MIDI -- bridging the gap between an AI coding assistant and a professional DAW.

Includes an **auto-warp skill**: a recursive subdivision algorithm that quantizes audio clips to the beat grid by detecting onsets on-the-fly and snapping them to musically meaningful positions. This automates the most tedious step in sample-based music production.

## Architecture

```
Claude Code --(stdio)--> MCP Server (FastMCP, external Python)
                              |
                         TCP :9877
                              |
                         Remote Script (Ableton's embedded Python)
                              |
                         Live Object Model (Ableton internals)
```

Two processes are necessary because Ableton's scripting environment is sandboxed -- stdlib only, no pip packages, no external I/O except what the ControlSurface API provides. The Remote Script runs inside Ableton on the main thread; the MCP server runs externally with full library access.

## Requirements

- macOS (Ableton's Remote Script paths are macOS-specific)
- Ableton Live 11+ (warp marker APIs require Live 11)
- Python 3.10+
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code)

## Installation

### 1. Install the Python package

```bash
git clone https://github.com/joerenner/ableton-mcp.git
cd ableton-mcp
pip install -e .
```

For the auto-warp skill (onset detection), also install ML dependencies:

```bash
pip install -e ".[ml]"
```

### 2. Deploy the Remote Script

The Remote Script runs inside Ableton's embedded Python. Install it with:

```bash
./scripts/install_remote_script.sh
```

This auto-detects your Ableton version and copies the script to the correct location. To target a specific version:

```bash
./scripts/install_remote_script.sh "Live 12.3.6"
```

### 3. Enable in Ableton

1. Restart Ableton Live (full restart required -- toggling the control surface does not reimport Python modules)
2. Go to Preferences > Link/Tempo/MIDI > Control Surface
3. Select "AbletonMCP" from the dropdown

### 4. Register the MCP server

The repo includes a `.mcp.json` that registers the server automatically when you open the project in Claude Code. To register it globally (available in all projects):

```bash
claude mcp add --scope user ableton python -m ableton_mcp
```

**Note:** The `python` command in `.mcp.json` must resolve to the Python environment where you installed ableton-mcp. If you use conda or a virtualenv, either activate it before launching Claude Code or replace `python` with the full path to your environment's Python binary.

## Quick Start

Once everything is set up, open your Ableton project and start Claude Code in this repo:

```
> Get the session info and list all tracks

> Show me the warp markers on track 0, clip 2 in the arrangement

> Set the tempo to 92 BPM

> Add a warp marker at beat 4.0 mapped to sample time 2.15 on track 0, clip 0 in arrangement view
```

For the auto-warp skill:

```
> Auto-warp all clips in the arrangement
```

Claude will invoke the skill, which runs onset detection on each clip's audio, computes optimal warp marker placements via recursive subdivision, and places them in Ableton.

## Available Tools

| Category | Tools | Purpose |
|----------|-------|---------|
| Session | `get_session_info`, `play`, `stop`, `set_tempo` | Transport control |
| Tracks | `get_tracks`, `create_audio_track`, `create_midi_track`, `set_track_*` | Track management |
| Clips | `get_clip_info`, `set_clip_property`, `fire_clip`, `stop_clip` | Clip properties and triggering |
| Warp | `get/add/move/remove_warp_marker`, `set_warping`, `set_warp_mode` | Core warping workflow |
| Arrangement | `get_arrangement_clips` | Arrangement view access |
| MIDI | `get/add/remove_notes` | Note manipulation |

Clips are addressed by `track_index` + `clip_index` (session view) or with `arrangement=True` (arrangement view).

## The Auto-Warp Skill

### The problem

When producing music from samples (vinyl, stems, live recordings), the audio does not align with Ableton's beat grid. Producers manually place warp markers on transients and drag them to grid positions -- for a 4-minute song with 4 instrument stems, this can take 30+ minutes of tedious clicking.

### The solution: recursive subdivision quantization

Instead of detecting all transients and then quantizing, this does it in one recursive pass: detect onsets exactly where the algorithm needs them.

1. **Snap the clip end** to the nearest grid point
2. **Detect onsets** via librosa on the clip's audio region
3. **Auto-tune the threshold** -- if onset density exceeds `TARGET_DENSITY` (default 2.0/beat), raise the strength threshold to keep marker count manageable. Sparse bass gets threshold 0.15; dense guitar strumming gets 0.35.
4. **Recursive subdivision** starting from `[0, end]`:
   - Find the best onset in the section, scored by **middle-ness** (0.3), **grid proximity** (0.3), and **strength** (0.4)
   - Place a warp marker at the onset's audio position snapped to the nearest grid beat
   - Recurse on both sub-sections
   - Stop when the section is smaller than 1 beat or no candidate meets thresholds

Each marker is placed at the onset's actual audio position (`sample_time`) but snapped to the grid in `beat_time`. This is what time-stretches the audio to align with the beat. The recursive approach naturally handles hierarchy -- measure boundaries first, then beats, then subdivisions.

### Parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MIN_GRID` | 0.5 (eighth note) | How fine markers can snap. 1.0 = quarter notes only. |
| `TARGET_DENSITY` | 2.0 onsets/beat | When exceeded, auto-raises strength threshold. |
| `BASE_MIN_STRENGTH` | 0.15 | Absolute floor for onset strength. |
| `MIN_SECTION` | 1.0 beat | Recursion stop threshold. |
| `SKIP_TRACKS` | {} | Track indices to skip (e.g., ambient pads). |

### How it was built

The auto-warp algorithm was not designed upfront or pulled from a paper. It emerged from a live, iterative collaboration between a producer and Claude. The producer had deep intuition about how warping works but no way to articulate it as a complete algorithm. Claude could write code and manipulate Ableton via MCP but had no domain knowledge about music production warping workflows.

The process went through five distinct approaches -- TCN neural network, spectral flux, amplitude attacks, two-step pipeline, and finally recursive subdivision -- each shaped by what failed in the last. The producer described their mental model: "align the start and end, then find the next most coarse snap point, align that, move everything relative to it, then the next most coarse, and on and on." That verbal description became the algorithm directly.

This is a pattern worth noting: **domain experts can teach AI agents complex workflows interactively, without needing to write specifications or pseudocode**. The expert provides judgment and taste; the agent provides execution and iteration speed. The result is an algorithm neither could have produced alone.

See [TECHNICAL.md](TECHNICAL.md) for the full iteration history, ML pipeline details, and deep technical documentation.

## ML Pipeline (supplementary)

The repo also contains a complete ML pipeline for warp marker prediction, developed before the recursive subdivision approach:

- **Dataset extraction** (`dataset.py`): Parses Ableton .als files (gzip XML), extracts warp markers and onset annotations into SQLite
- **Data preparation** (`data.py`): Mel spectrograms, soft frame labels, chunked into shards
- **TCN model** (`model.py`): 7-layer temporal convolutional network with focal loss

Install ML dependencies with `pip install -e ".[ml]"`. Set `ABLETON_PROJECTS_ROOT` to point at your Ableton projects directory (defaults to `~/Music/Ableton/Projects`).

## Known Issues

- **macOS only** -- Remote Script paths and the install script assume macOS. Linux/Windows would need path adjustments.
- **Warp marker APIs** require Ableton Live 11+.
- **Shadow markers** (Ableton's auto-generated anchors at beat 0 and clip end) cannot be deleted.
- **MCP float casting** -- the MCP framework resolves `float | str` union types as strings. Handled in the code, but worth knowing if you extend the tools.
- **Full restart required** after Remote Script changes (toggling the control surface in preferences does not reimport Python modules).

## License

MIT
