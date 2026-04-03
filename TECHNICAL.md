# Ableton MCP: Technical Write-Up

## What It Is

Ableton MCP is a Model Context Protocol server that lets Claude Code control Ableton Live programmatically. It exposes 18 tools for manipulating sessions, tracks, clips, warp markers, and MIDI — bridging the gap between an AI coding assistant and a professional DAW.

On top of this infrastructure, we built an **auto-warp skill**: a recursive subdivision algorithm that quantizes audio clips to the beat grid by detecting onsets on-the-fly and snapping them to musically meaningful positions. This automates the most tedious step in music production — manually warping samples to the grid.

## How It Was Built: Interactive Knowledge Transfer

The auto-warp algorithm wasn't designed upfront or pulled from a paper — it emerged from a live, iterative collaboration between a producer and Claude. The producer had deep intuition about how warping works (what makes a good marker, when to snap vs. leave alone, how to subdivide a clip) but no way to articulate it as a complete algorithm. Claude had the ability to write code, run onset detection, and manipulate Ableton via MCP, but no domain knowledge about music production warping workflows.

The process was genuinely interactive teaching:

1. **Start with a concrete example.** We opened a bass clip in Ableton and walked through it together — the producer explaining what they'd do manually, Claude executing each step via MCP and showing the results.

2. **Iterate on live feedback.** After each step, the producer assessed the result directly in Ableton: "these are a little late," "still missing some peaks," "the guitar has too many." Claude adjusted the approach in real-time — switching from spectral flux to amplitude attacks after the producer pointed out markers weren't lining up with visible transients, adding RMS lag compensation when markers were consistently late by ~29ms.

3. **Converge through progressive refinement.** We went through five distinct approaches (TCN model, spectral flux, amplitude attacks, two-step pipeline, recursive subdivision) — each one informed by what failed in the last. The producer didn't prescribe the solution; they described the problem with each attempt, and the next approach was co-designed from that feedback.

4. **Formalize the intuition.** The recursive subdivision algorithm crystallized when the producer described their mental model: "align the start and end, then find the next most coarse snap point, align that, move everything else relative to it, then the next most coarse, and on and on." This verbal description — combined with the concept of "set" vs "unset" markers acting as walls — became the algorithm directly.

5. **Validate on diverse material.** Each iteration was tested on real clips (bass, guitar, keyboard, synth) with the producer giving pass/fail feedback. When the guitar produced markers on every eighth note, the producer said "too many" — leading to the auto-density threshold. When sixteenth-note snapping warped a bass clip unnecessarily, the minimum grid parameter was born.

This is a pattern worth noting: **domain experts can teach AI agents complex workflows interactively, without needing to write specifications or pseudocode**. The expert provides judgment and taste; the agent provides execution and iteration speed. The result is an algorithm neither could have produced alone — the producer couldn't have coded it, and Claude couldn't have designed it without the real-time feedback loop on real audio.

## Architecture

```
Claude Code ──(stdio)──▶ MCP Server (FastMCP, external Python)
                              │
                         TCP :9877
                              │
                         Remote Script (Ableton's embedded Python)
                              │
                         Live Object Model (Ableton internals)
```

Two processes are necessary because Ableton's scripting environment is sandboxed — stdlib only, no pip packages, no external I/O except what the ControlSurface API provides. The Remote Script runs inside Ableton on the main thread; the MCP server runs externally with full library access (librosa, numpy, torch).

**Thread safety**: The Remote Script accepts TCP connections on a daemon thread, queues commands, and processes up to 5 per `update_display()` tick on Ableton's main thread. Per-request response queues route results back to the correct caller, supporting concurrent operations.

## Components

### MCP Server (`src/ableton_mcp/server.py`)

18 FastMCP tools organized by workflow phase:

| Phase | Tools | Purpose |
|-------|-------|---------|
| Session | `get_session_info`, `play`, `stop`, `set_tempo` | Transport control |
| Tracks | `get_tracks`, `create_audio_track`, `set_track_*` | Track management |
| Clips | `get_clip_info`, `set_clip_property`, `fire_clip` | Clip properties |
| Warp | `get/add/move/remove_warp_marker`, `set_warping`, `set_warp_mode` | Core warping |
| Arrangement | `get_arrangement_clips` | Arrangement view access |
| MIDI | `get/add/remove_notes` | Note manipulation |

### Remote Script (`remote_script/AbletonMCP/`)

33 command handlers accessing Ableton's Live Object Model. Key implementation details:

- **WarpMarker constructor** in Ableton 12 takes `(sample_time, beat_time)` — args are swapped from what you'd expect. Discovered through trial and error with `cmd_debug_warp_api`.
- **`move_warp_marker`** computes distance (`new_beat - current_beat`) and calls `clip.move_warp_marker(current_beat, distance)`.
- **Numeric clip properties** (loop_end, end_marker, gain) must be cast to `float` before `setattr` — the MCP framework resolves union types as strings.
- **Shadow markers** (Ableton's auto-generated anchors at beat 0 and clip end) cannot be deleted.

### TCP Connection (`src/ableton_mcp/connection.py`)

Newline-delimited JSON protocol. Auto-reconnects on drop. Thread-safe via single lock. Singleton access via `get_connection()`.

## The Auto-Warp Skill

### Problem

When producing music from samples (vinyl, stems, live recordings), the audio doesn't align with Ableton's beat grid. Producers manually place warp markers on transients and drag them to grid positions — for a 4-minute song with 4 instrument stems, this can take 30+ minutes of tedious work.

### Solution: Recursive Subdivision Quantization

Instead of the traditional two-step approach (detect all transients, then quantize), we do it in one pass: detect onsets exactly where the algorithm needs them.

**Algorithm**:

1. **Snap end** — Move the clip's end to the nearest grid point, set `loop_end` to match.

2. **Detect onsets** — Run librosa onset detection on the clip's audio region. All onsets are characterized by sample position and strength.

3. **Auto-tune threshold** — If onset density exceeds `TARGET_DENSITY` (default 2.0/beat), raise the strength threshold to the percentile that gives ~2 onsets/beat. This adapts automatically: sparse bass gets threshold 0.15, dense guitar strumming gets 0.35.

4. **Recursive subdivision** — Starting from `[0, end]`:
   - Find the best onset in the section: scored by **middle-ness** (0.3), **grid proximity** (0.3), and **strength** (0.4)
   - Add a warp marker at `(nearest_grid_beat, onset_sample_time)`
   - Recurse on both sub-sections
   - Stop when section < 1 beat or no candidate meets thresholds

**Key insight**: Each warp marker is placed at the onset's actual audio position (sample_time) but snapped to the grid in beat_time. This is what time-stretches the audio to align with the grid. The recursive approach naturally handles the hierarchy — measure boundaries first, then beats, then subdivisions.

### Iteration History

Each approach was tested on real clips with the producer giving direct feedback in Ableton. What failed in each attempt directly shaped the next:

1. **TCN neural network** (96K params, trained on 40K clips) — Good coarse placement but ~50ms timing imprecision. Producer: "it does great for creating markers in generally the right place but is slightly off on a lower level." Led to exploring hybrid approaches.

2. **Spectral flux onset detection** — Standard librosa onset detection. Producer looked at the markers on the waveform: "not lining up with the main transients that are seen." Spectral flux detects timbral changes, not amplitude peaks. Led to switching detector type entirely.

3. **Amplitude attack detection** (RMS - local average) — Producer: "overall really good, lined up perfectly but still missing some peaks." Solved the alignment problem. RMS lag (~29ms) discovered when producer said "they are all a little late." Sliding window percentile added when quiet sections got no markers.

4. **Two-step pipeline** (detect all transients → place markers → quantize separately) — Worked well for placement, but during quantization weak transients near grid points got snapped unnecessarily. Producer identified the issue: markers 3 and 4 on a bass clip weren't real transients but got forced onto sixteenth notes.

5. **Recursive subdivision** (current) — Born from the producer describing their mental model in conversation: "align the start and end to the closest obvious grid point, then align everything else to this, then find the next most coarse snap point..." This verbal walkthrough became the algorithm. Onset detection moved inline — only detect where you need a marker, not everywhere. The density auto-threshold came from the guitar test: "too many markers" → auto-raise threshold for dense instruments.

### Parameters

Two primary knobs control output:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MIN_GRID` | 0.5 (eighth note) | How fine markers can snap. 1.0 = quarter notes only. |
| `TARGET_DENSITY` | 2.0 onsets/beat | When exceeded, auto-raises strength threshold. Lower = fewer markers on dense instruments. |

Supporting parameters: `BASE_MIN_STRENGTH` (0.15, absolute floor), `MIN_SECTION` (1.0 beat, recursion stop), `HOP` (128, onset precision).

### Results

Tested on a 4-track bossa nova arrangement (bass, guitar, keyboard, synth — 48 clips):

- **Bass**: 4-10 markers per 8-beat clip. Sparse, clean snaps to quarter/eighth notes.
- **Guitar**: 6-10 markers per clip. Auto-threshold raised to ~0.35 for dense strumming. Skips weak ghost notes.
- **Keyboard**: 4-10 markers. Moderate density adaptation.
- **Synth**: 5-10 markers. Detects subtle energy changes even in pads (may want to skip via `SKIP_TRACKS` for ambient instruments).

## ML Pipeline (Supplementary)

The repo also contains a complete ML pipeline for warp marker prediction, developed before the recursive subdivision approach:

- **Dataset extraction** (`dataset.py`): Parses Ableton .als files (gzip XML), extracts warp markers and onset annotations into SQLite. 40K+ clips from the user's project library.

- **Data preparation** (`data.py`): Converts audio regions to mel spectrograms (128 mels, 10ms hop), creates soft frame labels (1.0 at marker, 0.25 at ±1 frame), chunks into 10s segments, saves as compressed .npz shards.

- **TCN model** (`model.py`): 7-layer temporal convolutional network with 3.8s receptive field. Focal loss for class imbalance. Early stopping on F1. Inference via `predict_audio()`.

While the TCN was superseded by the rule-based approach for the auto-warp skill (better timing precision, no training needed), the pipeline remains useful for future experiments — e.g., learning per-instrument warp marker preferences from the user's historical placements.

## Deployment

```bash
# MCP server: registered globally via claude mcp add
claude mcp add --scope user ableton \
  /Users/joerenner/anaconda3/envs/arb/bin/python -m ableton_mcp

# Remote Script: copy to Ableton's User Remote Scripts
cp -r remote_script/AbletonMCP/ \
  "~/Library/Preferences/Ableton/Live 12.3.6/User Remote Scripts/AbletonMCP/"

# IMPORTANT: Must fully restart Ableton after Remote Script changes
# (toggling the control surface doesn't reimport Python modules)
```

## Known Issues

- **Sample time extrapolation**: Some clips reference audio positions beyond the file's duration (Ableton's internal coordinate system). These clips are skipped.
- **MCP float casting**: The MCP framework resolves `float | str` union types as strings. Fixed by casting in both `server.py` and `handlers.py`, but the MCP server needs restart after code changes.
- **Clip end trimming**: `loop_end` controls arrangement clip length, not `end_marker`. Discovered through experimentation.
- **End marker detection**: The algorithm's auto-snap of clip ends can miss the correct position. Current workaround: user manually sets clip boundaries before running quantization.
