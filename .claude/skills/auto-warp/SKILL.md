---
name: auto-warp
description: Warp Ableton audio clips so transients land on the grid, using a calibrated decode-offset fix plus dense-tick vision picking. Use when auto-warping/quantizing chopped samples (esp. MP3s) where markers must sit exactly on the obvious transients.
---

# Auto-Warp via Calibrated Vision Tick-Picking

Place sparse warp markers exactly on the transients a producer would hand-pick.
Position is chosen by a **vision agent picking from a dense, uniform tick grid**
at *known* sample positions — so the placement is exact (no ms estimation, no
DSP transient detection) — after first **calibrating the MP3 decode offset**,
which is the bug that makes "obvious on the image but wrong in Ableton".

This supersedes the old recursive-subdivision quantizer. That approach detected
onsets with librosa and snapped to grid; it failed because (a) DSP picks the
wrong feature on many real hits, and (b) **librosa and Ableton decode MP3s with a
constant ~tens-of-ms offset**, so even correct detections landed wrong.

## The core insight (read this first)

`ffprobe` on the project's MP3 showed `start_time≈0.025s` — an encoder delay.
librosa and Ableton handle that delay differently, producing a **constant offset
Δ** between librosa-time (what an analysis image is drawn in) and Ableton-time
(where `sample_time` actually lands). For the test file Δ ≈ **−42.7ms**,
consistent to ±0.5ms across transients.

Two consequences:
- **Placement math was always correct.** A tick at display-offset `off` is
  Ableton sample `marker_sample + off` no matter what Δ is.
- **Rendering was the bug.** Panels were drawn by indexing the librosa array at
  the *Ableton* `sample_time`, showing audio shifted by Δ. You pick the obvious
  transient on a shifted image → it lands Δ off. Fix: index librosa at
  `(s − Δ)` so the image shows the audio Ableton has there.

WAV clips have Δ = 0 (uncompressed, identical PCM both sides) — skip calibration.

## Prerequisites

- Ableton Live running with the AbletonMCP Remote Script (TCP :9877).
- Python: the **`arb` conda env** (`~/anaconda3/envs/arb/bin/python`), run from
  the repo root with `PYTHONPATH=src`. Base anaconda python has broken
  numba/librosa. Scripts talk to Ableton over TCP directly.
- Clips **consolidated**, each clip **start on a quarter-note grid**, **warping
  enabled**, base tempo set with warp off first.
- **Selection done**: each clip already has sparse interior markers at the
  structural beats you want pinned (anchor at beat 0 + ~1–4 backbeats). The fine
  pass only refines *position*; it does not choose *which* beats. Rough markers
  are fine as long as each sits within ±75ms (the `WIN`) of its true transient.
  (Selection can come from your hand-placement or a coarse vision/DSP pass.)

## Pipeline

```
calibrate Δ ─► render dense-tick panels (Δ-corrected) ─► vision picks attack tick
            ─► place at picked tick ─► re-render to verify (green on attack)
```

All scripts live in `scripts/`. Run everything from the repo root, e.g.:
`cd "$(git rev-parse --show-toplevel)" && PYTHONPATH=src ~/anaconda3/envs/arb/bin/python scripts/<x>.py`

### 1. Calibrate Δ  (`scripts/calibrate.py`)  — skip for WAV

Ask the user to **hand-drag 2+ markers onto obvious, isolated transients** (sharp
drum hits) in one clip — use unambiguous hits so subjectivity doesn't pollute the
measurement. Then:

```
PYTHONPATH=src python scripts/calibrate.py <clip_index>
```

It reads those markers (Ableton coords), finds the librosa **amplitude peak**
near each (the reliable matching feature — onset/energy scatter ~10ms, amp-peak
locks to <1ms), and reports `Δ = librosa_peak − ableton_marker`. A good
calibration has **spread < ~2ms** across markers. Paste the printed value into
`DELTA` at the top of `scripts/fine_render.py`.

### 2. Render dense-tick panels  (`scripts/fine_render.py`)

```
PYTHONPATH=src python scripts/fine_render.py $(seq 0 34)   # or specific indices
```

Per interior marker, writes a `±75ms` panel to `~/Desktop/autowarp_fine/clipN_fine.png`
with a uniform 5ms numbered tick grid (0–30; **tick 15 = current marker / green
line**), raw waveform (gray), rectified amplitude (dark), and low-freq energy
(orange). Also writes `fine_tasks.json` mapping every tick to its exact sample.
The `(s − DELTA)` index shift makes the image show Ableton's audio.

### 3. Vision picks the attack tick

For each panel, a vision agent picks the tick on the **sharp attack** (front edge
where the burst jumps out of the quiet floor — also the loudest point of a drum
hit). The image is in Ableton coords, so the picked tick lands exactly.

- **One clip:** use the `Agent` tool, give it the image path + this instruction,
  ask for `{"picks":[{"beat":B,"tick":T}], "reasoning":...}`.
- **Many clips:** fan out with the `Workflow` tool — one agent per clip
  (see "Workflow fan-out" below). 33 clips ≈ 1 min.

Agent prompt (per clip), self-contained:

> Read `~/Desktop/autowarp_fine/clip<CI>_fine.png`. It has N panels, left→right,
> for beats `<BEATS>`. Each panel is a ±75ms zoom. GREEN center line = current
> marker (0ms). Ticks 0..30 every 5ms; tick 15 = green; `ms = (tick−15)*5`.
> Layers: light gray = raw waveform, dark = rectified amplitude, orange =
> smoothed energy. For EACH panel pick the tick on the SHARP ATTACK — the front
> edge where the main transient jumps out of the quiet floor — for the most
> prominent burst nearest the green line. If it already sits on green, pick 15.
> Return ONLY `{"ticks":[t1,...], "reasoning":"..."}` with exactly N ticks in
> left→right order.

Assemble results into `~/Desktop/autowarp_fine/picks.json`:
`{"<clip_index>": [{"beat": B, "tick": T}, ...], ...}`

### 4. Place  (`scripts/fine_place.py`)

```
PYTHONPATH=src python scripts/fine_place.py
```

Moves each marker to its picked tick's exact `sample_time` (remove + re-add).
Tick 15 picks are left unchanged.

### 5. Verify by re-rendering

```
PYTHONPATH=src python scripts/fine_render.py $(seq 0 34)
```

Re-render centers each panel on the **new** marker, so the **green line should
now sit on the attack** for every panel. Spot-check the multi-marker clips.
Clean backbeats land crisply; softer buildup transients are inherently fuzzier —
flag those for the user's ear. The ultimate check is listening in Ableton.

> Do NOT verify with a full-clip "red line on librosa waveform" plot — that plots
> Ableton `sample_time` against the librosa array and is off by Δ. Use the
> Δ-corrected fine panels.

## Workflow fan-out (many clips)

Build a list `[{ci, beats:[...]}, ...]` from `fine_tasks.json`, then run a
`Workflow` with one `agent()` per clip under a single `parallel(...)`, each using
the prompt above and a schema `{ticks:[int 0..30], reasoning:string}`. Map each
agent's `ticks` back onto its `beats` (left→right) to build `picks.json`.

**Gotcha:** the Workflow `args` value does not reliably arrive as a JS array —
**embed the clip list as a literal in the script** (`const clips = [...]`) rather
than reading `args`. Edit the persisted script file and re-invoke with
`{scriptPath}` to iterate.

## Parameters (knobs)

| Param | Default | Meaning |
|-------|---------|---------|
| `DELTA` | 0.0427 | librosa↔Ableton MP3 decode offset (s). From `calibrate.py`. **0.0 for WAV.** Re-calibrate per file. |
| `WIN` | 0.075 | Half-width (s) of each panel. Must exceed the rough marker's distance from the true transient. Widen if a transient falls outside. |
| `STEP` | 0.005 | Tick spacing (s) = pick resolution (~±2.5ms). Smaller = denser menu. |
| `TRACK` | 0 | Arrangement track index. |

## Gotchas

- Arrangement clip `start_time` is **read-only** — reposition clips with
  `duplicate_clip_to_arrangement` + `delete_clip` (preprocessing step).
- Anchor = the beat-0 marker; pick it via `min(wm, key=lambda m: abs(m['beat_time']))`,
  not `wm[0]` (non-consolidated clips have a phantom negative-beat anchor).
- Live 12 `WarpMarker(sample_time, beat_time)` constructor swaps the args.
- Shadow/anchor markers can't be deleted — don't try.
- Vision is excellent at **selection** (which transient is structural) and, with
  Δ calibrated, at **position** (picking the exact attack tick). DSP alone is not
  trusted for either on real, messy samples.
