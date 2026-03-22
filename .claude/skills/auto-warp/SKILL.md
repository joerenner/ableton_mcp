---
name: auto-warp
description: Quantize audio clips to the beat grid via recursive subdivision. Detects onsets on-the-fly, snaps strong transients to grid positions, and adapts threshold to instrument density. Use when the user asks to auto-warp, quantize, warp clips, or snap to grid in Ableton.
---

# Auto-Warp Ableton Clips

Recursive subdivision quantization: detect onsets on-the-fly, find the best subdivision point in each section (strong onset, near grid, near middle), snap it, and recurse. Automatically adapts onset strength threshold to instrument density.

## Prerequisites

- Ableton Live running with the AbletonMCP Remote Script active (TCP port 9877)
- Ableton MCP server connected (`/mcp` should show ableton as connected)
- Project must have audio clips in arrangement view
- **User must manually set clip start/end positions first** (where the first beat is)
- Base tempo should be set with warping off first, then warping enabled
- Clips should start with only anchor markers (no pre-placed warp markers)

## Quick Run

```bash
cd /Users/joerenner/Programming/ableton_mcp && \
PYTHONPATH=src /Users/joerenner/anaconda3/envs/arb/bin/python -u << 'PYEOF'
import librosa
import numpy as np
from ableton_mcp.connection import get_connection

# ── Parameters (knobs) ──
MIN_GRID = 0.5           # grid resolution: 1.0=quarter, 0.5=eighth, 0.25=sixteenth
BASE_MIN_STRENGTH = 0.15 # onset strength floor (below this, never considered)
TARGET_DENSITY = 2.0     # max onsets/beat before auto-raising threshold
MIN_SECTION = 1.0        # don't subdivide sections smaller than this (beats)
HOP = 128                # onset detection hop size (128 = 2.9ms resolution)
SKIP_TRACKS = set()      # track indices to skip (e.g. {3} for ambient/synth)

# ── Specify clips to process ──
# Set to None to process all clips, or list of (track_index, clip_index) tuples
TARGET_CLIPS = None  # e.g. [(0, 4), (1, 7)]

conn = get_connection()
conn.connect()

def quantize_clip(track_idx, clip_idx):
    """Run recursive subdivision quantization on a single clip."""
    clip_info = conn.send_command('get_clip_info', {
        'track_index': track_idx, 'clip_index': clip_idx, 'arrangement': True
    })
    wm = conn.send_command('get_warp_markers', {
        'track_index': track_idx, 'clip_index': clip_idx, 'arrangement': True
    })['warp_markers']

    clip_length = clip_info['length']
    audio_path = clip_info['file_path']

    if not clip_info.get('warping', False):
        try:
            conn.send_command('set_warping', {
                'track_index': track_idx, 'clip_index': clip_idx,
                'arrangement': True, 'enabled': True
            })
        except:
            return 0

    if len(wm) < 2:
        return 0

    # Beat-to-sample mapping from anchors
    sample_start = wm[0]['sample_time']
    dt_b = wm[-1]['beat_time'] - wm[0]['beat_time']
    dt_s = wm[-1]['sample_time'] - wm[0]['sample_time']
    if dt_s <= 0 or dt_b <= 0:
        return 0
    beats_per_sec = dt_b / dt_s
    sample_end = sample_start + clip_length / beats_per_sec

    # Check audio is in range
    duration = librosa.get_duration(path=audio_path)
    if sample_start >= duration or sample_end > duration + 0.5:
        print(f"  T{track_idx} clip {clip_idx}: sample range beyond audio, skipping")
        return 0

    sample_end = min(sample_end, duration)

    # ── Onset detection ──
    y, sr = librosa.load(audio_path, sr=44100)
    clip_y = y[int(sample_start * sr):int(sample_end * sr)]
    if len(clip_y) < 2048:
        return 0

    oenv = librosa.onset.onset_strength(y=clip_y, sr=sr, hop_length=HOP)
    otimes = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=HOP)
    frames = librosa.onset.onset_detect(y=clip_y, sr=sr, hop_length=HOP, backtrack=False, delta=0.03)

    all_onsets = []
    for f in frames:
        abs_st = sample_start + otimes[f]
        beat = otimes[f] * beats_per_sec
        all_onsets.append((abs_st, beat, float(oenv[f])))

    if not all_onsets:
        return 0

    # ── Auto-tune strength threshold based on density ──
    density = len(all_onsets) / clip_length
    strengths = np.array([s for _, _, s in all_onsets])
    min_strength = BASE_MIN_STRENGTH

    if density > TARGET_DENSITY:
        target_count = int(TARGET_DENSITY * clip_length)
        if target_count < len(strengths):
            min_strength = float(np.percentile(
                strengths, 100 * (1 - target_count / len(strengths))
            ))
            min_strength = max(min_strength, BASE_MIN_STRENGTH)

    # ── Step 1: Snap end to nearest grid ──
    nearest_end = round(clip_length / MIN_GRID) * MIN_GRID
    scale = nearest_end / clip_length
    end_sample = sample_start + nearest_end / beats_per_sec

    conn.send_command('add_warp_marker', {
        'track_index': track_idx, 'clip_index': clip_idx, 'arrangement': True,
        'beat_time': nearest_end, 'sample_time': end_sample
    })
    conn.send_command('set_clip_property', {
        'track_index': track_idx, 'clip_index': clip_idx, 'arrangement': True,
        'property': 'loop_end', 'value': nearest_end
    })

    # Scale onset beats by end-snap factor
    all_onsets = [(st, bt * scale, strength) for st, bt, strength in all_onsets]

    # ── Step 2: Recursive subdivision ──
    markers_added = [0]  # mutable counter

    def find_best(left, right):
        left_beat, _ = left
        right_beat, _ = right
        section_len = right_beat - left_beat
        mid = (left_beat + right_beat) / 2

        candidates = []
        for st, beat, strength in all_onsets:
            if beat <= left_beat + 0.1 or beat >= right_beat - 0.1:
                continue
            if strength < min_strength:
                continue
            nearest = round(beat / MIN_GRID) * MIN_GRID
            grid_dist = abs(beat - nearest)
            if grid_dist > 0.2 or nearest <= left_beat or nearest >= right_beat:
                continue

            middle_score = 1.0 - abs(beat - mid) / (section_len / 2)
            grid_score = 1.0 - grid_dist / 0.2
            strength_score = min(strength / 0.5, 1.0)
            score = middle_score * 0.3 + grid_score * 0.3 + strength_score * 0.4
            candidates.append((score, nearest, st, beat, strength))

        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0]

    def subdivide(left, right, depth=0):
        if right[0] - left[0] < MIN_SECTION:
            return
        result = find_best(left, right)
        if result is None:
            return

        score, grid_beat, onset_st, raw_beat, strength = result
        conn.send_command('add_warp_marker', {
            'track_index': track_idx, 'clip_index': clip_idx, 'arrangement': True,
            'beat_time': grid_beat, 'sample_time': onset_st
        })
        markers_added[0] += 1

        new = (grid_beat, onset_st)
        subdivide(left, new, depth + 1)
        subdivide(new, right, depth + 1)

    subdivide((0.0, sample_start), (nearest_end, end_sample))

    strong = sum(1 for s in strengths if s >= min_strength)
    print(f"  T{track_idx} clip {clip_idx}: {markers_added[0]} markers "
          f"(density {density:.1f}/beat, threshold {min_strength:.3f}, {strong} strong)")
    return markers_added[0]

# ── Process clips ──
if TARGET_CLIPS is None:
    all_clips = conn.send_command('get_arrangement_clips', {})['clips']
    clips_to_process = [(c['track_index'], c['clip_index']) for c in all_clips
                        if c['track_index'] not in SKIP_TRACKS]
else:
    clips_to_process = TARGET_CLIPS

grand_total = 0
for ti, ci in clips_to_process:
    grand_total += quantize_clip(ti, ci)

print(f"\nDone: {grand_total} markers placed")
conn.disconnect()
PYEOF
```

## Algorithm: Recursive Subdivision Quantization

### Start State Assumptions
- Clip has warping enabled with only anchor markers (beat 0 + shadow)
- User has manually positioned the clip start/end in the arrangement
- Base tempo is set correctly

### Flow
1. **Snap end** to nearest grid point (`MIN_GRID`), set `loop_end` to match
2. **Detect onsets** via librosa on the clip's audio region
3. **Auto-tune threshold**: if onset density > `TARGET_DENSITY`, raise `MIN_STRENGTH` to the percentile that gives ~`TARGET_DENSITY` onsets/beat
4. **Recursive subdivision**:
   - For section [left_SET, right_SET], find the best onset candidate
   - **Score** = 0.3×middle-ness + 0.3×grid proximity + 0.4×strength
   - Add warp marker at (nearest_grid_beat, onset_sample_time)
   - Recurse on both sub-sections
   - Stop when section < `MIN_SECTION` or no candidate meets thresholds

### Scoring
Each onset candidate is scored on three criteria:
- **Middle-ness** (0.3 weight): how close to the section center (1.0 = dead center)
- **Grid proximity** (0.3 weight): how close to nearest grid point (1.0 = on grid)
- **Strength** (0.4 weight): onset strength normalized to 0.5 (1.0 = strength ≥ 0.5)

## Parameters (Knobs)

| Parameter | Default | What it controls |
|-----------|---------|-----------------|
| `MIN_GRID` | 0.5 | Grid resolution. 1.0=quarter notes, 0.5=eighth, 0.25=sixteenth. Controls how fine markers can snap. |
| `BASE_MIN_STRENGTH` | 0.15 | Absolute floor for onset strength. Onsets below this are never considered. |
| `TARGET_DENSITY` | 2.0 | When detected onsets/beat exceeds this, auto-raises strength threshold. Handles dense instruments (guitar strumming). |
| `MIN_SECTION` | 1.0 | Minimum section size (beats) before stopping recursion. |
| `HOP` | 128 | Onset detection hop (128 = 2.9ms precision). |
| `SKIP_TRACKS` | {} | Track indices to skip entirely (ambient/synth). |

### Auto-Tuning

When onset density exceeds `TARGET_DENSITY`:
- Compute the strength percentile that would yield ~`TARGET_DENSITY` onsets/beat
- Use that as the effective `MIN_STRENGTH` (floored at `BASE_MIN_STRENGTH`)
- Example: guitar at 5.3 onsets/beat → threshold raised from 0.15 to 0.36 → 1.9/beat

### When to adjust knobs
- **Too many markers**: raise `TARGET_DENSITY` threshold or `BASE_MIN_STRENGTH`
- **Too few markers**: lower `BASE_MIN_STRENGTH` or `TARGET_DENSITY`
- **Markers on wrong grid**: change `MIN_GRID` (e.g. 0.25 for swing/syncopation)
- **Dense instrument over-warped**: lower `TARGET_DENSITY` (e.g. 1.5)
- **Sparse instrument under-warped**: raise `TARGET_DENSITY` (e.g. 3.0)

## Removing Added Markers

```python
for m in sorted(wm, key=lambda x: x['beat_time'], reverse=True):
    if m['beat_time'] != 0.0 and m != wm[-1]:
        try: remove_warp_marker(m['beat_time'])
        except: pass  # shadow markers can't be deleted
```

## Notes

- Ableton 12 uses `WarpMarker(sample_time, beat_time)` constructor (args swapped)
- Remote Script handler at `~/Library/Preferences/Ableton/Live 12.3.6/User Remote Scripts/AbletonMCP/`
- `set_clip_property` for numeric values (end_marker, loop_end) requires float cast — fixed in both server.py and handler
- Clips with sample_time beyond audio file duration are skipped (Ableton coordinate extrapolation)
- Shadow markers (Ableton anchors) can't be deleted — don't try
- The `loop_end` property controls arrangement clip length, not `end_marker`
