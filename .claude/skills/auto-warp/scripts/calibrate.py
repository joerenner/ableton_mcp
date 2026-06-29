"""Calibrate the librosa<->Ableton MP3 decode offset (Δ).

librosa and Ableton decode the same MP3 with a CONSTANT leading offset (MP3
encoder/decoder delay, tens of ms). That offset is the #1 source of "the marker
looks obvious on the image but lands wrong in Ableton". This script measures it.

Procedure:
  1. In Ableton, hand-drag 2+ warp markers onto OBVIOUS, isolated transients
     (sharp drum hits) in one clip. Use unambiguous hits so subjectivity does
     not pollute the calibration.
  2. Run this script with that clip index.
  3. It reads those markers (Ableton coords) and finds the librosa AMPLITUDE
     PEAK near each, then reports Δ = librosa_peak - ableton_marker.
  4. If Δ is consistent across the markers (it should be, to ~1ms), paste that
     value into fine_render.py's DELTA.

The amplitude peak is the reliable matching feature; onset/energy-peak scatter
by ~10ms, the amp peak locks to <1ms. WAV files have Δ=0 (skip this step).

Run from repo root:
  PYTHONPATH=src python scripts/calibrate.py [clip_index=0] [track=0]
"""
import sys, librosa, numpy as np
import scipy.signal as sg
from ableton_mcp.connection import get_connection

CLIP  = int(sys.argv[1]) if len(sys.argv) > 1 else 0
TRACK = int(sys.argv[2]) if len(sys.argv) > 2 else 0
W = 0.060  # +/- search window (s) around each Ableton marker

conn = get_connection(); conn.connect()
info = conn.send_command('get_clip_info', {'track_index':TRACK,'clip_index':CLIP,'arrangement':True})
wm = conn.send_command('get_warp_markers', {'track_index':TRACK,'clip_index':CLIP,'arrangement':True})['warp_markers']
L = info['length']
interior = sorted([(round(m['beat_time'],4), m['sample_time']) for m in wm
                   if m['beat_time']>0.1 and m['beat_time']<L-0.02])
print("Hand-placed markers (beat -> Ableton sample_time):")
for b,s in interior: print(f"  beat {b}: {s:.4f}s")

y, sr = librosa.load(info['file_path'], sr=44100)
deltas = []
print("\nlibrosa amplitude peak near each marker  ->  Δ = librosa - Ableton (ms):")
for b, a_ab in interior:
    i0 = int((a_ab-W)*sr); i1 = int((a_ab+W)*sr)
    t_amp = (i0 + int(np.argmax(np.abs(y[i0:i1]))))/sr
    d = (t_amp - a_ab)*1000
    deltas.append(d)
    print(f"  beat {b}: amp_pk {t_amp:.4f}s   Δ = {d:+.1f} ms")

if deltas:
    arr = np.array(deltas)
    print(f"\nΔ mean = {arr.mean():+.1f} ms   spread = {arr.max()-arr.min():.1f} ms")
    print(f"=> set DELTA = {arr.mean()/1000:.4f} in fine_render.py")
    print("   (good calibration: spread < ~2ms. If larger, your hand markers")
    print("    landed on different features — redo on cleaner transients.)")
conn.disconnect()
