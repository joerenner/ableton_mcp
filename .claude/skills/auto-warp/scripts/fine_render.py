"""Render dense-tick fine panels for each warp marker, in Ableton coordinates.

For every interior warp marker on a clip, draws a +/-75ms zoom of the audio with
a dense, uniform, numbered tick grid (every 5ms). A vision agent then picks the
tick sitting on the transient attack -> that tick maps to an EXACT sample
position (no ms estimation, no DSP transient detection).

THE KEY FIX: index the librosa array at (s - DELTA) so the image shows the audio
ABLETON actually has at sample_time s. Without this the panel is shifted by the
MP3 decode offset and every pick lands ~Δ off. Calibrate DELTA with calibrate.py.
(The PLACEMENT math is unaffected by Δ — a tick at display-offset `off` is always
Ableton sample s+off — so only rendering needs the shift.)

Run from repo root:
  PYTHONPATH=src python scripts/fine_render.py [clip indices... | empty=clip 0]
  PYTHONPATH=src python scripts/fine_render.py $(seq 0 34)   # all clips
"""
import json, sys, os, librosa, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import scipy.signal as sg
from ableton_mcp.connection import get_connection

FDIR  = os.path.expanduser("~/Desktop/autowarp_fine")
TRACK = 0
WIN   = 0.075    # +/- seconds shown per panel
STEP  = 0.005    # tick spacing (5 ms) -> resolution of the pick
DELTA = 0.0427   # librosa-vs-Ableton MP3 decode offset (from calibrate.py).
                 # t_ableton = t_librosa + DELTA. Use 0.0 for WAV files.
os.makedirs(FDIR, exist_ok=True)

TARGET = [int(x) for x in sys.argv[1:]] or [0]
conn = get_connection(); conn.connect()

_cache = {}
def load_audio(fp):
    if fp not in _cache:
        y, sr = librosa.load(fp, sr=44100)
        b,a = sg.butter(2, 250/(sr/2), 'low'); senv = sg.filtfilt(b,a,np.abs(y))
        _cache[fp] = (y, sr, senv)
    return _cache[fp]

tasks = {}
for ci in TARGET:
    info = conn.send_command('get_clip_info', {'track_index':TRACK,'clip_index':ci,'arrangement':True})
    wm = conn.send_command('get_warp_markers', {'track_index':TRACK,'clip_index':ci,'arrangement':True})['warp_markers']
    L = info['length']
    markers = sorted([(m['beat_time'], m['sample_time']) for m in wm
                      if m['beat_time']>0.1 and m['beat_time']<L-0.02])
    if not markers:
        tasks[ci] = []; continue
    y, sr, senv = load_audio(info['file_path'])

    n = len(markers)
    fig, axs = plt.subplots(1, n, figsize=(4.6*n, 4.2)); axs = np.atleast_1d(axs)
    clip_tasks = []
    for ax, (B, s) in zip(axs, markers):
        i = int((s - DELTA)*sr); w = int(WIN*sr)   # <-- show audio Ableton has at sample s
        seg = y[i-w:i+w]; senv_seg = senv[i-w:i+w]
        t_ms = (np.arange(len(seg))-w)/sr*1000
        ax.plot(t_ms, seg, color='0.78', lw=0.5)                    # raw (sharp attacks)
        ax.plot(t_ms, np.abs(seg), color='0.25', lw=0.7)            # rectified amplitude
        sc = senv_seg / (senv_seg.max()+1e-9) * np.abs(seg).max()
        ax.plot(t_ms, sc, color='tab:orange', lw=1.6, alpha=0.85)   # energy body
        ticks = []; idx = 0; off = -WIN
        while off <= WIN + 1e-9:
            dms = off*1000
            ax.axvline(dms, color='0.65', lw=0.7, alpha=0.7)
            ax.text(dms, 1.015 if idx % 2 == 0 else 1.06, str(idx), color='black',
                    fontsize=6.5, ha='center', transform=ax.get_xaxis_transform())
            ticks.append({'i': idx, 'sample': round(s+off, 6), 'ms': round(dms,1)})
            idx += 1; off += STEP
        ax.axvline(0, color='green', lw=1.6, alpha=0.35)   # current marker (tick 15)
        ax.text(0.015, 0.94, f"beat {B}", transform=ax.transAxes, fontsize=11,
                fontweight='bold', color='tab:blue')
        ax.set_xlabel("ms"); ax.set_xlim(-WIN*1000, WIN*1000); ax.set_yticks([])
        clip_tasks.append({'beat': B, 'center_sample': round(s,6), 'ticks': ticks})
    fig.suptitle(f"clip {ci} — pick the tick at the SHARP ATTACK (start) of the main "
                 f"transient nearest the green line. Ticks every {int(STEP*1000)}ms.", fontsize=10)
    fig.tight_layout(rect=[0,0,1,0.94])
    fig.savefig(f"{FDIR}/clip{ci}_fine.png", dpi=95); plt.close(fig)
    tasks[ci] = clip_tasks
    print(f"clip {ci}: {n} panels")

json.dump(tasks, open(f"{FDIR}/fine_tasks.json","w"))
print("wrote fine_tasks.json ->", FDIR)
conn.disconnect()
