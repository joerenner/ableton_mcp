"""Place warp markers at the vision-picked ticks.

Reads fine_tasks.json (written by fine_render.py) and picks.json (the vision
agents' chosen ticks), and for each marker moves it to the chosen tick's exact
sample_time. Δ does NOT appear here: a tick at display-offset `off` is Ableton
sample center_sample+off regardless of the decode offset, and fine_render already
stored that absolute sample in each tick. So placement is just remove+re-add.

picks.json format:  {"<clip_index>": [{"beat": <float>, "tick": <int 0-30>}, ...]}

Run from repo root:
  PYTHONPATH=src python scripts/fine_place.py
"""
import os, json
from ableton_mcp.connection import get_connection

FDIR  = os.path.expanduser("~/Desktop/autowarp_fine")
TRACK = 0
tasks = json.load(open(f"{FDIR}/fine_tasks.json"))
picks = json.load(open(f"{FDIR}/picks.json"))

conn = get_connection(); conn.connect()
total = 0
for ci_s, plist in picks.items():
    ci = int(ci_s)
    panels = {round(p['beat'], 3): p for p in tasks[str(ci)]}
    for pk in plist:
        B = round(float(pk['beat']), 3); tick = int(pk['tick'])
        panel = panels.get(B)
        if not panel:
            print(f"clip {ci} beat {B}: no panel"); continue
        tk = next((t for t in panel['ticks'] if t['i'] == tick), None)
        if not tk:
            print(f"clip {ci} beat {B}: tick {tick} missing"); continue
        new_s = tk['sample']
        if abs(new_s - panel['center_sample']) < 1e-6:
            continue  # tick 15 = unchanged
        try:
            conn.send_command('remove_warp_marker', {'track_index':TRACK,'clip_index':ci,'arrangement':True,'beat_time':B})
            conn.send_command('add_warp_marker', {'track_index':TRACK,'clip_index':ci,'arrangement':True,'beat_time':B,'sample_time':new_s})
            total += 1
            print(f"clip {ci} beat {B}: tick {tick} ({tk['ms']:+.0f}ms) -> sample {new_s:.4f}")
        except Exception as e:
            print(f"clip {ci} beat {B}: ERR {e}")
print(f"\nDone: moved {total} markers")
conn.disconnect()
