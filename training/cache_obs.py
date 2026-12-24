"""Run the perception stage over a video once and keep what it saw. Usage: cache_obs.py MATCH clip|half"""
import sys, time, numpy as np
from pitchstate.calib import Calibration
from pitchstate.perceive import Perceiver
from pitchstate.recorded import KEYS, load, save
from pitchstate.source import Source
if __name__ == "__main__":
    m, what = sys.argv[1:3]; ball, face = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("data/ball_v4.pt", "data/dir_v4.pt")
    url = f"data/st2/mot/clips/{m}.mp4" if what == "clip" else f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4"
    cal = Calibration.load(f"data/cams/{m}.npz"); P = Perceiver(cal, ball, face, "data/id_v1.pt"); T, O = [], []; t0 = time.time(); print(m, what, "strip", tuple(int(v) for v in P.roi), "tiles", len(P.tiles), "tile px", P.S, flush=True)
    for t in Source(url, P.roi):
        T.append(t.n); O.append(P(t.planes))
        if len(T) % 6000 == 0: print(m, what, len(T), "ticks", round(len(T) / (time.time() - t0), 1), "per second", flush=True)
    save(f"data/obs_{m}_{what}.npz", T, O); print(m, what, "done", len(T), "ticks", round(len(T) / (time.time() - t0), 1), "per second, people per tick", np.mean([len(o["conf"]) for o in O]).round(1), flush=True)
