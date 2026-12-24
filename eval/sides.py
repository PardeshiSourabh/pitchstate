"""Are left and right the right way round? sides.py MATCH FOLDER FIRST LAST   (frames of the first half)
Shoulders are compared with where a player runs, with that movement hidden from the method. That is a rough judge: players also move backwards, and movement towards or away from the camera is the least exact kind.
Of the moments in which the two disagree, some were read by eye, front or back. That is the final judge (data/labels/sides_MATCH.json). Hips are compared with the shoulders."""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from pitchstate.bodies import gather, join, settle
from pitchstate.calib import Calibration
from pitchstate.capture import read
MINUTE, WIDE = 1500, .10                                  # WIDE: shoulders at least this far apart in the picture, in player heights
def one(a):
    m, folder, lo, hi, eye = a; cal = Calibration.load(f"data/cams/lines/{m}.npz"); R = list(read(folder, conf=.1, cal=cal, span=(lo, hi))); T = [settle(t, movement=False) for t in gather(R, join(R), cal.cam)]; runs, order, seen = [], [], []
    for t in T:
        d = lambda P, l, r: (P[:, r, 0] - P[:, l, 0]) / t["h"]; s, raw, hips = d(t["body"], 5, 6), d(t["pose"], 5, 6), d(t["body"], 11, 12); v = np.hypot(*t["v"].T); away = np.cos(np.arctan2(t["v"][:, 1], t["v"][:, 0]) - t["ray"]); k = np.flatnonzero((v > 2.5) & (np.abs(away) > .7) & (np.abs(s) > WIDE) & (t["conf"] > .4))
        runs += [(v[i], np.sign(raw[i]) == np.sign(away[i]), np.sign(s[i]) == np.sign(away[i]), t["side_torso"][i]) for i in k]; k = np.flatnonzero((np.abs(s) > .13) & (t["side_torso"] > .98) & (np.abs(hips) > .05)); order += [(np.sign(s[i]) == np.sign(hips[i]), t["side_legs"][i]) for i in k]
        for q in eye:
            i = np.flatnonzero(t["frame"] == q["frame"])
            if len(i) and np.abs(t["box"][i[0]] - q["box"]).max() < 3: seen.append((q["against_movement"], (s[i[0]] > 0) == (q["view"] == "back"), t["side_torso"][i[0]]))
    return runs, order, seen
if __name__ == "__main__":
    m, folder, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); f = f"data/labels/sides_{m}.json"; E = json.load(open(f))["seen"] if os.path.exists(f) else []
    with Pool(7) as p: O = p.map(one, [(m, folder, a, min(a + MINUTE, hi), [q for q in E if a <= q["frame"] < a + MINUTE]) for a in range(lo, hi, MINUTE)], chunksize=1)
    v, raw, ok, sure = np.array(sum((o[0] for o in O), []), float).T; same, legs = np.array(sum((o[1] for o in O), []), float).T; seen = np.array(sum((o[2] for o in O), []), float).reshape(-1, 3)
    for a, b in ((2.5, 3.5), (3.5, 5), (5, 7), (7, 12)): k = (v >= a) & (v < b); q = k & (sure > .98); print(f"running at {a} to {b} m/s: shoulders right in one frame {raw[k].mean():.1%}, once settled {ok[k].mean():.1%} of {k.sum()}, where it is 98% sure {ok[q].mean():.1%} of {q.sum()}")
    print("hips the same way round as sure shoulders:", ", ".join(f"legs {a:.0%} to {b:.0%} sure: {same[(legs >= a) & (legs <= b)].mean():.1%} of {((legs >= a) & (legs <= b)).sum()}" for a, b in ((.5, .8), (.8, .98), (.98, 1)) if ((legs >= a) & (legs <= b)).any()))
    if len(seen): print("read by eye:", "; ".join(f"{n}: shoulders right in {seen[seen[:, 0] == q, 1].mean():.0%} of {(seen[:, 0] == q).sum()}" for q, n in ((1, "moving the other way"), (0, "moving the way they face")) if (seen[:, 0] == q).any()))
