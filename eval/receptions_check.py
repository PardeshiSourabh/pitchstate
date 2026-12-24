"""Are receptions found, by the right player and from the right passer? receptions_check.py MATCH FOLDER FIRST LAST   (frames of the first half)
The dataset lists who received each pass and who played it, each to within a few frames. It says nothing about speed, foot or the first touch: those are judged by eye."""
import json, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from eval.touches_check import moments, verdict, who_is_who
from eval.tracking import truth
from pitchstate.bodies import FPS
from pitchstate.calib import Calibration
from pitchstate.spells import stretch
STEP, NEAR = 1500, 10
def passes(m, half=1):
    """(frame sent, sender, frame received, receiver) of every pass that arrived, and interceptions with nobody as the sender."""
    J = json.load(open(f"data/labels/{m}_{half}.json"))["nodes"]; got = [(e["frame"], e["player"], e["types"]) for e in J if {"passReceived", "intercept"} & set(e["types"])]; out = []
    for f, p, k in got: s = [e for e in J if "passSucceeded" in e["types"] and e["rel"] == p and 0 <= f - e["frame"] < 150]; out.append((s[-1]["frame"], s[-1]["player"], f, p) if s and "passReceived" in k else (None, None, f, p))
    return out
def one(a):
    m, folder, lo, hi = a; S, C, T, F, Z = stretch(folder, Calibration.load(f"data/cams/lines/{m}.npz"), lo, hi); G = truth(m, "half"); ids = G["ids"]; M = moments(m); mine = lambda p, f: who_is_who(G, T, f).get(ids.index(p), (-1, 9))[0] if p in ids else -1; found, agree = [], []
    if not T: return found, agree, S
    for f0, p0, f, p in passes(m):
        if not lo + 100 <= f < hi - 100 and not lo <= f < hi: continue
        w = mine(p, f)
        if w < 0: found.append((f, "player not found", None, None)); continue
        near = [s for s in S if abs(s["t"] * FPS - f) <= NEAR]; s = next((s for s in near if s["track"] == w), None); on = s is None and any(s["track"] == w and s["t"] * FPS - NEAR <= f <= (s["t"] + s["held"]) * FPS + NEAR for s in S); r = "right" if s and s["reception"] else "started without a pass" if s else "already on the ball" if on else "somebody else" if near else "nothing"; found.append((f, r, None if s is None or p0 is None or mine(p0, f0) < 0 else s["came_from"] == mine(p0, f0), s))
    for s in S:
        if not s["reception"]: continue
        x = s["t"] * FPS; near = [q for q in M if abs(q[0] - x) <= NEAR]; agree.append((x, verdict(x, s["track"], M, lambda p: mine(p, int(round(x))), NEAR), s["received"], any(q[1] and "receive" in q[2] and mine(q[1], int(round(x))) == s["track"] for q in near)))
    return found, agree, S
def run(m, folder, lo, hi, workers=8):
    with Pool(workers) as p: O = p.map(one, [(m, folder, a, min(a + STEP, hi)) for a in range(lo, hi, STEP)], chunksize=1)
    return [sum((o[i] for o in O), []) for i in range(3)]
if __name__ == "__main__":
    m, folder, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t = time.time(); found, agree, S = run(m, folder, lo, hi); c = Counter(q[1] for q in found); n = len(found) - c["player not found"]; from_ = [q[2] for q in found if q[2] is not None and q[1] == "right"]; known = [a for a in agree if a[1] is not None]
    print(f"{m} {lo} to {hi}: {len(found)} labelled receptions, {c['player not found']} by a player who was not found; of the rest: " + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common() if k != "player not found"))
    print(f"came from the labelled passer: {np.mean(from_):.0%} of {len(from_)}"); print(f"{len(agree)} receptions found; the player was on the ball according to the labels in {np.mean([a[1] for a in known]):.0%} of {len(known)}; by the chance they were given: " + ", ".join(f"{a:.0%} to {b:.0%}: {np.mean([k[1] for k in known if a <= k[2] < b]):.0%} of {sum(a <= k[2] < b for k in known)}" for a, b in ((0, .4), (.4, .6), (.6, .8), (.8, .9), (.9, 1.01)) if any(a <= k[2] < b for k in known)) + f" | {time.time() - t:.0f} s")
