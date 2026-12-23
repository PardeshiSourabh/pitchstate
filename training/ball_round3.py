"""Third round of ball examples, mined from what the current finder said. Usage: ball_round3.py MATCH

Certain: a high score that agrees with a certain neighbour. Hard but true: a weak sighting lying on the straight
line between two certain ones close in time. Counter-examples: anything else it liked while the ball was certainly
somewhere else, such as boots, hands and heads. Everything in between is left out.
"""
import sys, numpy as np, torch
from pitchstate.calib import Calibration
from pitchstate.perceive import region
from pitchstate.source import Source
from training.cache_obs import load
m = sys.argv[1]; S = 448; rng = np.random.default_rng(int(m)); cal = Calibration.load(f"data/cams/{m}.npz"); roi = region(cal); W, H = roi[2] - roi[0], roi[3] - roi[1]; tick, O = load(f"data/obs_{m}_clip.npz"); C = [o["ball"].astype(float) for o in O]; n = len(C); best = np.full((n, 2), np.nan)
cell = {}
for c in C:
    for q in {(int(a // 12), int(b // 12)) for a, b in c[:, :2]}: cell[q] = cell.get(q, 0) + 1
fixed = lambda u: sum(cell.get((int(u[0] // 12) + i, int(u[1] // 12) + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1)) > .12 * n
for i, c in enumerate(C):
    if len(c) and c[0, 2] >= .62 and not fixed(c[0]): best[i] = c[0, :2]
sure = np.isfinite(best[:, 0]); step = 130.0                                            # pixels a ball can cross in a tenth of a second, near side
ok = np.array([sure[i] and any(0 <= j < n and sure[j] and np.hypot(*(best[i] - best[j])) < step * abs(i - j) for j in (i - 2, i - 1, i + 1, i + 2)) for i in range(n)]); best[~ok] = np.nan
rows = []                                                                                # tick index, label, crop centre, kind
for i in range(n):
    if ok[i]:
        if i % 3 == 0: rows.append((i, *best[i], *best[i], 0))
        bad = [c for c in C[i] if c[2] > .12 and np.hypot(*(c[:2] - best[i])) > 70]
        if bad and i % 2 == 0: c = bad[rng.integers(len(bad))]; rows.append((i, *best[i], *c[:2], 2))
        if i % 14 == 0: rows.append((i, *best[i], rng.uniform(roi[0], roi[2]), rng.uniform(roi[1], roi[3]), 1))
    else:
        a = next((j for j in range(i - 1, max(-1, i - 5), -1) if ok[j]), None); b = next((j for j in range(i + 1, min(n, i + 5)) if ok[j]), None)
        if a is None or b is None or not len(C[i]): continue
        p = best[a] + (best[b] - best[a]) * (i - a) / (b - a); d = np.hypot(*(C[i][:, :2] - p).T); k = d.argmin()
        if d[k] < 9 + .12 * np.hypot(*(best[b] - best[a])) and C[i][k, 2] > .1: rows += [(i, *C[i][k, :2], *C[i][k, :2], 0)]
R = np.array(rows, float); R[R[:, 5] != 1, 3:5] += rng.uniform(-90, 90, (int((R[:, 5] != 1).sum()), 2)); org = np.clip(R[:, 3:5] - S / 2 - roi[:2], 0, [W - S, H - S]).astype(int); lab = R[:, 1:3] - roi[:2]; inside = ((lab - org > 4) & (lab - org < S - 4)).all(1); lab[~inside] = np.nan
X = np.lib.format.open_memmap(f"data/ball_{m}_r3.npy", "w+", np.uint8, (len(R), 3, S, S, 3)); want = {}
for r, i in enumerate(R[:, 0].astype(int)): want.setdefault(int(tick[i]), []).append(r)
import cv2
for t in Source(f"data/st2/mot/clips/{m}.mp4", roi):
    if t.n not in want: continue
    for d, (y, uv) in enumerate(t.planes):
        im = cv2.cvtColor(np.concatenate([y.reshape(-1), uv.reshape(-1)]).reshape(-1, W), cv2.COLOR_YUV2BGR_I420)
        for r in want[t.n]: a, b = org[r]; X[r, d] = im[b:b + S, a:a + S]
X.flush(); np.savez(f"data/ball_{m}_r3.npz", org=org, label=lab, frame=tick[R[:, 0].astype(int)], kind=R[:, 5]); print(m, "certain", int(ok.sum()), "of", n, "| rows: ball", int((R[:, 5] == 0).sum()), "of which hard", int((R[:, 5] == 0).sum() - (ok[::3]).sum()), "empty", int((R[:, 5] == 1).sum()), "counter-examples", int((R[:, 5] == 2).sum()), flush=True)
