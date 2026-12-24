"""Can a recording stand in for the video, and is the skeleton believable? capture_check.py FOLDER OBS.npz [FIRST LAST]   (frames)
Left and right are judged here in single frames only; eval/sides.py judges them after they are settled over time."""
import sys, numpy as np
from pitchstate.calib import Calibration
from pitchstate.capture import read
cam, span = Calibration.load(f"{sys.argv[1]}/view-0.npz").cam, tuple(map(int, sys.argv[3:5])) or (0, 4500)
from training.cache_obs import load
A = dict(read(sys.argv[1], every=10, span=span)); T, O = load(sys.argv[2]); O = {int(t): o for t, o in zip(T, O) if int(t) in A}; d, n, nb, same = [], 0, 0, 0
for t, o in O.items():
    a = A[t]; m = np.linalg.norm(a["xy"][:, None] - o["xy"][None], axis=2) if len(a["xy"]) else np.full((1, len(o["xy"])), 9); d += list(m.min(0)); same += len(a["conf"]) == len(o["conf"]); n += len(o["ball"]); nb += sum(np.linalg.norm(a["ball"][:, :2] - b[:2], axis=1).min(initial=99) < 3 for b in o["ball"])
d = np.array(d); print(f"{len(O)} live moments: {np.mean(d < .1):.2%} of players come back within 10 cm, same count in {same / len(O):.1%}, ball places {nb / max(n, 1):.1%}")
H, ok, feet, agree, back, sw, tot = [], 0, 0, 0, 0, 0, 0; prev = None
for f, a in read(sys.argv[1], conf=.5, span=span):
    P, h = a["pose"], a["box"][:, 3] - a["box"][:, 1]; k = np.isfinite(P[:, 0, 0]); tot += len(k); ok += k.sum(); feet += (k & (P[:, 15:, 2].min(1) > .3)).sum(); H += list(zip(h, k))
    # facing away from the camera, along the line of sight, puts the left shoulder on the left of the picture; compare with the separate direction network
    s = (P[:, 6, 0] - P[:, 5, 0]) / h; ray = a["xy"] - cam; away = np.cos(a["facing"] - np.arctan2(ray[:, 1], ray[:, 0])); w = k & (np.abs(s) > .12) & (a["sure"] > .8) & (np.abs(away) > .6); agree += (np.sign(s[w]) == np.sign(away[w])).sum(); back += w.sum()
    if prev is not None and len(prev[0]):
        q, r = prev; D = np.linalg.norm(a["box"][:, None, :2] - q[None], axis=2); j = D.argmin(1); g = k & (D.min(1) < 6) & np.isfinite(r[j, 0, 0]); x, y = P[g][:, 11:, :2], r[j[g]][:, 11:, :2]; same_ = np.linalg.norm(x - y, axis=2).sum(1); swap = np.linalg.norm(x - y[:, [1, 0, 3, 2, 5, 4]], axis=2).sum(1); sw += (swap < same_).sum(); H2 = H2 + g.sum() if "H2" in globals() else g.sum()
    prev = (a["box"][:, :2], P)
H = np.array(H); print(f"skeleton found for {ok / tot:.1%} of {tot} players; both feet read for {feet / tot:.1%}"); [print(f"   {lo} to {hi} px tall: {H[(H[:, 0] >= lo) & (H[:, 0] < hi), 1].mean():.1%} of {((H[:, 0] >= lo) & (H[:, 0] < hi)).sum()}") for lo, hi in ((0, 35), (35, 45), (45, 60), (60, 400))]
print(f"front or back agrees with the direction network: {agree / back:.1%} of {back}"); print(f"left and right leg change places between frames: {sw / H2:.1%} of {H2}")
