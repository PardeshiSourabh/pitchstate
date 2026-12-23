"""Positions, identities and ball against the dataset's labels.

Truth for people: the hand-checked boxes in the clip, put through the calibration (clips), or the dataset's own
positions after removing their slow-varying bias (full halves). Both are reported against raw labels too.
"""
import sys, json, numpy as np
from pitchstate.calib import Calibration
from pitchstate.track import People, Ball, LAG
from training.align_clips import boxes, quad
from training.cache_obs import load

def truth(m, what):
    J = json.load(open(f"data/labels/{m}_clip.json")); h, st = (J["half"], J["start"]) if what == "clip" else (1, 0); z = np.load(f"data/labels/{m}_{h}.npz"); XY = z["xy"].copy(); raw = z["xy"][st:]
    fix = XY + np.clip(quad(np.nan_to_num(XY)) @ np.array(J["warp"]), -8, 8) if True else XY
    T = fix[st: st + J["frames"]] if what == "clip" else fix; V = None
    if what == "clip":
        cal = Calibration.load(f"data/cams/{m}.npz"); B = boxes(m); N = len(B); P = cal.to_pitch(np.c_[(B[..., 0] + B[..., 2] / 2).ravel(), (B[..., 1] + B[..., 3]).ravel()]).reshape(N, 22, 2); V = np.full((N, XY.shape[1], 2), np.nan); V[:, J["label_index"]] = P
    b = z["ball"]; b = b + np.clip(quad(b) @ np.array(J["warp"]), -8, 8); bas = [dict(e, frame=e["frame"] - st) for e in json.load(open(f"data/labels/{m}_{h}.json"))["bas"]]
    return dict(z=z, fix=T, boxes=V, raw=raw[:len(T)], ball=b[st: st + len(T)], live=z["live"][st: st + len(T)], bas=[e for e in bas if 0 <= e["frame"] < len(T)], ids=list(z["ids"]))
def lineup(G, frame=3):
    z = G["z"]; src = G["boxes"] if G["boxes"] is not None else G["fix"]; L = []
    for j, i in enumerate(z["ids"]):
        p = src[frame:frame + 60, j]; p = p[np.isfinite(p[:, 0])]
        if len(p): L.append(dict(name=str(i), team=int(z["team"][j]), gk=bool(z["gk"][j]), x=float(p[0, 0]), y=float(p[0, 1]), shirt=int(z["shirt"][j]), j=j))
    return L
def run(m, what, G=None, seconds=None):
    cal = Calibration.load(f"data/cams/{m}.npz"); G = G or truth(m, what); tick, O = load(f"data/obs_{m}_{what}.npz"); L = lineup(G, int(tick[0] * 2.5)); A, B = People(cal, L), Ball(cal); R = []
    for i, o in enumerate(O[: int(seconds * 10) if seconds else None]):
        a, b = A.step(o), B.step(o["ball"])
        if a is not None: R.append((int(tick[i]) - LAG, a, b))
    return G, L, R, A
def score(m, what, seconds=None):
    G, L, R, A = run(m, what, seconds=seconds); J = np.array([p["j"] for p in L]); T = G["boxes"] if G["boxes"] is not None else G["fix"]; E, Er, ok, any_, tm, seen = [], [], [], [], [], []; sw = 0; last = {}
    for n, a, _ in R:
        f = int(round(n * 2.5))
        if f >= len(T): break
        t = T[f]; r = G["raw"][f]; s = a["slot"]; nm = s < len(L)
        for q, x, sn in zip(a["name"][nm], a["x"][nm], a["seen"][nm]):
            j = J[q]
            if not np.isfinite(t[j, 0]): continue
            d = np.linalg.norm(t - x[:2], axis=1); k = int(np.nanargmin(d)); ok.append(d[j] < 3); tm.append(G["z"]["team"][k] == L[q]["team"] or d[j] < 3); seen.append(sn); Er.append(np.linalg.norm(r[j] - x[:2]))
            if d[j] < 3: E.append(d[j])
            alone = np.sort(np.nan_to_num(d, nan=99))[1] > 2.5
            if d[k] < 1.0 and alone:
                if q in last and last[q] != k: sw += 1
                last[q] = k
        P = a["x"][:, :2]; g = t[np.isfinite(t[:, 0])]; any_ += list(np.linalg.norm(g[:, None] - P[None], axis=2).min(1) < 2)
    E = np.array(E); mins = len(R) / 600
    print(m, what, f"{mins:.1f} min | someone tracked within 2 m of each player {np.mean(any_):.1%} | right name {np.mean(ok):.1%}, right team {np.mean(tm):.1%} | position error when named right: median {np.median(E):.2f} m, p95 {np.percentile(E, 95):.2f} | against raw labels median {np.nanmedian(Er):.2f} | lasting name mix-ups per minute {sw / mins:.1f}, names corrected {A.names_.changes}, re-attached {A.rebinds}", flush=True)
    # ball
    ev = [e for e in G["bas"] if e["player"] in G["ids"] and e["label"] in ("PASS", "DRIVE", "HIGH PASS", "CROSS", "SHOT", "FREE KICK")]; by = {n: b for n, _, b in R}; near = []
    for e in ev:
        d = [np.linalg.norm(by[k]["xy"] - G["fix"][int(k * 2.5), G["ids"].index(e["player"])]) for k in range(int(e["frame"] / 2.5) - 8, int(e["frame"] / 2.5) + 5) if k in by and int(k * 2.5) < len(G["fix"])]
        if d: near.append(np.nanmin(np.r_[99, d]))
    lv = [G["live"][min(int(n * 2.5), len(G["live"]) - 1)] for n, _, _ in R]; print("    ball measured in", f"{np.mean([b['sure'] for (_, _, b), l in zip(R, lv) if l]):.0%}, followed in", f"{np.mean([b['seen'] for (_, _, b), l in zip(R, lv) if l]):.0%} of live moments | passes the touching player within 2.5 m at {np.mean(np.array(near) < 2.5):.0%} of {len(near)} touches", flush=True)
    return G, L, R, A
if __name__ == "__main__":
    for m in sys.argv[2:]: score(m, sys.argv[1])
