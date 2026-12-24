"""Precompute model inputs. Sources: labels, video (what the live system produced), and labels with the video's body
direction added. The two test matches are left out of `labels` unless `tests` is added.
Usage: play_inputs.py labels [tests] | video [MATCH:clip|half ...]"""
import sys, glob, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment as lsa
from training.align_clips import quad
from pitchstate.features import SHIFT, tokens
MAXP = 24
def match_data(m, h):
    z = np.load(f"data/labels/{m}_{h}.npz"); W = np.array(json.load(open(f"data/labels/{m}_clip.json"))["warp"]); fix = lambda p: p + np.clip(quad(np.nan_to_num(p)) @ W, -8, 8); P = fix(z["xy"]).astype(np.float32); V = (np.gradient(P, axis=0) * 25).astype(np.float32); s = np.hypot(V[..., 0], V[..., 1])[..., None]; V *= np.minimum(1, 9.5 / np.maximum(s, 1e-6)); b = fix(z["ball"]).astype(np.float32); q = np.load(f"data/plays_{m}_{h}.npz")
    return dict(P=P, V=V, team=z["team"].astype(int), gk=z["gk"].astype(bool), ball=b, bv=(np.gradient(b, axis=0) * 25).astype(np.float32), q=q["q"], att=q["att"], live=z["live"])
def holders(Q, n):
    """Who holds the ball at each frame, from the labelled spells."""
    H = np.full(n, -1); first = {}
    for f, p, o, r, ot, kind, i, fl in Q:
        if kind == 1: first[i] = (f, p); H[f] = p
        if kind == 2: a, _ = first.get(i, (f - 25, p)); H[a:f + 5] = p
    return H
def pack(rows, name):
    X = np.zeros((len(rows), MAXP, rows[0][0].shape[1]), np.float32); G = np.stack([r[1] for r in rows]); who = np.full((len(rows), MAXP), -1)
    for i, r in enumerate(rows): n = min(len(r[2]), MAXP); X[i, :n] = r[0][:n]; who[i, :n] = r[2][:n]
    np.savez(name, X=X.astype(np.float16), G=G, who=who, q=np.stack([r[3] for r in rows]), mh=np.array([r[4] for r in rows]))
def from_labels(a):
    m, h = a; D = match_data(m, h); H = holders(D["q"], len(D["P"])); rows = []
    for q in D["q"]:
        f = q[0] - SHIFT
        if f < 0 or not np.isfinite(D["P"][f, q[1], 0]): continue
        b, v = (D["P"][f, H[f]], D["V"][f, H[f]]) if H[f] >= 0 and np.isfinite(D["P"][f, H[f], 0]) else (D["ball"][f], D["bv"][f])
        if np.isfinite(b).all(): rows.append((*tokens(D["P"][f], D["V"][f], D["team"], D["gk"], b, v, q[1], D["att"]), q, (int(m), int(h))))
    pack(rows, f"data/pd_labels_{m}_{h}.npz"); return len(rows)
def from_video(a):
    """Run the live system over the recorded observations and line its players up with the labelled ones."""
    m, what = a; from eval.events import play; from eval.tracking import truth
    G, L, E, S = play(m, what); J = json.load(open(f"data/labels/{m}_clip.json")); h, st = (J["half"], J["start"]) if what == "clip" else (1, 0); D = match_data(m, h); n = len(D["team"]); T = np.array([s["tick"] for s in S]); K = len(S); out = {k: np.full((K, n) + s, np.nan, np.float32) for k, s in dict(P=(2,), V=(2,), ang=(), fc=()).items()}; ball = np.full((K, 2), np.nan, np.float32); bv = ball.copy(); has = np.full(K, -1)
    Tr = G["boxes"] if G["boxes"] is not None else G["fix"]
    for i, s in enumerate(S):
        f = min(int(round(s["tick"] * 2.5)), len(Tr) - 1); t = Tr[f]; g = np.flatnonzero(np.isfinite(t[:, 0])); d = np.linalg.norm(s["P"][:, None] - t[g][None], axis=2) + 2 * (s["team"][:, None] != D["team"][g][None]); r, c = lsa(np.minimum(d, 6))
        for x, y in zip(r, c):
            if d[x, y] < 3: j = g[y]; out["P"][i, j], out["V"][i, j], out["ang"][i, j], out["fc"][i, j] = s["P"][x], s["V"][x], s["ang"][x], s["face_conf"][x]
        ball[i], bv[i] = s["ball"]["xy"], np.nan_to_num(s["ball"]["v"])
    np.savez(f"data/state_{m}_{what}.npz", tick=T, half=h, start=st, ball=ball, bv=bv, **out); H = holders(D["q"], len(D["P"])); A, B = [], []; pos = {t: i for i, t in enumerate(T)}
    for q in D["q"]:
        f = q[0] - SHIFT; i = pos.get(int((f - st) // 2.5))
        if i is None or f < 0 or not np.isfinite(D["P"][f, q[1], 0]): continue
        b, v = (D["P"][f, H[f]], D["V"][f, H[f]]) if H[f] >= 0 and np.isfinite(D["P"][f, H[f], 0]) else (D["ball"][f], D["bv"][f])
        if np.isfinite(b).all() and np.isfinite(out["P"][i, q[1], 0]) and np.isfinite(ball[i]).all():
            A.append((*tokens(D["P"][f], D["V"][f], D["team"], D["gk"], b, v, q[1], D["att"], out["ang"][i], out["fc"][i]), q, (int(m), h))); B.append((*tokens(out["P"][i], out["V"][i], D["team"], D["gk"], ball[i], bv[i], q[1], D["att"], out["ang"][i], out["fc"][i]), q, (int(m), h)))
    pack(A, f"data/pd_labelsface_{m}_{what}.npz"); pack(B, f"data/pd_video_{m}_{what}.npz"); return m, what, len(A), "of", int(((D["q"][:, 0] - st >= 0) & (D["q"][:, 0] - st < len(Tr))).sum())
if __name__ == "__main__":
    if sys.argv[1] == "labels":
        from training.train_play import allowed
        with Pool(5) as p: print(sum(p.imap(from_labels, [tuple(f.split("/")[-1][6:-4].split("_")) for f in allowed(sorted(glob.glob("data/plays_*.npz")), "tests" in sys.argv[2:])])), "questions ready")
    else:
        with Pool(4) as p:
            for r in p.imap_unordered(from_video, [tuple(a.split(":")) for a in sys.argv[2:]]): print(*r, flush=True)
