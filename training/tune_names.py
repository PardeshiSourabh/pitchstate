"""Choose the name-evidence settings by replaying recorded evidence (tuning matches only)."""
import sys, pickle, itertools, numpy as np
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment as lsa
import pitchstate.names as NM
from eval.tracking import *
def record(m):
    log = []; N = NM.Names
    class Log(N):
        def see(s, *a): log.append(("see", s.t0, a)); 
        def learn(s, *a): log.append(("learn", s.t0, a))
        def crowd(s, *a): log.append(("crowd", s.t0, a))
        def assign(s): log.append(("assign", s.t0, ())); s.t0 += 0; return s.map
        t0 = 0
    import pitchstate.track as TR; TR.Names = Log; cal = Calibration.load(f"data/cams/{m}.npz"); G = truth(m, "clip"); tick, O = load(f"data/obs_{m}_clip.npz"); L = lineup(G, int(tick[0] * 2.5)); A = People(cal, L); W = []; J = [p["j"] for p in L]
    for i, o in enumerate(O):
        A.names_.t0 = i; A.step(o); t = G["boxes"][min(int(tick[i] * 2.5), len(G["boxes"]) - 1)]; g = np.flatnonzero(np.isfinite(t[:, 0])); s = np.flatnonzero(A.miss[: A.n] < 5); d = np.linalg.norm(A.X[s][:, None, :2] - t[g][None], axis=2); r, c = lsa(np.minimum(d, 5)); w = np.full(A.n, -1)
        for x, y in zip(r, c):
            if d[x, y] < 1.5 and g[y] in J: w[s[x]] = J.index(g[y])
        W.append(w)
    return m, L, log, np.array(W)
def replay(a):
    (m, L, log, W), cfg = a; N = NM.Names(L); N.cfg = dict(N.cfg, **cfg); R = np.zeros_like(W); M = np.arange(N.n); at = 0
    for k, t, x in log:
        while at < t: R[at] = N.map; at += 1
        getattr(N, k)(*x)
    R[at:] = N.map; ok = (W >= 0) & (W < N.n); same = np.array([L[i]["team"] for i in range(N.n)]); return (R == W)[ok].mean()
if __name__ == "__main__":
    with Pool(6) as p:
        D = p.map(record, sys.argv[1:]); base = {}; print({d[0]: f"never corrected {np.mean((np.arange(d[3].shape[1])[None] == d[3])[d[3] >= 0]):.1%}, defaults {replay((d, {})):.1%}" for d in D}, flush=True)
        for rnd in range(2):
            for k, v in dict(decay=[.98, .99, .995, .998], num=[.06, .12, .25, .5], look=[0, .05, .1, .2, .4], stick=[.3, 1, 2, 4], blend=[0, .5, 1], floor=[-6, -10, -14], lfloor=[-2, -3, -5], learn=[.5, .8, .95]).items():
                s = np.array(p.map(replay, [(d, dict(base, **{k: q})) for q in v for d in D])).reshape(len(v), -1); b = int(s.mean(1).argmax()); base[k] = v[b]; print(rnd, k, {q: f"{x.mean():.1%}" for q, x in zip(v, s)}, "->", v[b], flush=True)
        print(base, [f"{replay((d, base)):.1%}" for d in D])
