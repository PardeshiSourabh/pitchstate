"""Place each 4-minute clip inside its full match, name each boxed player, and correct the label positions.

The dataset's own positions carry a slow-varying error of 0.5 to 6 m. Boxes in the clip, put through our
calibration, give the correction: a quadratic map from label position to true position, fitted per match.
"""
import sys, json, numpy as np
from scipy.optimize import linear_sum_assignment as lsa
from scipy.spatial.distance import cdist
from pitchstate.calib import Calibration

def boxes(m):
    d = np.genfromtxt(f"data/st2/mot/{m}.txt", delimiter=","); N = int(d[:, 0].max()) + 1
    B = np.full((N, 22, 4), np.nan); B[d[:, 0].astype(int), d[:, 1].astype(int) - 1] = d[:, 2:6]; return B
def quad(p): x, y = p[..., 0] / 50, p[..., 1] / 34; return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y, x * x * y, x * y * y, y**3, x**3], -1)

if __name__ == "__main__":
    m = sys.argv[1]; cal = Calibration.load(f"data/cams/{m}.npz"); B = boxes(m); N = len(B)
    P = cal.to_pitch(np.c_[(B[..., 0] + B[..., 2] / 2).ravel(), (B[..., 1] + B[..., 3]).ravel()]).reshape(N, 22, 2)
    probe = np.arange(50, N - 50, (N - 100) // 9)
    def cost(Z, o, fr):
        c = []
        for f in fr:
            a = Z[f + o]; a = a[np.isfinite(a[:, 0])]; b = P[f][np.isfinite(P[f][:, 0])]
            if len(a) < 15 or len(b) < 10: return 1e9
            k = np.minimum(cdist(a, b), 8); r, s = lsa(k); c.append(k[r, s].mean())
        return np.mean(c)
    best = (1e9,)
    for h in (1, 2):
        Z0 = np.load(f"data/labels/{m}_{h}.npz")["xy"]
        for sy in (1, -1):
            Z = Z0 * [1, sy]; co = sorted((cost(Z, o, probe[[2, 7]]), o) for o in range(0, len(Z) - N, 12))
            for _, o in co[:4]:
                for q in range(max(0, o - 12), min(len(Z) - N, o + 13), 2):
                    c = cost(Z, q, probe)
                    if c < best[0]: best = (c, h, q, sy)
    c, h, o, sy = best; Z = np.load(f"data/labels/{m}_{h}.npz")["xy"][o:o + N] * [1, sy]
    D = np.nan_to_num(np.nanmedian(np.linalg.norm(np.nan_to_num(P[::20, :, None], nan=99) - np.nan_to_num(Z[::20][:, None], nan=-99), axis=-1), 0), nan=99)
    r, s = lsa(np.minimum(D, 50)); L = Z[:, s]; tr = np.zeros(N, bool); tr[(np.arange(N) // 250) % 2 == 0] = True
    ok = np.isfinite(L[..., 0]) & np.isfinite(P[..., 0]) & (np.linalg.norm(P - L, axis=2) < 8); t = ok & tr[:, None]; v = ok & ~tr[:, None]
    A = quad(L[t]); W = np.linalg.solve(A.T @ A + 5 * np.eye(10) * len(A) / 1e4, A.T @ (P[t] - L[t])); fix = L + quad(np.nan_to_num(L)) @ W
    e0, e1 = np.linalg.norm(P - L, axis=2), np.linalg.norm(P - fix, axis=2)
    json.dump(dict(half=int(h), start=int(o), frames=N, y_sign=sy, label_index=[int(x) for x in s], warp=W.tolist()), open(f"data/labels/{m}_clip.json", "w"))
    print(m, f"half {h} frame {o} mirrored {sy == -1} fit cost {c:.2f} | video vs label m: median {np.median(e0[v]):.2f}, after correction {np.median(e1[v]):.2f} (p95 {np.percentile(e1[v], 95):.2f}), checked on separate 10 s blocks", flush=True)
