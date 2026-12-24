"""From a recording to bodies: the same person joined from frame to frame, with left and right settled.

One frame often cannot say which leg is which. Time can. Limbs move smoothly, so two swapped legs show up as a jump, and
two legs that pass each other do not. That ties a stretch of frames together. Which way round the whole stretch is comes
from the moments when the player is seen from the front or behind, where the direction of the body decides it.
Everything here is calculated from the recording, and every side comes with the chance that it is right.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from .pose import OTHER
FPS = 25.0
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
PARTS = dict(torso=((5, 6), (7, 8), (9, 10)), legs=((11, 12), (13, 14), (15, 16)))            # pairs of points, left first
BEND = {5: .03, 7: .05, 9: .08, 11: .03, 13: .05, 15: .09}                                     # how far a point may leave a straight path in one frame, in player heights
WIDE = dict(torso=(.20, .08), legs=(.10, .06))                                                 # width of shoulders and hips in player heights, and its scatter
CFG = dict(smooth=.5, face=.35, face_cap=2.6, net=.15, net_cap=2.0)                            # weights: neighbouring frames repeat each other, so each one counts for less

def join(R, start=.45, keep=.15, lost=6, again=30, both=20):
    """R: list of (frame, seen). Tracks as dict(frame, j), where j is the row in that frame. People are followed by the middle of the body: a leg
    stretched for the ball moves the box, not the body. Shirt colour keeps opponents apart, and a track that breaks off is joined to one that starts soon after, close by, in the same shirt.
    Sometimes one person gets two boxes for a few frames, the old track dies on one of them and a new one lives on with the other. Those two are joined as well."""
    live, done = [], []
    for f, o in R:
        B, c, P = o["box"], o["conf"], o["pose"]; use = np.flatnonzero(c > keep); H = np.maximum(B[:, 3] - B[:, 1], 1); C = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 1] + .36 * H]; m = P[:, [5, 6, 11, 12], :2].mean(1); C = np.where(np.isfinite(m) & (np.linalg.norm(m - C, axis=1) < .5 * H)[:, None], m, C) if len(C) else C; K = o["colour"][:, :3]
        if len(use):                                        # a box mostly inside a surer one is the same person
            b = B[use]; w = np.clip(np.minimum(b[:, None, 2:], b[None, :, 2:]) - np.maximum(b[:, None, :2], b[None, :, :2]), 0, None).prod(2) / (b[:, 2:] - b[:, :2]).prod(1)[:, None]; use = use[~((w > .8) & (c[use][None] > c[use][:, None])).any(1)]
        got = np.zeros(len(use), bool)
        if live and len(use):
            p = np.array([t["c"] + t["v"] * (f - t["frame"][-1]) for t in live]); h = np.array([t["h"] for t in live]); k = np.array([t["k"] for t in live]); D = np.linalg.norm(p[:, None] - C[use][None], axis=2) / h[:, None] + .5 * np.abs(np.log(H[use][None] / h[:, None])) + .6 * np.clip(np.linalg.norm(k[:, None] - K[use][None], axis=2) - .1, 0, .5)
            for i, j in zip(*linear_sum_assignment(np.minimum(D, 5))):
                if D[i, j] < .45: t, u = live[i], use[j]; t["v"] = .7 * t["v"] + .3 * (C[u] - t["c"]) / (f - t["frame"][-1]); t["c"] = C[u]; t["h"] = .8 * t["h"] + .2 * H[u]; t["k"] = .9 * t["k"] + .1 * K[u]; t["frame"].append(f); t["j"].append(u); t["p"].append(C[u]); t["s"].append(c[u]); got[j] = True
        live += [dict(frame=[f], j=[u], p=[C[u]], s=[c[u]], c=C[u], c0=C[u], v=np.zeros(2), h=H[u], k=K[u].copy()) for u, g in zip(use, got) if not g and c[u] > start]
        done += [t for t in live if f - t["frame"][-1] > lost]; live = [t for t in live if f - t["frame"][-1] <= lost]
    T = sorted((t for t in done + live if len(t["frame"]) >= 4), key=lambda t: t["frame"][0]); a, b = [], []
    for i, t in enumerate(T):
        for j, u in enumerate(T):
            g = u["frame"][0] - t["frame"][-1]
            if 0 < g <= again: d = np.linalg.norm(t["c"] + t["v"] * min(g, 8) - u["c0"]) / t["h"]; e = np.linalg.norm(t["k"] - u["k"]); a += [(d / (.5 + .05 * g) + e / .15, i, j)] if d < .5 + .05 * g and e < .15 else []
            elif -both <= g <= 0 and t["frame"][0] < u["frame"][0] and t["frame"][-1] < u["frame"][-1]:        # two boxes in the same frames: one person, if they lie on each other
                q = dict(zip(u["frame"], u["p"])); d = [np.linalg.norm(x - q[f]) / t["h"] for f, x in zip(t["frame"][-both - 1 :], t["p"][-both - 1 :]) if f in q]; e = np.linalg.norm(t["k"] - u["k"]); a += [(np.median(d) / .35 + e / .15, i, j)] if d and np.median(d) < .35 and e < .15 else []
    after, before = {}, {}
    for _, i, j in sorted(a):
        if i not in after and j not in before: after[i] = j; before[j] = i
    out = []
    for i in range(len(T)):
        if i in before: continue
        best = {}                                             # frame: (how sure, row); of two boxes the surer one is kept
        while i is not None: [best.update({f: (x, j)}) for f, j, x in zip(T[i]["frame"], T[i]["j"], T[i]["s"]) if f not in best or x > best[f][0]]; i = after.get(i)
        if len(best) >= 10: f = sorted(best); out.append(dict(frame=np.array(f), j=np.array([best[k][1] for k in f])))
    return out

def gather(R, T, cam):
    """Fill each track with what the recording holds for it, and its movement: v in metres a second, ray from the camera."""
    at = dict(R)
    for t in T:
        o = {k: np.array([at[f][k][j] for f, j in zip(t["frame"], t["j"])]) for k in ("box", "conf", "xy", "pose", "spread", "belief", "facing", "sure", "colour")}; t |= o; n = t["frame"]; F = np.arange(n[0], n[-1] + 1)
        Z = uniform_filter1d(np.stack([np.interp(F, n, o["xy"][:, k].astype(float)) for k in (0, 1)], 1), 9, axis=0, mode="nearest"); m = len(F); a, b = np.maximum(np.arange(m) - 8, 0), np.minimum(np.arange(m) + 8, m - 1); t["v"] = ((Z[b] - Z[a]) / ((b - a) / FPS)[:, None])[n - n[0]]; ray = o["xy"] - cam; t["ray"] = np.arctan2(ray[:, 1], ray[:, 0]); t["h"] = np.maximum(o["box"][:, 3] - o["box"][:, 1], 1)
    return T

def heading(t, movement=True):
    """Direction of the body relative to the line of sight, from the direction network over a third of a second and, for runners, from movement.
    Returns angle (0: facing away from the camera, positive: turned to the right) and how sure, 0 to 1."""
    k = np.minimum(t["sure"], 20) / 20; z = np.stack([np.cos(t["facing"] - t["ray"]), np.sin(t["facing"] - t["ray"])], 1) * k[:, None]; w = np.full(len(k), 1.0)
    if movement: s = np.hypot(*t["v"].T); m = np.clip((s - 2) / 2, 0, 1); a = np.arctan2(t["v"][:, 1], t["v"][:, 0]) - t["ray"]; z = z + np.stack([np.cos(a), np.sin(a)], 1) * m[:, None]; w = w + m
    z, w = gaussian_filter1d(z, 2.5, axis=0, mode="nearest"), gaussian_filter1d(w, 2.5, mode="nearest"); return np.arctan2(z[:, 1], z[:, 0]), np.clip(np.hypot(*z.T) / w, 0, 1)

def _bend(X, S, f, h, scale):
    """Cost of every way to label three frames in a row: X (T, K, 2 sides, 2), S (T, K, 2). Returns (T, 2, 2, 2), zero for the first two."""
    T = len(X); out = np.zeros((T, 2, 2, 2))
    if T < 3: return out
    Y, V = np.stack([X, X[:, :, ::-1]]), np.stack([S, S[:, :, ::-1]]) ** 2; d1, d2 = (f[1:-1] - f[:-2]).astype(float), (f[2:] - f[1:-1]).astype(float); r = d2 / d1; q = r[:, None, None]; g = (scale[None] * h[2:, None] * (d2 * (d1 + d2) / 2)[:, None])[:, :, None] ** 2
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                e = Y[c, 2:] - Y[b, 1:-1] - (Y[b, 1:-1] - Y[a, :-2]) * q[..., None]; s = V[c, 2:] + V[b, 1:-1] * (1 + q) ** 2 + V[a, :-2] * q**2 + g; out[2:, a, b, c] = np.nansum(3 * np.log1p((e**2).sum(-1) / (4 * s)), (1, 2))
    return out

def _posterior(M, U):
    """Chance that each frame's labels are the right way round. M (T, 2, 2, 2): cost of three labels in a row; U (T,): evidence for the labels as they are."""
    T = len(U); lae = lambda x, y: max(x, y) + math.log1p(math.exp(-abs(x - y)))
    if T == 1: return np.array([1 / (1 + math.exp(-U[0]))])
    u = [(x / 2, -x / 2) for x in U.tolist()]; m = (-(M - M.min((1, 2, 3), keepdims=True))).tolist(); A = [[[u[0][b] + u[1][c] for c in (0, 1)] for b in (0, 1)]]
    for t in range(2, T):
        p = A[-1]; q = [[lae(p[0][b] + m[t][0][b][c], p[1][b] + m[t][1][b][c]) + u[t][c] for c in (0, 1)] for b in (0, 1)]; z = max(map(max, q)); A.append([[x - z for x in r] for r in q])
    B = [[0.0, 0.0], [0.0, 0.0]]; P = [0.0] * T
    for t in range(T - 1, 0, -1):
        p = A[t - 1]; s = [lae(p[0][c] + B[0][c], p[1][c] + B[1][c]) for c in (0, 1)]; P[t] = 1 / (1 + math.exp(min(700, max(-700, s[1] - s[0]))))
        if t == 1: s = [lae(p[b][0] + B[b][0], p[b][1] + B[b][1]) for b in (0, 1)]; P[0] = 1 / (1 + math.exp(min(700, max(-700, s[1] - s[0]))))
        else: q = [[lae(m[t][a][b][0] + u[t][0] + B[b][0], m[t][a][b][1] + u[t][1] + B[b][1]) for b in (0, 1)] for a in (0, 1)]; z = max(map(max, q)); B = [[x - z for x in r] for r in q]
    return np.array(P)

def settle(t, movement=True, cfg=CFG):
    """Put left and right the right way round in one track. Adds body (T, 17, 3), side_torso and side_legs (chance each is right), turn and turn_sure."""
    P = t["pose"]; ok = np.isfinite(P[:, 0, 0]); a, q = heading(t, movement); t["turn"], t["turn_sure"] = a, q; body = P.copy(); k = np.flatnonzero(ok)
    for n, pairs in PARTS.items():
        t["side_" + n] = side = np.full(len(P), .5)
        if not len(k): continue
        I = np.array(pairs); X, S = P[k][:, I, :2].astype(float), t["spread"][k][:, I].astype(float); h = t["h"][k]; w, s = WIDE[n]; d = (P[k, I[0, 1], 0] - P[k, I[0, 0], 0]) / h; face = np.clip(2 * d * w * np.cos(a[k]) * q[k] / s**2, -cfg["face_cap"], cfg["face_cap"]); b = t["belief"][k].astype(float); net = np.clip(np.log((b[:, 0] + .02) / (b[:, 1] + .02)), 0, cfg["net_cap"])
        p = _posterior(cfg["smooth"] * _bend(X, S, t["frame"][k], h, np.array([BEND[i] for i in I[:, 0]])), cfg["face"] * face + cfg["net"] * net); side[k] = np.maximum(p, 1 - p); z = k[p < .5]; J = np.r_[I[:, 0], I[:, 1]]; body[z[:, None], J[None]] = P[z[:, None], OTHER[J][None]]
    t["body"] = body; return t
