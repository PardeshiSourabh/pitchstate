"""Inputs for the next-play model: 22 players and the ball as seen by one player, attack always to the right.

Everything comes from the state 0.6 s before the question, because the live system answers 0.6 s late: nothing
after the question's moment can leak in.
"""
import numpy as np
from .state import arrival, wrap, CAL
SHIFT = 15                                            # video frames (0.6 s)
BASE = ["x", "y", "vx", "vy", "dx", "dy", "dist", "dvx", "dvy", "mate", "opp", "self", "gk", "toball"]
SPACE = ["press_t", "press_n", "open", "margin", "space", "my_arrival", "ball_arrival"]
BODY = ["face_known", "face_x", "face_y", "face_to_ball", "in_his_view", "sees_him", "press_x", "press_y"]
NAMES = BASE + SPACE + BODY

def tokens(P, V, team, gk, ball, bv, q, att, ang=None, fc=None):
    """One question. P, V in metres; q = index of the player asked about. Returns (22 players max, features) and globals."""
    ok = np.isfinite(P[:, 0]); k = np.flatnonzero(ok); q = int(np.flatnonzero(k == q)[0]); P, V, tm, gk = P[k], np.nan_to_num(V[k]), team[k], gk[k]; A = att[tm[q]]; R = np.array([A, A]); P, V, b, bv = P * R, V * R, ball * R, np.nan_to_num(bv) * R
    n = len(P); d = P - P[q]; L = np.linalg.norm(d, axis=1); mate = tm == tm[q]; opp = ~mate; X = np.zeros((n, len(NAMES)), np.float32); tb = np.linalg.norm(P - b, axis=1)
    X[:, :14] = np.c_[P / 50, V / 6, d / 30, L / 30, (V - V[q]) / 6, mate, opp, np.arange(n) == q, gk, tb / 30]
    T = arrival(P, V, P); To = np.where(tm[:, None] != tm[None], T, 9.0); pt = To.min(0).clip(0, 9); pk = To.argmin(0); o = np.flatnonzero(opp); s = np.clip(9 + .3 * L, 10, 20); u = np.linspace(.12, 1, 9)
    if len(o): pts = P[q] + u[:, None, None] * d[None]; t = arrival(P[o], V[o], pts.reshape(-1, 2)).reshape(len(o), 9, n); m = (t - u[:, None] * (L / s)[None]).min((0, 1)).clip(-2, 3); sp = np.linalg.norm(P[o][:, None] - P[None], axis=-1).min(0)
    else: m, sp = np.full(n, 3.0), np.full(n, 30.0)
    X[:, 14:21] = np.c_[pt / 2, (To < 1.5).sum(0) / 3, 1 / (1 + np.exp(-(CAL["lane"][0] + CAL["lane"][1] * m))), m / 2, sp / 10, T[q] / 4, arrival(P, V, b[None])[:, 0] / 4]
    if ang is not None:
        a = ang[k] + (0 if A > 0 else np.pi); f = np.nan_to_num(fc[k]) * np.isfinite(a); a = np.nan_to_num(a); F = np.c_[np.cos(a), np.sin(a)]; un = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6); tob = un(b - P); pr = un(P[pk] - P); c, sn = np.cos(a), np.sin(a)
        X[:, 21:] = np.c_[f, F * f[:, None], (F * tob).sum(1) * f, (F[q] * un(d)).sum(1) * f[q], (F * un(-d)).sum(1) * f, (pr[:, 0] * c + pr[:, 1] * sn) * f, (-pr[:, 0] * sn + pr[:, 1] * c) * f]
    g = np.r_[b / 50, bv / 15, (b - P[q]) / 30, np.linalg.norm(b - P[q]) / 30, P[q] / 50]; return X, g.astype(np.float32), k

def mirror(X, g):
    """Flip left and right of the pitch."""
    X, g = X.clone(), g.clone(); i = [NAMES.index(n) for n in ("y", "vy", "dy", "dvy", "face_y", "press_y")]; X[..., i] *= -1; g[..., [1, 3, 5, 8]] *= -1; return X, g
