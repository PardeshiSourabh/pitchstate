"""Follow every person and the ball in pitch metres.

Works online, one tick (0.1 s) at a time, and answers LAG ticks late so that each answer can use a little of
what came after it. Players are named once, from the line-up at kick-off; after that names are carried by
motion, reach and shirt colour. Nothing here looks at labels.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment
from .calib import BALL
from .names import Names

DT, LAG = 0.1, 6
F = np.eye(4); F[0, 2] = F[1, 3] = DT
def _q(a): g = np.array([DT**2 / 2, DT]); q = np.outer(g, g) * a * a; Q = np.zeros((4, 4)); Q[np.ix_([0, 2], [0, 2])] = q; Q[np.ix_([1, 3], [1, 3])] = q; return Q
Q = _q(5.0)

class People:
    MAX = 64
    def __init__(self, cal, lineup):
        """lineup: list of dicts with name, team (0 or 1), gk, x, y at kick-off."""
        self.cal = cal; M = self.MAX; self.names = [p["name"] for p in lineup]; self.n = len(lineup)
        self.X = np.zeros((M, 4)); self.P = np.tile(np.eye(4) * 4.0, (M, 1, 1)); self.on = np.zeros(M, bool); self.miss = np.zeros(M, int); self.hits = np.zeros(M, int); self.uid = np.full(M, -1); self.next = 1000
        self.slow = np.full((M, 6), np.nan); self.fast = np.full((M, 6), np.nan); self.wrong = np.zeros(M, int); self.team = np.full(M, -1); self.gk = np.zeros(M, bool)
        for i, p in enumerate(lineup): self.X[i, :2] = p["x"], p["y"]; self.on[i] = True; self.uid[i] = i; self.team[i] = p["team"]; self.gk[i] = p["gk"]; self.P[i] = np.diag([2.0, 2.0, 1, 1])
        self.kit = None; self.hist = deque(maxlen=LAG + 1); self.t = 0; self.rebinds = 0; self.names_ = Names(lineup); self.mixed = {}

    def _noise(self, box):
        """How far off a foot position could be, in metres, given a few pixels of doubt."""
        u = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]]; a = self.cal.to_pitch(u); h = box[:, 3] - box[:, 1]
        J = np.stack([self.cal.to_pitch(u + [3, 0]) - self.cal.to_pitch(u - [3, 0]), self.cal.to_pitch(u + [0, 3]) - self.cal.to_pitch(u - [0, 3])], -1) / 6
        J = np.nan_to_num(J, nan=.1); s = np.stack([1 + .04 * h, 1.2 + .05 * h], -1); return np.einsum("nij,nj,nkj->nik", J, s**2, J) + np.eye(2) * .08**2

    @staticmethod
    def _dedupe(box, conf):
        o = np.argsort(-conf); keep = []; A = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        for i in o:
            for j in keep:
                w = min(box[i, 2], box[j, 2]) - max(box[i, 0], box[j, 0]); h = min(box[i, 3], box[j, 3]) - max(box[i, 1], box[j, 1])
                if w > 0 and h > 0 and w * h > .8 * min(A[i], A[j]) and abs(box[i, 3] - box[j, 3]) < 5: break
            else: keep.append(i)
        return np.sort(np.array(keep, int))

    def _kits(self):
        a = np.flatnonzero(self.on[: self.n] & np.isfinite(self.slow[: self.n, 0])); k = [np.median(self.slow[[i for i in a if self.team[i] == t and not self.gk[i]]], 0) if any(self.team[i] == t and not self.gk[i] for i in a) else np.full(6, np.nan) for t in (0, 1)]; self.kit = np.array(k)

    def step(self, o):
        self.t += 1; M = self.MAX; on = np.flatnonzero(self.on)
        self.X[on] = self.X[on] @ F.T; self.P[on] = F @ self.P[on] @ F.T + Q
        lost = on[self.miss[on] > 2]; self.X[lost, 2:] *= .85
        k = self._dedupe(o["box"], o["conf"]) if len(o["conf"]) else np.zeros(0, int); box, conf, Z, col = o["box"][k], o["conf"][k], o["xy"][k].astype(float), o["colour"][k]
        det = np.full(M, -1); free = np.ones(len(k), bool)
        if len(k) and len(on):
            R = self._noise(box); d = Z[None] - self.X[on][:, None, :2]; S = self.P[on][:, None, :2, :2] + R[None]; iS = np.linalg.inv(S); m2 = np.einsum("tdi,tdij,tdj->td", d, iS, d); L = np.log(np.linalg.det(S))
            dc = np.nan_to_num(((self.slow[on][:, None] - col[None]) ** 2).mean(-1), nan=.02)
            r = np.hypot(*np.moveaxis(d, -1, 0)); reach = 1.2 + .9 * np.minimum(self.miss[on], 40)[:, None]
            # overlap with other boxes makes colour unreliable
            w = np.minimum(box[:, None, 2], box[None, :, 2]) - np.maximum(box[:, None, 0], box[None, :, 0]); h = np.minimum(box[:, None, 3], box[None, :, 3]) - np.maximum(box[:, None, 1], box[None, :, 1]); ov = np.clip(w, 0, None) * np.clip(h, 0, None) / ((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]))[:, None]; np.fill_diagonal(ov, 0); clean = ov.max(1) < .15
            C = m2 + .5 * L + np.where(clean, 90.0, 25.0)[None] * dc + 4 * (1 - conf)[None] + np.where(on < self.n, 0, 2.0)[:, None]; bad = (m2 > 18) | (r > reach + 1.5); C = np.where(bad, 1e4, C)
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] > 60: continue
                t = on[i]; det[t] = j; free[j] = False; Kg = self.P[t][:, :2] @ np.linalg.inv(self.P[t][:2, :2] + R[j]); self.X[t] += Kg @ (Z[j] - self.X[t, :2]); self.P[t] = (np.eye(4) - Kg @ np.eye(4)[:2]) @ self.P[t]; self.P[t] = (self.P[t] + self.P[t].T) / 2
                sp = np.hypot(*self.X[t, 2:]); self.X[t, 2:] *= min(1, 9.5 / max(sp, 1e-6))
                if clean[j]:
                    a = max(.02, 1 / (self.hits[t] + 1)); self.slow[t] = col[j] if np.isnan(self.slow[t, 0]) else self.slow[t] * (1 - a) + a * col[j]; self.fast[t] = col[j] if np.isnan(self.fast[t, 0]) else self.fast[t] * .75 + .25 * col[j]
        hit = on[det[on] >= 0]; self.miss[on] += 1; self.miss[hit] = 0; self.hits[hit] += 1
        for t in on[(on >= self.n) & (self.miss[on] > np.minimum(self.hits[on] * 2, 12))]: self.on[t] = False
        for j in np.flatnonzero(free & (conf > .45)):
            s = np.flatnonzero(~self.on[self.n :])
            if len(s) == 0: break
            t = s[0] + self.n; self.on[t] = True; self.X[t] = [*Z[j], 0, 0]; self.P[t] = np.diag([.3, .3, 6, 6]); self.miss[t] = 0; self.hits[t] = 1; self.uid[t] = self.next; self.next += 1; self.slow[t] = self.fast[t] = col[j]; det[t] = j; self.team[t] = -1
            for hh in self.hist: hh["on"][t] = False
        if self.t % 20 == 1 or self.kit is None: self._kits()
        self._names()
        if "who" in o and len(k):
            s = np.flatnonzero(det[: self.n] >= 0); s = s[clean[det[s]]] if len(s) and len(on) else s
            if len(s):
                j = k[det[s]]; ray = o["xy"][j] - self.cal.cam; rel = np.abs(np.angle(np.exp(1j * (o["facing"][j] - np.arctan2(ray[:, 1], ray[:, 0]))))); back = (rel < .7) & (o["sure"][j] > 7); self.names_.see(s, o["who"][j], back)
                if self.t % 5 == 0: self.names_.learn(s, o["who"][j], back)
        # teammates bunched together with one hidden: they may come out swapped
        a = np.flatnonzero(self.on[: self.n]); d = np.hypot(*np.moveaxis(self.X[a][:, None, :2] - self.X[a][None, :, :2], -1, 0))
        for i, q in zip(*np.nonzero(np.triu(d < 1.6, 1))):
            u, v = a[i], a[q]
            if self.team[u] == self.team[v] and self.gk[u] == self.gk[v] and (self.miss[u] > 1 or self.miss[v] > 1) and self.t - self.mixed.get((u, v), -99) > 8: self.mixed[u, v] = self.t; self.names_.crowd(u, v)
        if self.t % 5 == 0: self.names_.assign()
        fc = np.zeros((M, 2)); bx = np.full((M, 4), np.nan); cf = np.zeros(M); s = np.flatnonzero(det >= 0); jj = k[det[s]] if len(k) else []
        if len(s): fc[s] = np.c_[np.cos(o["facing"][jj]), np.sin(o["facing"][jj])] * o["sure"][jj][:, None]; bx[s] = o["box"][jj]; cf[s] = o["conf"][jj]
        self.hist.append(dict(X=self.X.copy(), P=self.P.copy(), on=self.on.copy(), seen=det >= 0, face=fc, box=bx, conf=cf, miss=self.miss.copy(), uid=self.uid.copy(), team=self.team.copy(), name=self.names_.map.copy(), sure=self.names_.sure.copy()))
        return self._smooth() if len(self.hist) == LAG + 1 else None

    def _names(self):
        """Repair names: drop a name that now sits on the wrong shirt, and hand lost names to fresh tracks."""
        n = self.n
        if self.kit is None or np.isnan(self.kit).any(): return
        gap = lambda c: np.stack([((c - self.kit[t]) ** 2).mean(-1) for t in (0, 1)], -1)
        out = [t for t in range(n) if self.on[t] and not self.gk[t] and self.miss[t] == 0]
        if out and self.t > 30:
            g = gap(self.fast[out]); own = g[np.arange(len(out)), self.team[out]]; oth = g[np.arange(len(out)), 1 - self.team[out]]; bad = (own > 2.0 * oth) & (own > .008)
            for t, b in zip(out, bad): self.wrong[t] = self.wrong[t] + 1 if b else 0
            for t in out:
                if self.wrong[t] >= 6:
                    s = np.flatnonzero(~self.on[n:]); self.wrong[t] = 0
                    if len(s) == 0: continue
                    q = s[0] + n; self.on[q] = True; self.X[q] = self.X[t]; self.P[q] = self.P[t]; self.slow[q] = self.fast[q] = self.fast[t]; self.hits[q] = 5; self.miss[q] = 0; self.uid[q] = self.next; self.next += 1; self.team[q] = -1
                    self.miss[t] = 5; self.P[t] = np.diag([9., 9, 4, 4]); self.fast[t] = self.slow[t]
        L = [t for t in range(n) if self.on[t] and self.miss[t] >= 3]; A = [t for t in range(n, self.MAX) if self.on[t] and self.hits[t] >= 3 and self.miss[t] == 0]
        if not L or not A: return
        d = np.hypot(*np.moveaxis(self.X[L][:, None, :2] - self.X[A][None, :, :2], -1, 0)); reach = 2.0 + .75 * np.minimum(self.miss[L], 80)[:, None]
        c = np.nan_to_num(((self.slow[L][:, None] - self.fast[A][None]) ** 2).mean(-1), nan=.02); g = gap(self.fast[A]); tm = np.array([self.team[t] for t in L]); gk = np.array([self.gk[t] for t in L])
        okc = np.where(gk[:, None], c < .012, (g[:, :].T[tm] < g[:, :].T[1 - tm] * .7) & (g[:, :].T[tm] < .03)); C = np.where((d < reach) & okc, d / reach + 20 * c, 1e3)
        for i, j in zip(*linear_sum_assignment(C)):
            if C[i, j] < 100: t, q = L[i], A[j]; self.X[t], self.P[t], self.fast[t] = self.X[q], self.P[q], self.fast[q]; self.miss[t] = 0; self.on[q] = False; self.rebinds += 1

    def _smooth(self):
        """Backward pass over the last LAG ticks: position, velocity and acceleration at the oldest one."""
        h = self.hist; a = h[0]["on"].copy()
        for q in h: a &= q["on"] & (q["uid"] == h[0]["uid"])
        X, P = h[-1]["X"].copy(), h[-1]["P"].copy(); V = [X[:, 2:].copy()]
        for q in list(h)[-2::-1]:
            Xp = q["X"] @ F.T; Pp = F @ q["P"] @ F.T + Q; G = q["P"] @ F.T @ np.linalg.inv(Pp); jump = np.hypot(*(X - Xp)[:, :2].T) > 2.5
            Xn = q["X"] + np.einsum("nij,nj->ni", G, X - Xp); Pn = q["P"] + G @ (P - Pp) @ G.transpose(0, 2, 1); X = np.where(jump[:, None], q["X"], Xn); P = np.where(jump[:, None, None], q["P"], Pn); V.append(X[:, 2:].copy())
        o = h[0]; X = np.where(a[:, None], X, o["X"]); acc = (V[-4] - V[-1]) / .3; s = np.flatnonzero(o["on"] & ((np.arange(self.MAX) < self.n) | (self.hits >= 5)))
        f = sum(w * h[i]["face"] for i, w in ((0, 1.0), (1, .7), (2, .4)))
        return dict(slot=s, uid=o["uid"][s], team=o["team"][s], x=X[s], acc=acc[s], std=np.sqrt(np.maximum(P[s][:, 0, 0] + P[s][:, 1, 1], 1e-4)), seen=o["seen"][s], miss=o["miss"][s], face=f[s], box=o["box"][s], name=np.array([h[-1]["name"][i] if i < self.n else -1 for i in s], int), name_sure=np.array([h[-1]["sure"][i] if i < self.n else 0.0 for i in s]))

class Ball:
    """Pick the most believable path through the ball finder's guesses, then ask whether the ball is in the air."""
    SURE = .75      # above this, every sighting checked by eye was the ball
    def __init__(self, cal, gain=1.25, unseen=0.0, bar=.45):
        self.bar = bar; self.cal = cal; self.C = deque(maxlen=LAG + 1); self.S = deque(maxlen=LAG + 1); self.B = deque(maxlen=LAG + 1); self.cell = {}; self.t = 0; self.out = deque(maxlen=26); self.gain, self.un = gain, unseen
    def _static(self, u):
        a, b = int(u[0] // 10), int(u[1] // 10); return sum(self.cell.get((a + i, b + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1))
    def step(self, cand):
        """cand rows: pixel x, y, score, ground x, y. The place on the pitch is worked out again from the pixels, at the height of a ball on the grass. Returns the ball LAG ticks ago, or None at the start."""
        self.t += 1; c = np.c_[cand[:, :3], self.cal.to_pitch(cand[:, :2], BALL)] if len(cand) else np.zeros((0, 5)); c = c[np.isfinite(c).all(1)]; L = np.vstack([[np.nan] * 2 + [0] + [np.nan] * 2, c]).astype(float)
        st = np.array([0] + [self._static(u) for u in L[1:, :2]]); u = self.gain * L[:, 2] - self.bar - .02 * np.clip(st - 25, 0, 60); u[0] = self.un
        for q in {(int(a // 10), int(b // 10)) for a, b in L[1:, :2]}: self.cell[q] = self.cell.get(q, 0) + 1
        if self.t % 10 == 0: self.cell = {a: b * .985 for a, b in self.cell.items() if b > .3}      # forget over about a minute
        if not self.S: self.S.append(u); self.B.append(np.zeros(len(u), int))
        else:
            p = self.C[-1]; pp = np.nan_to_num(self.cal.scale(np.nan_to_num(L[:, 3:5])), nan=20).clip(8, 60); j = np.hypot(L[:, None, 0] - p[None, :, 0], L[:, None, 1] - p[None, :, 1]) / pp[:, None] / DT
            t = np.where(np.isnan(j), -.12, np.where(j < 4, .25, np.where(j < 42, .25 - .012 * (j - 4), -3.0))); t[0, 0] = 0.0
            a = self.S[-1][None] + t; self.B.append(a.argmax(1)); s = u + a.max(1); self.S.append(s - s.max())
        self.C.append(L)
        if len(self.C) < LAG + 1: return None
        i = int(self.S[-1].argmax()); path = [self.C[-1][i]]
        for b, C in zip(list(self.B)[:0:-1], list(self.C)[-2::-1]): i = b[i]; path.append(C[i])
        path = path[::-1]; self.out.append(path[0]); return self._describe(path)

    def _describe(self, future):
        past = list(self.out)[:-1][-7:]; Z = np.array(past + future); t = (np.arange(len(Z)) - len(past)) * DT; ok = np.isfinite(Z[:, 0]); r = dict(uv=future[0][:2], score=float(future[0][2]), seen=bool(np.isfinite(future[0][0])), sure=False, xy=np.full(2, np.nan), v=np.full(2, np.nan), z=np.nan, air=np.nan, err=np.nan)
        # sure: a strong sighting, or a fair one with strong sightings close by in time
        w = Z[max(0, len(past) - 2) : len(past) + 3, 2]; r["sure"] = r["seen"] and (r["score"] >= self.SURE or (r["score"] >= .5 and (w >= self.SURE).sum() >= 2))
        if ok.sum() < 3 or not ok[(t > -.35) & (t < .35)].any(): return r
        A = Z[:, 3:5]; near = ok & (np.abs(t) < .35); r["xy"] = future[0][3:5].copy() if r["seen"] else np.array([np.interp(0, t[ok], A[ok, i]) for i in (0, 1)])
        if near.sum() >= 2: c = np.polyfit(t[near], A[near], 1); r["v"] = c[0]
        # ground roll or free flight? same number of unknowns, so the smaller misfit wins
        H = self.cal.height - BALL; cam = self.cal.cam; best = {}; sg = lambda a: .12 + .006 * np.hypot(*(a - cam).T)
        for lo, hi in ((-.75, .05), (-.4, .4), (-.05, .65)):
            w = ok & (t >= lo) & (t <= hi)
            if w.sum() < 6: continue
            tt, a = t[w], A[w]; s = sg(a); g = np.c_[np.ones_like(tt), tt, tt**2 / 2]; q, *_ = np.linalg.lstsq(g / s[:, None], a / s[:, None], rcond=None); e0 = np.mean(((g @ q - a) / s[:, None]) ** 2) * len(tt) / (len(tt) - 3)
            if e0 < best.get("roll", (1e9,))[0]: best["roll"] = (e0, q)
            R = a - cam; n = len(tt); M = np.zeros((2 * n, 6)); y = np.zeros(2 * n)
            for i in (0, 1): M[i * n : (i + 1) * n, i] = 1; M[i * n : (i + 1) * n, 2 + i] = tt; M[i * n : (i + 1) * n, 4] = R[:, i] / H; M[i * n : (i + 1) * n, 5] = R[:, i] * tt / H; y[i * n : (i + 1) * n] = R[:, i] + R[:, i] * 4.905 * tt**2 / H
            W = np.r_[1 / s, 1 / s]; q, *_ = np.linalg.lstsq(M * W[:, None], y * W, rcond=None); e1 = np.mean(((M @ q - y) * W) ** 2) * n / (n - 3); z = q[4] + q[5] * tt - 4.905 * tt**2
            if z.min() > -.6 and z.max() > .5 and z.max() < 25 and np.hypot(q[2], q[3]) < 38 and e1 < best.get("fly", (1e9,))[0]: best["fly"] = (e1, q)
        if "roll" in best:
            e0 = best["roll"][0]; e1 = best["fly"][0] if "fly" in best else 1e3; r["err"] = min(e0, e1); r["air"] = float(1 / (1 + np.exp(np.clip(-2.2 * (np.log(e0 + .3) - np.log(e1 + .3)) + .6, -30, 30))))
            if r["air"] > .5 and "fly" not in best: r["air"] = np.nan          # fits neither a roll nor a flight: not known
            elif r["air"] > .5: q = best["fly"][1]; r["z"] = float(max(0, q[4])); r["xy"], r["v"] = q[:2] + cam, q[2:4]
            else: r["z"] = 0.0
        return r
