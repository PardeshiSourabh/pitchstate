"""Who is who. Bodies are followed by motion; names are attached to bodies by evidence.

Every clear view of a player adds evidence: the shirt number the network reads, and how much he looks like
the views collected while his name was certain. Inside each team, names go to bodies in the way that fits all
the evidence best. After a crowd, old evidence is discounted, so a mix-up can be undone.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment

class Names:
    cfg = dict(decay=.998, num=.12, look=.20, stick=2.0, blend=.5, floor=-14.0, lfloor=-3.0, learn=.95)
    def __init__(self, lineup):
        n = len(lineup); self.n = n; self.team = np.array([p["team"] for p in lineup]); self.gk = np.array([bool(p["gk"]) for p in lineup]); s = np.array([int(p.get("shirt") or 0) for p in lineup]); self.has = s > 0
        self.tens = np.where(s < 10, 10, (s // 10) % 10); self.units = s % 10; self.tri = s > 99
        self.map = np.arange(n)                       # slot -> name
        self.E = np.zeros((n, n)); self.E[np.arange(n), np.arange(n)] = 8.0
        self.G = np.zeros((n, 2, 128)); self.w = np.zeros((n, 2)); self.sure = np.ones(n); self.changes = 0; self.t = 0
        self.group = [np.flatnonzero((self.team == t) & (self.gk == g)) for t in (0, 1) for g in (False, True)]

    def crowd(self, a, b):
        """Two teammates' bodies may have been swapped: blend their evidence and stop trusting it as much."""
        m = (self.E[a] + self.E[b]) / 2; w = self.cfg["blend"]; self.E[a] = (1 - w) * self.E[a] + w * m; self.E[b] = (1 - w) * self.E[b] + w * m

    def see(self, slots, who, back):
        """who: digit log-chances (21) and signature (128) per body; back: is he facing away from the camera."""
        self.t += 1; c_ = self.cfg; self.E *= c_["decay"]
        if not len(slots): return
        t, u, e = who[:, :11].astype(float), who[:, 11:21].astype(float), who[:, 21:].astype(float); v = back.astype(int)
        num = np.where(self.tri[None], t.max(1, keepdims=True) - 1.5, t[:, self.tens]) + u[:, self.units]; num[:, ~self.has] = np.nan
        for i, s in enumerate(slots):
            g = next(q for q in self.group if s in q)
            if len(g) < 2: continue
            a = np.nan_to_num(num[i, g] - np.nanmax(num[i, g]), nan=-2.0); a = np.maximum(a - np.log(np.exp(a).sum()), -4)
            ok = self.w[g, v[i]] > 8; b = np.zeros(len(g))
            if ok.sum() >= 2: c = self.G[g, v[i]] / np.maximum(np.linalg.norm(self.G[g, v[i]], axis=1, keepdims=True), 1e-6) @ e[i] / .15; c = np.where(ok, c, c[ok].mean()); b = np.maximum(c - c.max() - np.log(np.exp(c - c.max()).sum()), c_["lfloor"])
            self.E[s, g] += c_["num"] * (a - a.mean()) * v[i] + c_["look"] * (b - b.mean())
        self.E -= self.E.max(1, keepdims=True); self.E = np.maximum(self.E, c_["floor"])

    def learn(self, slots, who, back):
        for s, e, v in zip(slots, who[:, 21:].astype(float), back.astype(int)):
            k = self.map[s]
            if self.sure[s] > self.cfg["learn"]: a = max(.004, 1 / (self.w[k, v] + 1)); self.G[k, v] = (1 - a) * self.G[k, v] + a * e; self.w[k, v] += 1

    def assign(self):
        for g in self.group:
            if len(g) < 2: continue
            E = self.E[np.ix_(g, g)].copy(); cur = np.searchsorted(g, self.map[g]); E[np.arange(len(g)), cur] += self.cfg["stick"]; r, c = linear_sum_assignment(-E); new = g[c]; self.changes += int((new != self.map[g]).sum()); self.map[g] = new
            # sureness: how much worse is the best alternative that gives this body another name?
            P = np.exp(self.E[np.ix_(g, g)]); 
            for _ in range(8): P /= P.sum(1, keepdims=True); P /= P.sum(0, keepdims=True)
            self.sure[g] = P[np.arange(len(g)), c]
        return self.map
