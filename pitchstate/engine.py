"""One match, tick by tick: observations in, a full state record out (LAG ticks later)."""
from __future__ import annotations
import numpy as np
from .state import CAL, DT, ESTIMATED, MEASURED, UNKNOWN, Control, arrival, direction, facing, lanes, pressure, side, wrap
from .track import LAG, Ball, People

class Engine:
    def __init__(self, cal, lineup, first_tick=0):
        self.lineup = lineup; self.n = len(lineup); self.people, self.ball = People(cal, lineup), Ball(cal); x = [np.mean([p["x"] for p in lineup if p["team"] == t] or [0]) for t in (0, 1)]
        self.attack = (1, -1) if x[0] < x[1] else (-1, 1); self.control = Control(self.attack); self.tick = None; self.gaps = []; self.mean = np.full(self.n, np.nan); self.lastball = None; self.holder = None; self.hold0 = 0

    def step(self, tick, obs):
        """Feed one tick. If ticks were skipped, coast through them and mark the gap."""
        if self.tick is not None and tick > self.tick + 1:
            t0 = self.tick; miss = tick - t0 - 1; self.gaps.append((self.tick + 1, tick - 1)); blank = {k: v[:0] for k, v in obs.items()}
            out = [self._one(t0 + 1 + i, blank) for i in range(min(miss, 3000))]
            if miss > 3000: self.tick = tick - 1
            return [o for o in out + [self._one(tick, obs)] if o]
        return [o for o in [self._one(tick, obs)] if o]

    def _one(self, tick, obs):
        self.tick = tick; a = self.people.step(obs); b = self.ball.step(obs["ball"])
        return None if a is None or b is None else self.describe(tick - LAG, a, b)

    def describe(self, n, a, b):
        k = np.flatnonzero(a["name"] >= 0); nm = a["name"][k]; o = np.argsort(nm); k, nm = k[o], nm[o]; X = a["x"][k]; P, V = X[:, :2], X[:, 2:]; team = np.array([self.lineup[i]["team"] for i in nm]); ang, fc = facing(a["face"][k]); seen, miss = a["seen"][k], a["miss"][k]
        near, t1, rel, cnt, T = pressure(P, V, team, ang)
        box = a["box"][k]; who, cc, ev = self.control.step(n, nm, P, V, team, np.nan_to_num(box, nan=-1e6), b)
        # the ball when it is hidden: with the player who last had it, for a short while
        xy, st, conf = b["xy"].copy(), UNKNOWN, 0.0
        if b["sure"]: st, conf = MEASURED, b["score"]; self.lastball = (n, xy.copy())
        elif np.isfinite(xy).all(): st, conf = ESTIMATED, .5 * b["score"] + .1; self.lastball = (n, xy.copy())
        elif self.control.cur is not None and n - self.control.cur["end"] < 25 and self.control.cur["id"] in nm: i = int(np.flatnonzero(nm == self.control.cur["id"])[0]); xy = P[i] + .5 * np.array([np.cos(ang[i]), np.sin(ang[i])]); st, conf = ESTIMATED, .4
        elif self.lastball and n - self.lastball[0] < 15: xy = self.lastball[1]; st, conf = ESTIMATED, .2
        if who != self.holder: self.holder, self.hold0 = who, n
        q = a["name"] < 0
        return dict(tick=n, id=nm, team=team, P=P, V=V, A=a["acc"][k], std=a["std"][k], seen=seen, miss=miss, name_sure=a["name_sure"][k], ang=ang, face_raw=np.where(seen, np.hypot(*a["face"][k].T), 0.0), face_conf=np.where(seen | (miss < 5), fc, 0.0), press_id=np.where(near >= 0, nm[np.maximum(near, 0)], -1), press_t=t1, press_rel=rel, press_n=cnt, box=box, ball=dict(xy=xy, v=b["v"], z=b["z"], air=b["air"], uv=b["uv"], status=st, conf=conf), has=who, has_conf=cc, hold=(n - self.hold0) * DT if who is not None else 0.0, events=ev, others=a["x"][q][:, :2])

    def options(self, s, name):
        """Every teammate as a passing option for one player."""
        i = int(np.flatnonzero(s["id"] == name)[0]); L, m, p, sp = lanes(s["P"], s["V"], s["team"], i); mate = (s["team"] == s["team"][i]) & (np.arange(len(L)) != i); d = s["P"] - s["P"][i]; way = direction(d, self.attack[s["team"][i]]); rel = np.abs(wrap(np.arctan2(d[:, 1], d[:, 0]) - s["ang"][i]))
        return [dict(id=int(s["id"][j]), length=float(L[j]), open=float(p[j]), margin=float(m[j]), space=float(sp[j]), way=("forward", "sideways", "back")[int(way[j])], in_view=bool(rel[j] < np.pi / 2)) for j in np.flatnonzero(mate)]
