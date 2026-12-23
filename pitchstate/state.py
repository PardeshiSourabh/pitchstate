"""From positions to the fields public data lacks: pressure and its side, options, control of the ball, events.

Every value carries how it was obtained: measured (seen in the picture now), estimated (inferred), unknown.
"""
from __future__ import annotations
from collections import deque
import json
from pathlib import Path
import numpy as np

DT = 0.1
MEASURED, ESTIMATED, UNKNOWN = "measured", "estimated", "unknown"
SIDES = ("front", "left", "right", "behind")
CAL = dict(lane=[2.0, 2.2], facing=[[0, .3], [10, .7], [25, .9], [40, .97]], reaction=.25, top=7.0)
_p = Path(__file__).with_name("calibration.json")
if _p.exists(): CAL.update(json.loads(_p.read_text()))
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def facing(face):
    """Angle and the chance that it is within 30 degrees of the truth (table fitted on matches not used for training)."""
    k = np.hypot(*face.T); t = np.array(CAL["facing"]); return np.arctan2(face[:, 1], face[:, 0]), np.interp(k, t[:, 0], t[:, 1]) * (k > 0)

def arrival(P, V, target, reach=.8):
    """Seconds each player needs to reach each target: keep going for a reaction time, then run at top speed. (players, targets)"""
    r = CAL["reaction"]; q = P + V * r; return r + np.maximum(0, np.linalg.norm(target[None] - q[:, None], axis=-1) - reach) / CAL["top"]

def pressure(P, V, team, ang):
    """For each player: soonest opponent, seconds to arrive, direction it comes from relative to the body, how many within 1.5 s."""
    n = len(P); T = arrival(P, V, P).T; T[team[:, None] == team[None]] = np.inf      # row: player under pressure, column: opponent
    if n == 0 or np.isinf(T).all(): return np.full(n, -1), np.full(n, 9.0), np.zeros(n), np.zeros(n, int), T
    k = T.argmin(1); d = P[k] - P; rel = wrap(np.arctan2(d[:, 1], d[:, 0]) - ang); return k, T[np.arange(n), k].clip(0, 9), rel, (T < 1.5).sum(1), T

def side(rel):
    """Pitch y points at the camera, so a positive turn is to the player's right."""
    a = np.degrees(rel); return np.where(np.abs(a) <= 45, 0, np.where(np.abs(a) >= 135, 3, np.where(a > 0, 2, 1)))

def lanes(P, V, team, src):
    """Can the ball get from player src to each other player? Margin: seconds by which the ball beats the best-placed opponent."""
    D = P - P[src]; L = np.linalg.norm(D, axis=1); s = np.clip(9 + .3 * L, 10, 20); u = np.linspace(.12, 1, 9); pts = P[src] + u[:, None, None] * D[None]; opp = np.flatnonzero(team != team[src])
    if not len(opp): return L, np.full(len(P), 5.0), np.ones(len(P)), np.full(len(P), 30.0)
    t = arrival(P[opp], V[opp], pts.reshape(-1, 2)).reshape(len(opp), len(u), len(P)); m = (t - u[:, None] * (L / s)[None]).min((0, 1)); a, b = CAL["lane"]
    return L, m, 1 / (1 + np.exp(-(a + b * np.clip(m, -2, 2)))), np.linalg.norm(P[opp][:, None] - P[None], axis=-1).min(0)

def direction(d, attack):
    """forward / sideways / back, by angle from the direction of attack."""
    a = np.degrees(np.abs(np.arctan2(d[..., 1], d[..., 0] * attack))); return np.where(a < 60, 0, np.where(a > 120, 2, 1))

EV = ("bias", "seen", "length", "seconds", "speed", "touch", "air", "since_out", "edge", "complete", "crowd", "gap")
def event_features(e):
    return [1.0, e["seen"], min(e["length"], 50) / 20, min(e["seconds"], 5) / 2, min(e["length"] / max(e["seconds"], .1), 30) / 15, min(e["touch"], 3) / 2, e["high_conf"], min(e["since_out"], 30) / 15, float(e["edge"] < 2.5), float(e["complete"]), min(e["crowd"], 4) / 2, float(e["length"] < 4)]

class Control:
    """Who has the ball, and what happened: passes, long balls, headers, shots, dribbles, tackles, losses, ball out."""
    def __init__(self, attack): self.attack = attack; self.cur = None; self.last = None; self.h = deque(maxlen=40); self.events = []; self.quiet = 0; self.out = False; self.pend = None; self.t_out = -999; self.crowd = 0

    def step(self, n, ids, P, V, team, box, ball):
        ev = []; b = ball["xy"]; self.crowd = int((np.linalg.norm(P - b, axis=1) < 2.5).sum()) if len(P) and np.isfinite(b).all() else 0; ok = np.isfinite(b).all(); self.h.append((n, b.copy(), ball["z"], ball["air"], ball["sure"])); who, conf = None, 0.0
        if ok and len(P):
            d = np.linalg.norm(P - b, axis=1); z = np.nan_to_num(ball["z"]); hd = np.zeros(len(P))
            # near his feet in the picture also counts: the ball may be off the ground
            if np.isfinite(ball["uv"]).all():
                h = np.maximum(box[:, 3] - box[:, 1], 1e-3); cx = (box[:, 0] + box[:, 2]) / 2; dx = np.abs(ball["uv"][0] - cx) / h; dy = (box[:, 3] - ball["uv"][1]) / h; inb = (h > 5) & (dx < .45) & (dy > -.2) & (dy < 1.25); hd = np.where(inb & (dy > .72), dy, 0); d = np.where(inb & (np.abs(d) < 6), np.minimum(d, .5 + dx), d)
            k = int(np.argmin(d)); v = ball["v"]; sp = np.hypot(*v) if np.isfinite(v).all() else 0; pv = self.h[-3][1] if len(self.h) > 3 else b; rel = np.hypot(*(np.nan_to_num(v) - V[k])); near = d[k] < 1.35 and z < 2.4
            if near and (rel < 7 or self._kink()): who = ids[k]; conf = float(np.exp(-d[k] / 2) * (.9 if ball["sure"] else .5)); info = dict(id=ids[k], team=int(team[k]), xy=P[k].copy(), head=bool(hd[k] > 0), n=n)
        if who is not None:
            c = self.cur
            if c is None or c["id"] != who:
                if self.pend and self.pend["id"] == who: self.pend["c"] += 1
                else: self.pend = dict(id=who, c=1, info=info, bxy=b.copy())
                if self.pend["c"] >= 2 or (self.pend["info"]["head"]) or c is None or n - c["end"] > 4:
                    if c is not None: ev += self._transfer(c, self.pend["info"], self.pend["info"]["n"], self.pend["bxy"])
                    i = self.pend["info"]; self.cur = dict(id=who, team=i["team"], start=i["n"], end=n, a=i["xy"], b=i["xy"], b0=self.pend["bxy"], b1=b.copy(), head=i["head"]); self.pend = None
            else: c["end"] = n; c["b"] = info["xy"]; c["b1"] = b.copy(); c["head"] &= info["head"]; self.pend = None
        if ok and ball["seen"] and (abs(b[0]) > 53.2 or abs(b[1]) > 34.8) and np.nan_to_num(ball["z"]) < 1.0:
            if not self.out and self.cur is not None and self.cur.get("live", True): ev += self._transfer(self.cur, None, n, b); ev.append(dict(kind="ball out", tick=n, id=None, team=None, x=float(b[0]), y=float(b[1]), conf=.7)); self.cur = None
            self.out = True; self.t_out = n
        elif ok and abs(b[0]) < 52 and abs(b[1]) < 33.5: self.out = False
        rate = CAL.get("event_rate", {})                      # how often each kind was right on the training matches
        for e in ev:
            if e["kind"] in rate: e["conf"] = rate[e["kind"]] * (min(1.0, e["conf"] / .5) if e["kind"] == "loss" else 1)
        self.events += ev; return who, conf, ev

    def _kink(self):
        h = [q for q in self.h if np.isfinite(q[1]).all()][-5:]
        if len(h) < 5: return False
        a = (h[2][1] - h[0][1]) / DT / max(h[2][0] - h[0][0], 1); b = (h[4][1] - h[2][1]) / DT / max(h[4][0] - h[2][0], 1); return np.hypot(*(b - a)) > 5

    def _transfer(self, c, to, n, bxy):
        out = []; dur = (c["end"] - c["start"]) * DT; att = self.attack[c["team"]]; run = np.linalg.norm(c["b"] - c["a"])
        base = dict(tick=c["end"], id=c["id"], team=c["team"], x=float(c["b"][0]), y=float(c["b"][1]))
        if dur >= 1.0 and run > 5: out.append(dict(base, kind="dribble", tick=c["start"], length=float(run), seconds=float(dur), conf=.8))
        fl = [q for q in self.h if c["end"] < q[0] <= n]; air = [q[3] for q in fl if np.isfinite(q[3])]; high = float(np.mean(air)) if air else 0.0; d = bxy - c["b1"]; L = float(np.hypot(*d)); t = max(1, n - c["end"]) * DT; seen = np.mean([q[4] for q in fl]) if fl else 0
        g = np.array([52.5 * att, 0]) - c["b1"]; aim = c["b1"][1] + d[1] * (g[0] / d[0]) if d[0] * att > 1 else 99
        kind = None
        if abs(aim) < 5.5 and np.hypot(*g) < 32 and L / t > 11 and (to is None or to["team"] != c["team"]): kind = "shot"
        elif to is None: kind = "pass" if L > 3 else None
        elif to["team"] == c["team"]: kind = "pass" if L > 1.5 or t > .3 else None
        elif L < 3 and t < .9: kind = "tackle"; out.append(dict(kind="tackle", tick=to["n"], id=to["id"], team=to["team"], x=float(to["xy"][0]), y=float(to["xy"][1]), conf=.5)); out.append(dict(base, kind="loss", conf=.6)); return out
        else: kind = "pass"
        if kind:
            e = dict(base, kind=kind, to=to["id"] if to and to["team"] == c["team"] else None, taken_by=to["id"] if to else None, complete=bool(to and to["team"] == c["team"]), arrive=n, length=L, seconds=t, high=high > .5, high_conf=high, long=L > 30, one_touch=dur <= .5, header=c["head"], way=("forward", "sideways", "back")[int(direction(d, att))], conf=.5, seen=float(seen), touch=dur, since_out=(c["end"] - self.t_out) * DT, edge=float(min(52.5 - abs(c["b"][0]), 34 - abs(c["b"][1]))), crowd=self.crowd); w = CAL.get("pass_real"); e["conf"] = float(1 / (1 + np.exp(-np.dot(w, event_features(e))))) if w else float(np.clip(.45 + .5 * seen, 0, 1)); out.append(e)
            if not e["complete"] and kind == "pass" and to is not None: out.append(dict(base, kind="loss", tick=n, conf=e["conf"]))
        return out
