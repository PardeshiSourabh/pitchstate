"""From touches to spells on the ball: how it reached a player, what the first touch did with it, who was closing in, and how it left.

A spell is every touch one player makes before somebody else does. Nothing here is given a name such as trap or lay-off.
Each spell holds measurements only, with how sure they are, so that kinds of touch can be found in the data later.
Distances are in metres, speeds in metres a second, times in seconds. Angles are in degrees as the player sees them:
0 is straight ahead, 90 the right-hand side, -90 the left-hand side, 180 behind.
"""
from __future__ import annotations
import numpy as np
from .bodies import FPS, wrap
from .touches import TOP

def teams(T, rounds=30):
    """Two shirts, found from the colours. Adds side to every track: 0 for the darker team, 1 for the lighter, -1 for officials and strangers, and side_known, 0 to 1.
    Goalkeepers wear neither shirt. Whoever else is the last person before a goal line most of the time is one, and belongs to the team that defends that goal."""
    [t.update(keeper=False) for t in T]; K = np.array([np.median(t["colour"], 0) for t in T]).reshape(-1, 6); w = np.array([len(t["frame"]) for t in T], float)
    if len(K) < 4: [t.update(side=-1, side_known=0.0) for t in T]; return T
    Q = np.c_[K[:, :3], .6 * K[:, 3:]]; best = None
    for seed in range(12):
        r = np.random.default_rng(seed); a = r.choice(len(Q), p=w / w.sum()); d = np.linalg.norm(Q - Q[a], axis=1) ** 2 * w; c = np.stack([Q[a], Q[r.choice(len(Q), p=d / d.sum())]])
        for _ in range(rounds): D = np.linalg.norm(Q[:, None] - c[None], axis=2); j = D.argmin(1); m = D.min(1); keep = m < max(.12, np.quantile(m, .75)); c = np.stack([np.average(Q[keep & (j == i)], axis=0, weights=w[keep & (j == i)]) if (keep & (j == i)).any() else c[i] for i in (0, 1)])
        e = (np.minimum(D.min(1), .25) * w).sum() / w.sum(); best = min(best or (9,), (e, seed, c.tolist()))
    c = np.array(best[2]); c = c[np.argsort(c[:, 0])]; D = np.linalg.norm(Q[:, None] - c[None], axis=2); apart = np.linalg.norm(c[0] - c[1])
    for t, d in zip(T, D): i = int(d.argmin()); t["side"] = i if d[i] < .42 * apart else -1; t["side_known"] = float(np.clip((d[1 - i] - d[i]) / apart, 0, 1))
    e = ends(T); f0 = min(t["frame"][0] for t in T); last = np.zeros((max(t["frame"][-1] for t in T) - f0 + 1, 2))
    for t in T: x, y = t["xy"].T; k = (np.abs(x) < 52.6) & (np.abs(y) < 34.2); j = t["frame"][k] - f0; last[j, 0] = np.minimum(last[j, 0], x[k]); last[j, 1] = np.maximum(last[j, 1], x[k])
    for t in T:
        if t["side"] >= 0: continue
        x, y = np.median(t["xy"], 0); right = x > 0
        if 15 < abs(x) < 52.6 and abs(y) < 18 and np.mean(np.abs(t["xy"][:, 0] - last[t["frame"] - f0, int(right)]) < .3) > .7: t.update(side=int(right == (e > 0)), side_known=float(np.clip(abs(e) / 5, 0, .95)), keeper=True)
    return T

def ends(T):
    """How far the lighter team stands to the right of the darker one, on average, in metres. The team on the left defends the left goal, so a positive number means the darker team attacks to the right."""
    x = [np.concatenate([t["xy"][:, 0] for t in T if t["side"] == s] or [np.zeros(0)]) for s in (0, 1)]; return float(x[1].mean() - x[0].mean()) if len(x[0]) and len(x[1]) else 0.0

def where(t, f):
    """A body at a moment: place, speed over the ground, and the direction it faces. Values between frames are blended."""
    F = t["frame"]; i = int(np.clip(np.searchsorted(F, f), 1, len(F) - 1)); a, b = F[i - 1], F[i]; w = float(np.clip((f - a) / max(b - a, 1), 0, 1)); mix = lambda x: x[i - 1] * (1 - w) + x[i] * w; face = t["turn"] + t["ray"]; return mix(t["xy"]), mix(t["v"]), float(np.angle(np.exp(1j * face[i - 1]) * (1 - w) + np.exp(1j * face[i]) * w))

def there(t, f, slack=4): return t["frame"][0] - slack <= f <= t["frame"][-1] + slack

def flight(C, i, t):
    """The ball at time t between change i and the next one. The path is set by the place and speed at both ends."""
    a, b = C[i], C[i + 1]; h = max(b["t"] - a["t"], 1e-3); s = np.clip((t - a["t"]) / h, 0, 1); p0, p1, v0, v1 = a["ball"], b["ball"], a["after"] * h, b["before"] * h; return (2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * v0 + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * v1

def ball_at(C, i, t):
    """The ball at time t, searching on from change i. None where the path breaks off for long."""
    while i < len(C) - 1 and C[i + 1]["t"] < t: i += 1
    return flight(C, i, t) if i < len(C) - 1 and C[i + 1]["t"] - C[i]["t"] < 6 else None

flat = lambda v: float(np.hypot(v[0], v[1]))
odds = lambda c: float(np.log(np.clip(c, .02, .98) / (1 - np.clip(c, .02, .98))))
chance = lambda z: float(1 / (1 + np.exp(-z)))
ang = lambda v: float(np.arctan2(v[1], v[0]))
seen_from = lambda v, face: float(np.degrees(wrap(ang(v) - face)))          # y runs towards the camera, so right is positive

def pressure(T, k, f, reach=5.0):
    """Opponents around body k at frame f: the nearest one's track, distance and place, how fast it was closing in over the last half second, and how many are within reach."""
    t = T[k]; xy = where(t, f)[0]; O = [(np.linalg.norm(where(u, f)[0] - xy), q) for q, u in enumerate(T) if q != k and t["side"] >= 0 and u["side"] == 1 - t["side"] and there(u, f)]
    if not O: return dict(rival=-1, rival_gap=np.nan, rival_closing=np.nan, rivals_near=0), None
    d, q = min(O); u = T[q]; b = f - .5 * FPS; was = np.linalg.norm(where(u, b)[0] - where(t, b)[0]) if there(u, b, 2) and there(t, b, 2) else np.nan; return dict(rival=q, rival_gap=float(d), rival_closing=float((was - d) / .5), rivals_near=int(sum(e < reach for e, _ in O))), where(u, f)[0]

RECEIVED = np.array([-1.4, .98, .58, .92, -1.6])          # fitted on receptions of sixteen minutes that labels can judge, and checked on 33 later ones (training/fit_chances.py)
SENDER = .65          # a touch less likely than this is taken for a player whom the ball only passed closely, if a likelier one came before it
SENT = np.array([-1.25, 1.4, 1.0])          # how sure the passer is: from the chance that the touch which sent the ball was real, and whether the ball was followed all the way. Fitted on 333 labelled passes of one half (training/fit_chances.py)
def signs(s):
    """What says whether the pass really reached this player. A true reception was a likely touch, keeps the ball close, and ends a journey of some length at a pace a ball can keep up."""
    near = np.clip(s["kept_0.5"], .3, 10) if np.isfinite(s["kept_0.5"]) else 2.0; pace = s["travelled"] / max(s["on_its_way"], .04); return np.array([1, odds(s["chance"]), -np.log(near), np.log(np.clip(s["travelled"], 1, 40)), np.clip(pace - 15, 0, 15) / 5], float)
def received(s): return chance(RECEIVED @ signs(s))
def sender(s): return np.array([1, odds(s["sent_chance"]), s["followed"]], float)

def spells(C, T, gap=2.0, least=.35):
    """C: changes of the ball's course in order of time, bounces included. T: bodies, with their teams. Touches less likely than least are left out. Returns one record for each spell on the ball."""
    out = []; B = [i for i, c in enumerate(C) if c["track"] is not None and c["chance"] >= least]; i = 0
    near = lambda a, b: 0 <= a < len(B) and 0 <= b < len(B) and C[B[b]]["t"] - C[B[a]]["t"] < 6
    while i < len(B):
        j = i; k = C[B[i]]["track"]
        while j + 1 < len(B) and C[B[j + 1]]["track"] == k and C[B[j + 1]]["t"] - C[B[j]]["t"] < gap: j += 1
        c, z, t = C[B[i]], C[B[j]], T[k]; h = next((h for h in range(i - 1, -1, -1) if near(h, i) and C[B[h]]["chance"] >= SENDER), i - 1); p = C[B[h]] if near(h, i) else None; q = C[B[j + 1]] if near(j, j + 1) else None; n = C[B[i + 1]] if near(i, i + 1) else None
        if p and flat(c["ball"] - p["ball"]) > TOP * (c["t"] - p["t"]) + 2: p = None      # no ball is that fast, so it did not come from there
        f = c["t"] * FPS; xy, v, face = where(t, f); s = dict(track=k, side=t["side"], t=c["t"], touches=j - i + 1, chance=c["chance"], xy=xy, speed=flat(v), running=v, facing=face, facing_sure=float(t["turn_sure"][c["row"]]), place=c["ball"], contacts=B[i : j + 1])
        # how it came. The ball was followed if it was never lost for long since the last touch, and never changed course without a cause
        s |= dict(followed=bool(p) and p["run"] == c["run"] and all(o["part"] != "nobody" for o in C[B[h] : B[i]])); vin = c["before"]; drops = [o["t"] for o in C[(B[h] if p else B[i]) : B[i]] if o["part"] == "ground"]
        s |= dict(came_from=p["track"] if p else -1, sent=p["t"] if p else np.nan, on_its_way=c["t"] - p["t"] if p else np.nan, travelled=flat(c["ball"] - p["ball"]) if p else np.nan, sent_speed=float(np.linalg.norm(p["after"])) if p else np.nan, in_speed=float(np.linalg.norm(vin)), in_speed_off=float(np.linalg.norm(c["before_off"])), in_flying=c["air"][0], height=float(c["ball"][2]), bounces=len(drops), since_bounce=c["t"] - drops[-1] if drops else np.nan,
                  in_side=seen_from(-vin, face) if flat(vin) > 1 else np.nan, stretch=flat(c["ball"][:2] - xy))
        s["sent_chance"] = p["chance"] if p else 0.0; s |= dict(from_sure=chance(SENT @ sender(s)) if p else 0.0, run_on=np.nan, hurry=np.nan, aside=np.nan)
        if p and s["travelled"] > 1 and s["on_its_way"] > .2 and there(t, p["t"] * FPS, 2):      # what the pass asked of the player. run_on: how fast they were going along the pass when it was sent, away from the passer. hurry: how much faster they had to go to meet it. aside: the same, across the pass
            x0, v0, _ = where(t, p["t"] * FPS); d = c["ball"][:2] - p["ball"][:2]; d = d / np.linalg.norm(d); m = (xy - x0) / s["on_its_way"] - v0; s |= dict(run_on=float(v0 @ d), hurry=float(m @ d), aside=float(m @ [-d[1], d[0]]))
        b = ball_at(C, B[h] if p else max(B[i] - 3, 0), c["t"] - .5) if B[i] and (p is None or p["t"] < c["t"] - .5) else None; s["off_before"] = flat(b[:2] - where(t, f - .5 * FPS)[0]) if b is not None and there(t, f - .5 * FPS, 3) else np.nan; s["arrives"] = bool(s["off_before"] >= 1.5)      # how far from them it still was half a second before. Nearer than that, they had touched it already: such touches come 0.9 s after the labelled reception, the others within 0.1 s of it
        # what the first touch did
        vout = c["after"]; u = min(.5, n["t"] - c["t"]) if n else .5; b = ball_at(C, B[i], c["t"] + u); first = b - c["ball"] if b is not None else np.full(3, np.nan); by, rival = pressure(T, k, f)
        s |= dict(part=c["part"], foot=c["side"], foot_sure=c["side_sure"], out_speed=float(np.linalg.norm(vout)), out_speed_off=float(np.linalg.norm(c["after_off"])), out_flying=c["air"][1], turn=float(np.degrees(wrap(ang(vout) - ang(vin)))) if min(flat(vin), flat(vout)) > 1 else np.nan, first=first[:2], first_time=u, out_side=seen_from(first, face) if flat(first) > .3 else np.nan,
                  touch_length=flat(n["ball"] - c["ball"]) if n else np.nan, next_in=n["t"] - c["t"] if n else np.nan, next_by="" if n is None else "same player" if n["track"] == k else "same team" if T[n["track"]]["side"] == t["side"] >= 0 else "other team" if min(T[n["track"]]["side"], t["side"]) >= 0 else "unknown", next_track=n["track"] if n else -1)
        s |= by | dict(rival_side=seen_from(rival - xy, face) if rival is not None else np.nan, away_from_rival=float(-first[:2] @ (rival - xy) / max(np.linalg.norm(rival - xy), .1)) if rival is not None else np.nan)
        for d in (.5, 1.0): b = ball_at(C, B[i], c["t"] + d); s[f"kept_{d:g}"] = flat(b[:2] - where(t, f + d * FPS)[0]) if b is not None and there(t, f + d * FPS, 3) else np.nan
        # how it left
        s |= dict(held=z["t"] - c["t"], left_to=q["track"] if q else -1, left_foot=z["side"], left_part=z["part"], left_speed=float(np.linalg.norm(z["after"])), left_flying=z["air"][1], left_side=seen_from(z["after"], where(t, z["t"] * FPS)[2]) if flat(z["after"]) > 1 else np.nan)
        s["reception"] = bool(p is not None and p["track"] != k and s["travelled"] > 1.5); s["received"] = received(s) if s["reception"] else 0.0; out.append(s); i = j + 1
    return out

def stretch(folder, cal, a, b, more=100):
    """Everything about the ball between two frames of a recording, read with some play on either side so that nothing is cut at the edges. Returns the spells that begin there, the changes, the bodies, frame numbers and the ball's path."""
    from .capture import read
    from .touches import read_match, spots
    R = list(read(folder, conf=.1, ball=.03, balls=16, everywhere=True, cal=cal, span=(a - more, b + more)))
    if len(R) < 50: return [], [], [], np.zeros(0, int), np.zeros((0, 3))
    T, F, Z, _, C = read_match(spots(R), cal); teams(T); return [s for s in spells(C, T) if a <= s["t"] * FPS < b], C, T, F, Z
