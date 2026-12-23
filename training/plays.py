"""Turn labelled events into questions: at this moment, what does this player do next, and to whom?

A spell is one player's time on the ball. Questions are asked one second before the ball reaches him (he does
not have it yet), when it reaches him, and every second while he keeps it. The answer is his first play:
  simple   short or medium pass, sideways or back
  forward  short or medium forward pass
  through  forward pass played beyond the receiver, past at least three opponents
  long     long pass
  keep     holds or carries the ball for two more seconds, or carries it 6 m
  finish   shot or cross
  lose     dispossessed, miscontrolled, or a rushed clearance
Set pieces are left out.
"""
import json, sys, glob, numpy as np
PLAYS = ("simple", "forward", "through", "long", "keep", "finish", "lose")
ON = ("passSucceeded", "passFailed", "crossSucceeded", "crossFailed", "shot", "clearance", "possessionLost", "turnoverLost", "ballMissed", "dribbleFailed", "dribbleSucceeded", "dribbleToSpace", "possession", "passReceived", "crossReceived", "intercept", "cutoff", "possessionWon", "turnoverWon")
SET = ("throwIn", "freeKick", "goalKickSucceeded", "goalKickFailed", "cornerKick", "penaltyKick", "kickOff")

def build(m, h):
    z = np.load(f"data/labels/{m}_{h}.npz"); N = json.load(open(f"data/labels/{m}_{h}.json"))["nodes"]; ids = list(z["ids"]); XY = z["xy"]; team = z["team"].astype(int); gk = z["gk"].astype(bool); on = np.isfinite(XY[..., 0])
    att = np.zeros(2); 
    for t in (0, 1): g = np.nanmean(XY[on[:, 0] | True][:, (team == t) & gk, 0]); att[t] = -np.sign(g)
    ev = []
    for e in sorted(N, key=lambda e: e["frame"]):
        ty = set(e["types"])
        if e["player"] in ids and ty & set(ON): ev.append((e["frame"], ids.index(e["player"]), ty, e["rel"]))
    sp = []
    for f, p, ty, rel in ev:
        if sp and sp[-1]["p"] == p and f - sp[-1]["f"][-1] < 25 * 12: sp[-1]["f"].append(f); sp[-1]["ty"].append(ty); sp[-1]["rel"].append(rel)
        else: sp.append(dict(p=p, f=[f], ty=[ty], rel=[rel]))
    Q = []
    for i, s in enumerate(sp):
        p, a, b = s["p"], s["f"][0], s["f"][-1]; last = s["ty"][-1]; al = set().union(*s["ty"])
        if al & set(SET) or not np.isfinite(XY[a, p, 0]) or b >= len(XY): continue
        nxt = sp[i + 1] if i + 1 < len(sp) else None; rec = -1; d = np.zeros(2)
        if last & {"passSucceeded"}:
            if s["rel"][-1] in ids: rec = ids.index(s["rel"][-1])
            elif nxt and team[nxt["p"]] == team[p]: rec = nxt["p"]
        if last & {"shot", "crossSucceeded", "crossFailed"}: out = 5
        elif last & {"passSucceeded", "passFailed"}:
            if any(t.startswith("longPass") for t in last): out = 3
            elif any(t.startswith("forwardPass") for t in last): out = 1
            else: out = 0
            if any(t.startswith("forwardPass") for t in last) and nxt and rec >= 0 and nxt["f"][0] - b < 150:
                e = XY[min(nxt["f"][0], len(XY) - 1), rec]; r0 = XY[b, rec]; o = XY[b][team != team[p]]; A = att[team[p]]; by = np.sum((o[:, 0] * A > XY[b, p, 0] * A) & (o[:, 0] * A < e[0] * A)); ahead = (e[0] - r0[0]) * A
                if by >= 3 and ahead > 4: out = 2
        elif last & {"possessionLost", "turnoverLost", "ballMissed", "dribbleFailed", "clearance"}: out = 6
        else: continue
        prev = sp[i - 1] if i else None; times = [(a, 1)]
        if a - 25 > (prev["f"][-1] - 1 if prev and prev["f"][-1] < a - 25 else -1) or True: times.append((a - 25, 0))
        times += [(f, 2) for f in range(a + 25, b - 5, 25)]
        for f, kind in times:
            if f < 5: continue
            t0 = max(f, a); left = (b - t0) / 25; run = np.linalg.norm(XY[b, p] - XY[t0, p]); o = out
            if left > 2.0 or run > 6: o = 4
            Q.append((f, p, o, rec if o not in (4, 5, 6) else -1, int(b - t0 <= 20 and o != 4), kind, i, int(bool(last & {"passFailed", "crossFailed"}))))
    return np.array(Q), att
if __name__ == "__main__":
    T = []
    for f in sorted(glob.glob("data/labels/*_[12].json")):
        m, h = f.split("/")[-1][:-5].split("_"); Q, att = build(m, h); np.savez(f"data/plays_{m}_{h}.npz", q=Q, att=att); T.append(Q)
    T = np.concatenate(T); print("questions", len(T), "by kind (before, arrival, while keeping)", np.bincount(T[:, 5]))
    for k in (0, 1, 2): c = np.bincount(T[T[:, 5] == k, 2], minlength=7); print(k, {p: f"{x / c.sum():.1%}" for p, x in zip(PLAYS, c)}, "one-touch", f"{T[T[:, 5] == k, 4].mean():.0%}", "receiver known", int((T[T[:, 5] == k, 3] >= 0).sum()))
