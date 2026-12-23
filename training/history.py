"""Facts known before a decision, taken from the labels. For showing to a person, not for the model."""
import json, re
import numpy as np
SHIFT = 0        # a person judging the moment may know everything up to it
FPS = 25
ROLES = ("GK", "CB", "SB", "DM", "CM", "SM", "OM", "FW", "?")
def meta(m):
    x = open(f"data/st2/raw/{m}/{m}_tracker_box_metadata.xml").read(); when = re.search(r'matchDatetime="([^"]+)"', x).group(1); return when, {a: b for a, b in re.findall(r'<player id="(\d+)"[^>]*? position="([^"]*)"', x)}, dict(re.findall(r'<player id="(\d+)"[^>]*? teamId="(\d+)"', x))
def way(t):
    s = " ".join(t); return 3 if "longPass" in s else 1 if "forwardPass" in s else 0 if ("sidewaysPass" in s or "backwardPass" in s) else 5 if ("shot" in s or "cross" in s) else 6 if any(k in s for k in ("Lost", "ballMissed", "dribbleFailed", "clearance")) else -1
class Match:
    def __init__(s, m):
        s.m = m; s.when, s.role, s.tid = meta(m); s.H = {h: np.load(f"data/labels/{m}_{h}.npz") for h in (1, 2)}; s.ids = {h: [str(i) for i in s.H[h]["ids"]] for h in (1, 2)}; s.team = {i: int(t) for h in (1, 2) for i, t in zip(s.ids[h], s.H[h]["team"])}; s.off = {1: 0, 2: len(s.H[1]["xy"])}; ev = []
        for h in (1, 2):
            for e in json.load(open(f"data/labels/{m}_{h}.json"))["nodes"]:
                p = str(e["player"])
                if p in s.team: ev.append((s.off[h] + e["frame"], p, s.team[p], set(e["types"]), str(e.get("rel") or ""), h, e["frame"]))
        ev.sort(key=lambda e: e[0]); s.ev = ev; s.t = np.array([e[0] for e in ev]); s.load = {}; base = {}
        for h in (1, 2):                                        # running load, once a second
            xy = s.H[h]["xy"][::FPS]; d = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=2); d = np.where(np.isfinite(d) & (d < 11), d, 0)
            for j, i in enumerate(s.ids[h]): s.load[h, i] = (base.get(i, 0) + np.cumsum(d[:, j]), np.cumsum(np.where(d[:, j] > 5.5, d[:, j], 0)))
            for i in s.ids[h]: base[i] = s.load[h, i][0][-1]
GROUPS = {"the attack so far": [], "the player so far today": [], "score and clock": [], "running load": [], "role": [], "earlier matches": []}
def context(M, h, f, p, past, half_att):
    """Everything known about player p at frame f - SHIFT."""
    c = f - SHIFT; T = M.off[h] + c; n = int(np.searchsorted(M.t, T)); E = M.ev[:n]; me = M.team[p]; P = lambda e: bool(e[3] & {"passSucceeded", "passFailed"}); out = {}
    k = n - 1; seq = []                                         # the attack: back to the last touch by the other team or a pause of 12 s
    while k >= 0 and E[k][5] == h and E[k][2] == me and (not seq or seq[-1][0] - E[k][0] < 300): seq.append(E[k]); k -= 1
    ps = [e for e in seq if P(e)]; last = ps[0] if ps else None; xy = M.H[h]["xy"]; at = lambda e: xy[min(e[6], len(xy) - 1), M.ids[h].index(e[1])] * half_att[me] if e[1] in M.ids[h] else np.full(2, np.nan); first = seq[-1] if seq else None; won = E[k][3] if k >= 0 else set()
    g = at(last) if last else np.full(2, np.nan); g0 = at(first) if first else np.full(2, np.nan); past10 = sum(P(e) and e[2] == me and T - e[0] < 250 for e in E[-14:])
    out["the attack so far"] = [len(ps), (T - first[0]) / FPS if first else 0, *(g - g0), way(last[3]) if last else -1, (T - last[0]) / FPS if last else 60, past10, float(bool(won & {"intercept", "cutoff", "block"})), float(any("throwIn" in e[3] or "freeKick" in e[3] or "cornerKick" in e[3] for e in seq)), len({e[1] for e in seq}), (T - E[-1][0]) / FPS if E else 60, way(ps[1][3]) if len(ps) > 1 else -1]
    mine = [e for e in E if e[1] == p]; w = [way(e[3]) for e in mine]; w = [a for a in w if a >= 0]; pp = [e for e in mine if P(e)]; ok = sum("passSucceeded" in e[3] for e in pp); sh = lambda q: ((np.array(w) == q).sum() + 3 * G[q]) / (len(w) + 3)
    out["the player so far today"] = [len(w), *[sh(q) for q in (0, 1, 3, 5, 6)], (ok + 2.4) / (len(pp) + 3), float("passFailed" in pp[-1][3]) if pp else -1, w[-1] if w else -1, w[-2] if len(w) > 1 else -1, (T - mine[-1][0]) / FPS if mine else 9999, sum(T - e[0] < 7500 for e in pp)]
    goals = [e for e in E if "goal" in e[3]]; gd = sum(1 if e[2] == me else -1 for e in goals); r = [e for e in E if T - e[0] < 7500 and P(e)]
    out["score and clock"] = [gd, T / FPS / 60, (T - goals[-1][0]) / 1500 if goals else 99, h, np.mean([e[2] == me for e in r]) if r else .5]
    D, F = M.load[h, p]; j = min(c // FPS, len(D) - 1); a = max(0, j - 30); b = max(0, j - 300); out["running load"] = [D[j] / 1000, D[j] - D[a], D[j] - D[b], F[j] - F[a], F[j] - F[b]]
    ro = M.role.get(p, "?"); out["role"] = [ROLES.index(ro) if ro in ROLES else len(ROLES) - 1]
    s = past.get(p); out["earlier matches"] = [0 if s is None else s["n"], *[(G[q] if s is None else (s["w"][q] + 5 * G[q]) / (s["n"] + 5)) for q in (0, 1, 3, 5, 6)]]
    pair = {}; back = last[1] if last and last[1] != p else ""
    for e in pp:
        if e[4]: pair[e[4]] = pair.get(e[4], 0) + 1
    lt = {}; tc = {}
    for e in E[-400:]:
        if e[2] == me: lt[e[1]] = e[0]; tc[e[1]] = tc.get(e[1], 0) + 1
    return out, dict(pair=pair, back=back, lt=lt, tc=tc, T=T, mine_last=next((e[4] for e in reversed(pp) if e[4]), ""), season=(s or {}).get("pair", {}))
G = np.array([.33, .30, 0, .12, 0, .07, .10])
