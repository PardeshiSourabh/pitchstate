"""Will a pass arrive? Asked for each teammate, from what is known 0.6 s before the pass is played.

Every teammate has a chance of being picked and a chance that the ball gets to them. Both are learned together from
labelled passes in open play. Most labels do not say who a failed pass was meant for, so there every teammate stays
possible, each as much as they were likely to be picked. How well it works, and what is not known yet: docs/ideas/score-every-option.md.

Each match is judged by what was learned from the other seven. The two test matches are refused.
"""
import numpy as np, torch
from scipy.optimize import minimize_scalar
from pitchstate.features import SHIFT
from pitchstate.state import arrival
from pitchstate.touches import TOP
from training.history import FPS
from training.train_play import TE
MATCHES = (117092, 118575, 118576, 118577, 118578, 128058, 117093, 132877); N = 10              # N: teammates a passer can have
KNOWN = SHIFT                                                                                  # what is told about a pass is at least this many frames older than the pass
SET = {"throwIn", "freeKick", "cornerKick", "goalKickSucceeded", "goalKickFailed", "kickOff"}
sig, logit, sure = lambda z: 1 / (1 + np.exp(-z)), lambda p: np.log(p / (1 - p)), lambda p: np.clip(p, .02, .995)

class Half:
    """One half of a match as the labels have it, read once."""
    def __init__(s, X, h):
        """X: a training.history.Match."""
        if int(X.m) in TE: raise ValueError(f"{X.m} is a test match and is not read here")
        z = X.H[h]; s.m, s.h, s.when, s.ids = int(X.m), h, X.when, X.ids[h]; s.xy, s.team, s.gk, s.shirt = z["xy"], z["team"].astype(int), z["gk"].astype(bool), z["shirt"]; s.ev = [e for e in X.ev if e[5] == h and e[1] in s.ids and e[6] < len(s.xy)]
        s.attack = [-np.sign(np.nanmean(s.xy[:FPS, (s.team == t) & s.gk, 0])) for t in (0, 1)]         # which way each team plays, from where its goalkeeper stands in the first second
    def passes(s):
        """The passes in open play. Who each went to and whether it arrived are the answers."""
        out = []
        for i, e in enumerate(s.ev):
            f, ok = e[6], "passSucceeded" in e[3]
            if e[3] & {"passSucceeded", "passFailed"} and not e[3] & SET and f >= 40: out.append(dict(m=s.m, h=s.h, f=f, who=e[1], ok=ok, to=e[4] if ok and e[4] != e[1] else "", back=next((n[1] for n in reversed(s.ev[max(0, i - 6) : i]) if n[2] == e[2] and n[1] != e[1] and KNOWN <= f - n[6] < 250), "")))
        return out
    def options(s, d, P=None, V=None):
        """What the passer could play 0.6 s before the pass d. P, V: places and speeds of everybody then, as the live system had them. Without them, from the labels."""
        g = d["f"] - SHIFT; P, V = (s.xy[g], (s.xy[g] - s.xy[g - 8]) * FPS / 8) if P is None else (P, V); j = s.ids.index(d["who"]); return situation(P, V, s.team, s.gk, j, s.attack[s.team[j]], s.ids, d["back"])
def situation(P, V, team, gk, j, a, ids, back):
    """What player j could play at this moment: their own place, and every teammate who can be placed. P, V: places and speeds of everybody. a: which way they attack. None if too few people can be placed."""
    P, V = P * a, np.nan_to_num(V * a); on = np.isfinite(P[:, 0]); q = np.flatnonzero((team == team[j]) & on & (np.arange(len(team)) != j)); o = np.flatnonzero((team != team[j]) & on)
    if not on[j] or len(o) < 8 or len(q) < 8: return None
    d = P[q] - P[j]; L = np.linalg.norm(d, axis=1); s = np.clip(9 + .3 * L, 10, 20); u = np.linspace(.12, 1, 9); T = arrival(P[o], V[o], (P[j] + u[:, None, None] * d[None]).reshape(-1, 2)).reshape(len(o), 9, len(q)); mg = (T - u[:, None] * (L / s)[None]).min((0, 1)).clip(-2, 3); room = np.linalg.norm(P[o][:, None] - P[q][None], axis=2).min(0)
    od = P[o] - P[j]; dist = np.linalg.norm(od, axis=1); n = int(dist.argmin()); close = float(((V[j] - V[o[n]]) @ od[n]) / max(dist[n], .5)); run = V[j] / max(np.linalg.norm(V[j]), 1)
    return dict(here=P[j], there=P[q], L=L, margin=mg, room=np.clip(room, 0, 15), press=float(dist[n]), closing=close, crowd=int((dist < 5).sum()), speed=float(np.linalg.norm(V[j])), along=(d @ run) / np.maximum(L, 1), back=np.array([ids[k] == back for k in q], float), gk=gk[q].astype(float), vx=V[q][:, 0], own_gk=float(gk[j]), ahead=int((P[q][:, 0] > P[j, 0] + 3).sum()), who=[ids[k] for k in q])
def tables(Q):
    """The numbers behind the choice, and those behind the arrival, for every teammate in every situation."""
    mask = np.zeros((len(Q), N), bool); pad = lambda f: np.stack([np.r_[f(q), np.zeros(N - len(q["L"]))] if len(q["L"]) <= N else f(q)[:N] for q in Q])
    for i, q in enumerate(Q): mask[i, : min(len(q["L"]), N)] = True
    L, mg, rm, al, bk, gk, vx = (pad(lambda q, k=k: q[k]) for k in ("L", "margin", "room", "along", "back", "gk", "vx")); X2 = pad(lambda q: q["there"][:, 0]); hx = np.array([q["here"][0] for q in Q]); hy = np.abs([q["here"][1] for q in Q]); pr, cl, cr, sp, ah, og = (np.array([q[k] for q in Q], float) for k in ("press", "closing", "crowd", "speed", "ahead", "own_gk")); dx = X2 - hx[:, None]; p = np.minimum(pr, 6)[:, None] / 5
    far = [np.log(np.clip(L, 2, 60)), L / 20, (L / 20) ** 2]; time = [mg / 2, np.minimum(mg, 0), rm / 10, (rm / 10) ** 2]; both = [mg / 2 * L / 20, rm / 10 * L / 20]
    pick = np.stack([*far, *time, dx / 20, np.abs(dx) / 20, gk, al, bk, vx / 5, vx / 5 * (dx > 0), *both, mg / 2 * p, dx / 20 * p], 2); me = np.c_[hx / 30, (hx / 30) ** 2, hy / 20, np.log(np.clip(pr, .5, 20)), cl / 5, cr / 2, sp / 5, ah / 5, og]
    return mask, pick, np.concatenate([np.stack([*far, *time, *both, dx / 20, np.maximum(dx, 0) / 20, gk, X2 / 30, (X2 / 30) ** 2], 2), np.repeat(me[:, None], N, 1)], 2)
def learn(mask, S, C, y, ok):
    """Weights behind the choice and behind the arrival, both at once, by maximum likelihood. y: which teammate got the ball, -1 if nobody knows."""
    w = torch.zeros(S.shape[2], requires_grad=True); v = torch.zeros(C.shape[2] + 1, requires_grad=True); v.data[0] = 1.7; opt = torch.optim.LBFGS([w, v], lr=1, max_iter=60, history_size=20, line_search_fn="strong_wolfe"); i = torch.arange(len(y)); known = (ok > 0) & (y >= 0)
    def go(): opt.zero_grad(); lp = torch.log_softmax((S @ w).masked_fill(~mask, -1e9), 1); z = v[0] + C @ v[1:]; yes, no = torch.nn.functional.logsigmoid(z), torch.nn.functional.logsigmoid(-z); full = torch.where(known, (lp + yes)[i, y.clamp(min=0)], torch.where(ok > 0, torch.logsumexp(lp + yes, 1), torch.logsumexp(lp + no, 1))); l = -full.sum() + 1.5 * (w**2).sum() + 1.5 * (v[1:] ** 2).sum(); l.backward(); return l
    opt.step(go); return w.detach(), v.detach()

node, wt = np.polynomial.hermite_e.hermegauss(15); wt = wt / wt.sum()
def spread(e, y, who, sd):
    """How badly it fits that people differ from the average by sd. e: how likely each pass was to arrive, in log-odds."""
    who = np.unique(who, return_inverse=True)[1]; L = np.zeros((who.max() + 1, 15)); np.add.at(L, who, -np.logaddexp(0, -(e[:, None] + sd * node) * (2 * y - 1)[:, None])); t = L.max(1, keepdims=True); return -float((np.log((np.exp(L - t) * wt).sum(1)) + t[:, 0]).sum())
def shrunk(e, y, sd):
    """How much better than the average player somebody passes, in log-odds, pulled towards zero as long as there are few passes."""
    b = 0.0
    for _ in range(20): q = sig(e + b); b += ((y - q).sum() - b / sd**2) / ((q * (1 - q)).sum() + 1 / sd**2)
    return b

class Arrive:
    """Learned from the labelled passes of all eight matches, for each match from the other seven. Only how the numbers are scaled comes from all eight."""
    def __init__(s, halves):
        """halves: a Half for each half of each of MATCHES."""
        s.D = [dict(d, at=q, when=(h.when, h.h, d["f"])) for h in halves for d in h.passes() for q in [h.options(d)] if q]; s.m = np.array([d["m"] for d in s.D]); s.ok = np.array([d["ok"] for d in s.D], float); s.who = np.array([d["who"] for d in s.D]); Q = [d["at"] for d in s.D]; y = [q["who"].index(d["to"]) if d["to"] in q["who"][:N] else -1 for d, q in zip(s.D, Q)]
        mask, pick, arr = tables(Q); s.scale = [(a[mask].mean(0), a[mask].std(0) + 1e-9) for a in (pick, arr)]; mk, S, C = s._put(mask, pick, arr); y, ok = torch.tensor(y), torch.tensor(s.ok, dtype=torch.float32); s.W = {m: learn(*(a[torch.tensor(s.m != m)] for a in (mk, S, C, y, ok))) for m in MATCHES}
        _, lp, pa = s.ask(Q, s.m); s.e = logit(sure((lp * pa).sum(1))); s.sd = {m: minimize_scalar(lambda v: spread(s.e[k], s.ok[k], s.who[k], v), bounds=(.001, 2), method="bounded").x for m in MATCHES for k in [s.m != m]}
    def _put(s, mask, *T): return [torch.tensor(mask)] + [torch.tensor(np.where(mask[..., None], (a - n[0]) / n[1], 0), dtype=torch.float32) for a, n in zip(T, s.scale)]
    def ask(s, Q, m):
        """Q: situations, m: the match of each. For every teammate: listed or not, the chance of being picked, the chance that a pass to them arrives."""
        mk, S, C = s._put(*tables(Q)); lp, pa = np.zeros((len(Q), N)), np.zeros((len(Q), N))
        for k in MATCHES:
            i = np.flatnonzero(np.asarray(m) == k)
            if len(i): w, v = s.W[k]; lp[i] = torch.softmax((S[i] @ w).masked_fill(~mk[i], -1e9), 1).numpy(); pa[i] = torch.sigmoid(v[0] + C[i] @ v[1:]).numpy()
        return mk.numpy(), lp, pa
    def record(s, d, when):
        """The passer's own record before the pass d: how much better than the average player they pass, in log-odds, and on how many passes that rests. Earlier matches count. when: the date of the match."""
        k = sorted((s.D[i]["when"], i) for i in np.flatnonzero(s.who == d["who"]) if s.D[i]["when"][:2] < (when, d["h"]) or (s.D[i]["when"][:2] == (when, d["h"]) and s.D[i]["f"] < d["f"] and s.D[i]["f"] <= d["f"] - KNOWN)); k = [i for _, i in k]; return (shrunk(s.e[k], s.ok[k], s.sd[d["m"]]) if k else 0.0), len(k)

def headed(Z, i, j, mates, after=.4):
    """Which teammate the ball heads for: the smallest angle between its path, read this many seconds after the pass, and the way to them, plus 0.3 degrees for every metre they are away. Z: the live system's output, i: the moment 0.6 s before the pass. None if the ball was not followed, has hardly moved, or is further away than any ball flies, because then something else was taken for it."""
    i = i + 6; k = i + int(round(10 * after))
    if k >= len(Z["tick"]) or Z["tick"][k] - Z["tick"][i] != k - i: return None
    a, b, P = Z["P"][i, j], Z["ball"][k], Z["P"][i][mates]
    if not np.isfinite([*a, *b]).all() or not 2 <= np.linalg.norm(b - a) <= TOP * after + 2 or not np.isfinite(P[:, 0]).any(): return None
    L = np.linalg.norm(P - a, axis=1); w = np.degrees(np.arccos(np.clip((P - a) @ (b - a) / np.maximum(L * np.linalg.norm(b - a), 1e-6), -1, 1))) + .3 * L; return int(mates[int(np.nanargmin(w))])
