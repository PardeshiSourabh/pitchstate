"""The chances that go with every touch, fitted on moments whose answer is known. Prints the numbers used in pitchstate/touches.py and pitchstate/spells.py beside what a new fit gives.
  fit_chances.py touch MATCH FOLDER FIRST MIDDLE LAST       did this player really touch the ball? The dataset says who was on it. Fitted up to frame MIDDLE, checked after it
  fit_chances.py reception MATCH FOLDER FIRST MIDDLE LAST   did the pass really reach this player?
  fit_chances.py sender MATCH FOLDER FIRST LAST             was it really the player we think who sent the ball? Each eight minutes are judged by the rest
  fit_chances.py foot MATCH FOLDER [MATCH FOLDER ...]       which leg met the ball? Fitted on moments of the first match read by eye and on labelled shots of all, checked on a second set read by eye"""
import json, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from eval.receptions_check import one as judged_receptions
from eval.touches_check import agrees, moments, who_is_who
from eval.tracking import truth
from pitchstate import spells, touches
from pitchstate.bodies import FPS
from pitchstate.calib import Calibration
from pitchstate.capture import read
MINUTE = 1500
chance = lambda X, w: 1 / (1 + np.exp(-X @ w))
def fit(X, y, hold=1.0):
    """Weights that make the chances fit best. hold: how strongly they are kept small, after bringing every column to the same size."""
    s = np.where(X.std(0) > 0, X.std(0), 1); return minimize(lambda w: np.logaddexp(0, -(X / s @ w) * (2 * y - 1)).sum() + hold / 2 * (w[1:] ** 2).sum(), np.zeros(X.shape[1])).x / s
def report(name, p, y): print(f"  {name:28s} penalty for wrong chances {-np.mean(np.log(np.clip(np.where(y > 0, p, 1 - p), 1e-3, 1))):.3f}; says and is right: " + ", ".join(f"{p[k].mean():.0%} {y[k].mean():.0%} of {k.sum()}" for a, b in ((0, .4), (.4, .6), (.6, .8), (.8, .9), (.9, 1.01)) for k in [(p >= a) & (p < b)] if k.any()))
def compare(X, y, at, middle, now):
    a = at < middle; w = fit(X[a], y[a]); print(f"{a.sum()} to fit on ({y[a].mean():.0%} true), {(~a).sum()} to check on ({y[~a].mean():.0%} true)"); report("as in the code", chance(X[~a], now), y[~a]); report("fitted now", chance(X[~a], w), y[~a]); report("always the average", np.full((~a).sum(), y[a].mean()), y[~a]); print("  in the code", now.tolist(), "\n  fitted now ", w.round(2).tolist())

def minute(a):
    m, folder, lo, hi = a; cal = Calibration.load(f"data/cams/lines/{m}.npz"); R = list(read(folder, conf=.1, ball=.03, balls=16, everywhere=True, cal=cal, span=(lo, hi)))
    if len(R) < 50: return []
    T, F, Z, L, C = touches.read_match(touches.spots(R), cal); A = agrees(C, [q for q in moments(m) if lo < q[0] < hi], truth(m, "half"), T); return [(c["clues"], a, c["t"] * FPS) for c, a in zip([c for c in C if c["track"] is not None], A) if a is not None]
def pass_minute(a): _, agree, S = judged_receptions(a); at = {s["t"] * FPS: s for s in S}; return [(spells.signs(at[x]), ok, x) for x, ok, _, _ in agree if ok is not None]

def sender_minute(a): return [(spells.sender(q[3]), q[2], q[0]) for q in judged_receptions(a)[0] if q[1] == "right" and q[2] is not None]
def senders(X, y, at, block=12000):
    print(f"{len(y)} receptions whose passer is labelled and in the picture, right in {y.mean():.0%}"); p = np.zeros(len(y))
    for b in np.unique(at // block): k = at // block == b; p[k] = chance(X[k], fit(X[~k], y[~k]))
    report("as in the code", chance(X, spells.SENT), y); report("each part by the others", p, y); report("always the average", np.full(len(y), y.mean()), y); print("  in the code", spells.SENT.tolist(), "\n  fitted now ", fit(X, y).round(2).tolist())
def moment(a):
    """One touch whose foot is known: the clues to which leg it was, right less left, and the answer. None if the touch is not found."""
    m, folder, f, find = a; cal = Calibration.load(f"data/cams/lines/{m}.npz"); lo = int(round(f)); R = list(read(folder, conf=.1, ball=.03, balls=16, everywhere=True, cal=cal, span=(lo - 90, lo + 90)))
    if len(R) < 50: return None
    T, F, Z, L, C = touches.read_match(touches.spots(R), cal); near = [c for c in C if c["track"] is not None and c["limb"] > 4 and "z" in c and abs(c["t"] * FPS - f) < 6]; best = None
    for c in near:
        t = T[c["track"]]; e = abs(c["t"] * FPS - f)
        if "hit" in find:
            b = t["body"][c["row"]]; d = [np.linalg.norm(b[j, :2] - find["hit"]) for j in (15, 16)]; e += min(d) / 3; y = d[1] < d[0]
            if min(d) > .5 * t["h"][c["row"]]: continue
        elif "at" in find: e += 3 * np.linalg.norm(t["xy"][c["row"]] - find["at"]); y = find["foot"] == "right"
        else:
            G = truth(m, "half"); y = find["foot"] == "right"
            if find["player"] not in G["ids"] or who_is_who(G, T, lo).get(G["ids"].index(find["player"]), (-1,))[0] != c["track"]: continue
        if best is None or e < best[0]: best = (e, c, y)
    return None if best is None or best[0] > 12 else (best[1]["z"], bool(best[2]), best[1]["side"], best[1]["side_sure"], find)
def feet(pairs):
    m, folder = pairs[0]; J = json.load(open(f"data/labels/feet_{m}.json")); W = [(m, folder, q["frame"], q) for q in J["legs"] + J["feet"]]
    for q, d in pairs: W += [(q, d, e["frame"], dict(player=e["player"], foot=("left", "right")["footRight" in e["types"]])) for e in json.load(open(f"data/labels/{q}_1.json"))["nodes"] if {"footLeft", "footRight"} & set(e["types"])]
    with Pool(7) as p: O = [o for o in p.map(moment, W, chunksize=1) if o]
    pick = lambda f: [o for o in O if f(o[4])]; A, B, E, S = (pick(f) for f in (lambda q: q.get("sheet") == "a", lambda q: q.get("sheet") == "c", lambda q: "at" in q, lambda q: "player" in q)); X, y = (np.array([o[i] for o in A + S], float) for i in (0, 1)); w = fit(X, y); print(f"{len(O)} of {len(W)} moments found. Which leg met the ball, fitted on {len(A)} read by eye and {len(S)} labelled shots, checked on {len(B)} others read by eye")
    for name, v in (("as in the code", touches.STRIKE), ("fitted now", w)): x, t = np.array([o[0] for o in B]), np.array([o[1] for o in B], float); report(name, chance(x, v), t); print(f"    the right leg in {np.mean((chance(x, v) > .5) == t):.0%} of all, {np.mean([(chance(o[0], v) > .5) == o[1] for o in B if o[4]['clear']]):.0%} of the clear ones")
    print("  in the code", touches.STRIKE.tolist(), "\n  fitted now ", w.round(1).tolist())
    for name, q in (("receptions read by eye", E), ("the clear ones", [o for o in E if o[4]["clear"]]), ("labelled shots", S)): print(f"Left or right by the player's own body, {name}: {np.mean([(o[2] == 'right') == o[1] for o in q]):.0%} of {len(q)}, says {np.mean([o[3] for o in q]):.0%}")

if __name__ == "__main__":
    what, m, folder = sys.argv[1:4]
    if what == "foot": feet(list(zip(sys.argv[2::2], sys.argv[3::2])))
    elif what == "sender":
        lo, hi = map(int, sys.argv[4:6])
        with Pool(7) as p: O = sum(p.map(sender_minute, [(m, folder, a, min(a + MINUTE, hi)) for a in range(lo, hi, MINUTE)], chunksize=1), [])
        senders(np.array([o[0] for o in O]), np.array([o[1] for o in O], float), np.array([o[2] for o in O]))
    else:
        lo, middle, hi = map(int, sys.argv[4:7])
        with Pool(7) as p: O = sum(p.map(minute if what == "touch" else pass_minute, [(m, folder, a, min(a + MINUTE, hi)) for a in range(lo, hi, MINUTE)], chunksize=1), [])
        compare(np.array([o[0] for o in O]), np.array([o[1] for o in O], float), np.array([o[2] for o in O]), middle, touches.CLEAR if what == "touch" else spells.RECEIVED)
