"""Does the recording find the touches the dataset lists, with the right player? touches_check.py MATCH FOLDER... [FIRST LAST] [-v]   first halves
A label says who was on the ball and when, to within a few frames. Two scores: how many labelled moments are found with the right player, and how many
of the touches found agree with the labels, which means the player was on the ball then (see verdict)."""
import json, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linear_sum_assignment
from eval.tracking import truth
from pitchstate.bodies import FPS
from pitchstate.calib import Calibration
from pitchstate.capture import parts, read
from pitchstate.touches import read_match, spots
WHAT = dict(receive={"passReceived", "intercept"}, play={"passSucceeded", "passFailed", "clearance", "PASS", "HIGH PASS", "CROSS", "SHOT", "FREE KICK"}, carry={"DRIVE"})
def moments(m, half=1):
    """(frame, player, kinds) of every labelled moment on the ball; the same player within 5 frames is one moment."""
    J = json.load(open(f"data/labels/{m}_{half}.json")); L = [(e["frame"], e["player"], {k for k, s in WHAT.items() if s & set(e["types"])}) for e in J["nodes"]] + [(e["frame"], e["player"], {k for k, s in WHAT.items() if e["label"] in s}) for e in J["bas"]]; out = []
    for f, p, k in sorted((x for x in L if x[2]), key=lambda x: x[0]):
        q = next((o for o in out[::-1][:4] if o[1] == p and f - o[0] <= 5), None)
        if q: q[2].update(k)
        else: out.append([f, p, set(k)])
    return out
def stretches(R):
    """A folder of clips is read clip by clip."""
    cut = np.flatnonzero(np.diff([f for f, _ in R]) > 25) + 1; return [s for s in (R[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(R)])) if len(s) > 40]
def who_is_who(G, T, f):
    """Label index to track at one frame. The labels sit a metre or two off in places, but all in the same direction, so everybody is matched together."""
    P = G["fix"][f]; j = np.flatnonzero(np.isfinite(P[:, 0])); k = [i for i, t in enumerate(T) if np.abs(t["frame"] - f).min() <= 3]
    if len(j) < 6 or len(k) < 6: return {}
    A, B = P[j], np.array([T[i]["xy"][np.abs(T[i]["frame"] - f).argmin()] for i in k]); M = np.c_[np.ones(len(A)), A / 30]; q = np.zeros((3, 2))
    for r in (9, 6, 4, 3, 3): D = np.linalg.norm((A + M @ q)[:, None] - B[None], axis=2); a, b = linear_sum_assignment(np.minimum(D, r)); g = D[a, b] < r; W = np.diag([.01, 3, 3]); q = np.linalg.solve(M[a[g]].T @ M[a[g]] + W, M[a[g]].T @ (B[b[g]] - A[a[g]]))
    D = np.linalg.norm((A + M @ q)[:, None] - B[None], axis=2); a, b = linear_sum_assignment(np.minimum(D, 2.5)); return {int(j[x]): (int(k[y]), float(D[x, y])) for x, y in zip(a, b) if D[x, y] < 2.5}
def verdict(x, k, M, who, near=8, gap=250, late=(40, 120)):
    """Did the labels have body k on the ball at frame x? who(player) gives the body of a labelled player then, or -1.
    Yes if they name this player at that moment, between two moments of the same player, or next. Labels sometimes give a reception a second late or leave it out: of 19 real first touches
    that they were silent about, checked by eye, 17 were by the player they name next. None where they cannot tell: a long silence, a moment without a name, or a player nobody in the picture could be matched to."""
    i = int(np.searchsorted([q[0] for q in M], x)); a, b = (M[i - 1] if i else None), (M[i] if i < len(M) else None)
    if not a or not b or b[0] - a[0] > gap: return None
    P = {q[1] for q in M[max(0, i - 3) : i + 3] if abs(q[0] - x) <= near} | ({a[1]} if a[1] == b[1] else set()); B = {who(p) for p in P}
    if k in B or (b[0] - x <= late["receive" not in b[2]] and who(b[1]) == k): return True
    return None if -1 in B else False
def agrees(C, M, G, T, near=8, gap=250):
    """For each touch by a body: did the labels have that player on the ball then? None where the labels cannot tell."""
    out = []; ids = G["ids"]
    for c in C:
        if c["track"] is not None: x = c["t"] * FPS; w = who_is_who(G, T, int(round(x))); out.append(verdict(x, c["track"], M, lambda p: w.get(ids.index(p), (-1,))[0] if p in ids else -1, near, gap))
    return out
def one(a):
    """One part of a recording."""
    m, d, lo, hi, near, say = a; cal = Calibration.load(f"data/cams/lines/{m}.npz"); G = truth(m, "half"); ids = G["ids"]; M = moments(m); rows, count, secs = [], Counter(), 0.0
    for R in stretches(spots(list(read(d, conf=.1, ball=.03, balls=16, everywhere=True, cal=cal, span=(lo, hi))))):
        T, F, Z, L, C = read_match(R, cal); secs += len(R) / FPS; count.update("body" if c["track"] is not None else c["part"] for c in C); count.update({True: "agree", False: "against", None: "not known"}[a] for a in agrees(C, [q for q in M if R[0][0] < q[0] < R[-1][0]], G, T, near))
        for f, p, k in M:
            if not R[0][0] + near < f < R[-1][0] - near or p not in ids: continue
            who = who_is_who(G, T, f).get(ids.index(p), (-1, 9.0))[::-1]; N = [c for c in C if abs(c["t"] * FPS - f) <= near]; mine = [c for c in N if c["track"] == who[1]]; r = "player not found" if who[0] > 2.5 else "right" if mine else "somebody else" if any(c["track"] is not None for c in N) else "bounce or nobody" if N else "nothing"; rows.append((k, r, min((c["t"] * FPS - f for c in mine), key=abs, default=np.nan), who[0], np.isfinite(Z[(F >= f - near) & (F <= f + near), 0]).mean(), m, f, p, who[1]))
            if say and r != "right": print(f"  {m} {f} {'/'.join(sorted(k))}: {r}; near it", [(round(c["t"] * FPS - f, 1), c["part"], c["track"], round(c["chance"], 2)) for c in N], "should be", who[1])
    return rows, count, secs
def check(m, folders, lo=0, hi=10**9, near=8, say=False, workers=7):
    jobs = [(m, d, a, min(b, hi), near, say) for d in folders for P in [parts(d)] for a, b in zip(P, P[1:] + [10**9]) if lo <= a < hi]
    with Pool(workers) as p: O = p.map(one, jobs, chunksize=1)
    return sum((o[0] for o in O), []), sum((o[1] for o in O), Counter()), sum(o[2] for o in O)
def show(rows, count, secs, name=""):
    c = Counter(r[1] for r in rows); n = max(len(rows) - c["player not found"], 1); d = np.array([r[2] for r in rows if r[1] == "right"]); print(f"{name} {len(rows)} labelled moments in {secs / 60:.1f} min: right player {c['right'] / n:.1%}, somebody else {c['somebody else'] / n:.1%}, bounce or nobody {c['bounce or nobody'] / n:.1%}, nothing {c['nothing'] / n:.1%} (player not found {c['player not found']}); time off by {np.median(np.abs(d)) if len(d) else np.nan:.1f} frames; " + ", ".join(f"{w} {np.mean([r[1] == 'right' for r in rows if w in r[0] and r[1] != 'player not found']):.0%} of {sum(w in r[0] for r in rows)}" for w in WHAT) + f" | {count['body'] / secs * 60:.0f} touches a minute, {count['ground'] / secs * 60:.0f} bounces, {count['nobody'] / secs * 60:.0f} by nobody; touches that agree with the labels {count['agree'] / max(count['agree'] + count['against'], 1):.1%} of {count['agree'] + count['against']}", flush=True)
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "-v"]; span = [int(x) for x in a[1:] if x.isdigit()]; t = time.time(); rows, count, secs = check(a[0], [x for x in a[1:] if not x.isdigit()], *(span or [0]), say="-v" in sys.argv); show(rows, count, secs, a[0]); print(f"{time.time() - t:.0f} s")
