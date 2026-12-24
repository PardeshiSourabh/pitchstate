"""How often does the ball finder give each score, to the ball and to everything else? ball_guesses.py MATCH FOLDER [MATCH FOLDER ...]   first halves
Where the ball rolls or flies freely between strong sightings, its place is known in every frame, whatever was found there. So every guess in those frames can be counted as the ball or as something else.
Prints the tables of pitchstate/touches.py as they are there and as counted now."""
import sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
from eval.touches_check import stretches
from pitchstate import touches as tc
from pitchstate.calib import Calibration
from pitchstate.capture import parts, read
EDGES, NEAR, MARK, MOST = np.array([.03, .05, .08, .12, .2, .3, .4, .5, .6, .7, .8, .9, 1.01]), .3, .3, 18000      # NEAR: the ball is beside a body, in player heights. MARK: a place that lights up in this share of all moments is a mark on the ground. MOST: frames of one match

def known(F, Z, L):
    """Frame: place of the ball, where strong sightings on both sides within a third of a second fix it to about two pixels."""
    out = {}
    for a, b, m in L:
        if not m: continue
        k = np.arange(a, b + 1); z = Z[k]; strong = np.isfinite(z[:, 0]) & (np.nan_to_num(z[:, 2]) > .8)
        if strong.sum() < 6: continue
        for i in range(*np.flatnonzero(strong)[[0, -1]] + [0, 1]):
            w = np.flatnonzero(strong & (np.abs(k - k[i]) <= 8) & (k != k[i]))
            if len(w) < 4 or not ((k[w] < k[i]).any() and (k[w] > k[i]).any()): continue
            t = F[k[w]] - F[k[i]]; p = [np.polyfit(t, z[w, q], min(2, len(w) - 2)) for q in (0, 1)]
            if max(np.abs(np.polyval(p[q], t) - z[w, q]).max() for q in (0, 1)) < 2.5: out[int(F[k[i]])] = np.array([np.polyval(p[q], 0) for q in (0, 1)])
    return out

def one(a):
    m, folder, span = a; cal = Calibration.load(f"data/cams/lines/{m}.npz"); R = list(read(folder, conf=.1, ball=.03, balls=16, everywhere=True, cal=cal, span=span)); ball, false, again, people, course, hidden = [], [], [], [], Counter(), []
    for S in stretches(tc.spots(R)):
        T, F, Z, L, C = tc.read_match(S, cal); O = dict(S); B = tc.Bodies(T, cal); K = known(F, Z, L); on = {}
        def limbs(f):
            """Each guess in a frame: distance to the nearest limb in player heights, whose limb, which one, and how far the guess lies from it."""
            if f not in on:
                g = O[f]["ball"]; x, y = np.searchsorted(B.f, [f, f + 1]); u, h = B.u[x:y], B.h[x:y]; d = np.nan_to_num(np.linalg.norm(g[:, None, None, :2] - u[None], axis=3), nan=1e6) / h[None, :, None]; j = d.reshape(len(g), -1).argmin(1) if len(u) and len(g) else np.zeros(len(g), int); on[f] = (g, d.reshape(len(g), -1).min(1) if len(u) and len(g) else np.full(len(g), 9.0), j // 13, j % 13, u, h, B.k[x:y])
            return on[f]
        for f, p in K.items():
            if f not in O: continue
            g, gap, who, limb, u, h, k = limbs(f); beside = bool(len(u)) and float((np.nan_to_num(np.linalg.norm(u - p, axis=2), nan=1e6) / h[:, None]).min()) < NEAR; e = np.linalg.norm(g[:, :2] - p, axis=1); hit = len(g) and e.min() < 4; ball.append((beside, g[e.argmin(), 2] if hit else 0)); people.append((len(u), np.median(h) if len(h) else np.nan))
            for i in np.flatnonzero((e > 12) & (O[f]["still"] < MARK)): false.append((0 if gap[i] < .25 and limb[i] >= 9 else 1 if gap[i] < .25 else 2, g[i, 2]))
            for i in np.flatnonzero((e > 12) & (gap < .25) & (g[:, 2] > .15) & (O[f]["still"] < MARK)):      # is the same false guess there again on that limb, one, two and three frames later?
                for step in (1, 2, 3):
                    if f + step not in O: continue
                    G, _, _, _, U, H, Q = limbs(f + step); n = np.flatnonzero(Q == k[who[i]])
                    if not len(n): continue
                    d = np.linalg.norm(G[:, :2] - U[n[0], limb[i]] - (g[i, :2] - u[who[i], limb[i]]), axis=1) / h[who[i]]; near = len(d) and d.min() < .06; again.append((step, near, G[d.argmin(), 2] if near else 0))
        for c in C: course["beside" if c["track"] is not None else "open"] += c["part"] != "nobody"
        ok = np.isfinite(Z[:, 0]); near = np.array([ok[i] and min((d for d, _ in B.at(F[i], Z[i, :2])), default=9) < NEAR for i in range(len(F))]); course["frames beside"] += int(near.sum()); course["frames open"] += int((ok & ~near).sum()); I = np.flatnonzero(ok); hidden += [int(g) - 1 for g in np.diff(I) if 1 < g <= 26]
    return ball, false, again, people, course, hidden

def show(name, now, was): f = lambda v: np.array2string(np.asarray(v, float), precision=4, suppress_small=True, max_line_width=200, separator=", "); print(f"{name}\n  in the code {f(was)}\n  counted now {f(now)}")
if __name__ == "__main__":
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2])); J = [(m, d, (a, a + 1500)) for m, d in pairs for a in parts(d) if len(parts(d)) < 100 and a < MOST or "shots" in d]
    with Pool(7) as p: O = p.map(one, J, chunksize=1)
    ball, false, again, people = (np.array(sum((o[i] for o in O), []), float) for i in range(4)); course = sum((o[4] for o in O), Counter()); hidden = np.array(sum((o[5] for o in O), [])); n = len(ball); print(f"{n} frames with a known place, in {len(pairs)} matches; {people[:, 0].mean():.1f} people a frame, {np.nanmedian(people[:, 1]):.0f} pixels tall; {len(false) / n:.1f} false guesses a frame")
    hist = lambda x: np.histogram(x, EDGES)[0]; b = [ball[ball[:, 0] == i, 1] for i in (0, 1)]; show("SEEN: the ball gets this score, in the open and beside a body", [hist(x) / len(x) for x in b], tc.SEEN)
    area = np.array([[people[:, 0].mean() * .35], [people[:, 0].mean() * .45], [2e6]]); show("FALSE, for each frame: on a leg, elsewhere on a body, in the open", [hist(false[false[:, 0] == i, 1]) / n for i in (0, 1, 2)], tc.FALSE * np.array([[26.7 * .35], [26.7 * .45], [2e6]]))
    show("STICK: a false guess on a limb is there again after 1, 2, 3 frames", [again[again[:, 0] == s, 1].mean() for s in (1, 2, 3)], tc.STICK); z = again[(again[:, 1] == 1), 2]; show("STUCK: and then has this score", hist(z) / len(z), tc.STUCK)
    show("HIDE: the ball is not among the guesses, in the open and beside a body", [(x == 0).mean() for x in b], tc.HIDE); show("STAY: once unseen, it stays unseen for another frame", 1 - 1 / hidden.mean(), tc.STAY); show("TURN: it changes course in a frame, in the open and beside a body", [course["open"] / course["frames open"], course["beside"] / course["frames beside"]], tc.TURN)
