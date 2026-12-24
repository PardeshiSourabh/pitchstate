"""Every touch of the ball, from a recording: when, by whom, with which part of the body, and what it did to the ball.

A ball nobody touches rolls or flies along a smooth path. So the path is cut where one roll or flight cannot explain it.
Each cut then gets every explanation there is: this person's foot, that person's chest, a bounce, or nothing we can see.
Whoever touched the ball was where the ball was, and that settles its depth and height, which a single camera cannot
measure. The explanation that agrees best with what was seen wins, and says how sure it is. Nothing is named a trap,
a pass or a clearance: only what came in, what went out, and where the body was.
"""
from __future__ import annotations
import numpy as np
from .bodies import FPS
from .calib import BALL
CFG = dict(hop=25, top=45.0, noise=.5, cut=16.0, near=9.0, long=30, reach=.24, window=12, nobody=26.0, small=4.0)
LIMBS = ("head", "chest", "belly", "left hand", "right hand", "left thigh", "right thigh", "left knee", "right knee", "left shin", "right shin", "left foot", "right foot")
HAND = np.array([0, 0, 0, 8, 8] + [0] * 8, float)           # hands touch the ball at throw-ins and in goal, seldom elsewhere
G, DRAG = 9.81, .013                                      # gravity; how strongly the air slows it (times speed squared)

# How often the ball finder gives each score, counted on five matches where the ball's place is known (eval/ball_guesses.py): to the ball in the open and beside a body, for each
# frame, and to anything else: on a leg and elsewhere on a body, for each body and squared body height, and in the open, for each frame.
BAND = np.array([.04, .065, .10, .16, .25, .35, .45, .55, .65, .75, .85, .95])
SEEN = np.array([[.001, .001, .002, .003, .004, .004, .005, .006, .010, .020, .164, .780], [.001, .003, .007, .010, .010, .011, .012, .013, .027, .048, .223, .600]])
FALSE = np.array([[.003, .35, 1.6, 1.87, .97, .44, .21, .12, .052, .020, .008, .0005], [.002, .21, 1.07, 1.04, .41, .16, .064, .022, .014, .005, .001, .0005], [.005, .46, 1.14, .52, .13, .037, .014, .008, .006, .003, .0005, .0005]]) / np.array([[26.7 * .35], [26.7 * .45], [2e6]])
STICK, STUCK = np.array([.6, .45, .35]), np.array([.01, .04, .12, .27, .25, .14, .08, .05, .025, .010, .003, .0005])      # a false guess on a limb is there again 1, 2, 3 frames later, and the score it then has
TURN, HIDE, STAY = np.array([.02, .15]), np.array([.006, .04]), .85     # chance in a frame, in the open and beside a body: that the ball changes its course, that it is not seen; that it stays unseen

def spots(R, now=25, soon=175, late=3750):
    """Marks on the ground and spare balls light up on the same pixel again and again. Adds to every frame still: for each guess, the share of other moments with a guess about as strong
    on its place, from one to seven seconds away or from there to two and a half minutes away, whichever is more. The nearest second is left out: that is the same ball, not a mark."""
    n = [len(o["ball"]) for _, o in R]; al = np.concatenate([o["ball"] for _, o in R]) if R else np.zeros((0, 3)); g = np.array([f for f, _ in R]); f = np.repeat(g, n); out = np.zeros(len(al)); W = (now, soon, late); frames = [(np.searchsorted(g, f + w, "right") - np.searchsorted(g, f - w)).astype(float) for w in W]
    if len(al):
        x, y = (np.clip(al[:, i].round(), 0, 9000).astype(np.int64) + 1 for i in (0, 1)); f = f - g[0]; T = int(g[-1] - g[0]) + 2 * late + 2; key = lambda dx, dy: ((y + dy) * 9100 + x + dx) * T + late + f
        for low, high, take in ((0.0, 0.0, .45), (.3, .45, .75), (.6, .75, 9)):
            a = np.sort(key(0, 0)[al[:, 2] >= low]); i = np.flatnonzero((al[:, 2] >= high) & (al[:, 2] < take)); c = np.zeros((3, len(i)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1): k = key(dx, dy)[i]; c += [np.searchsorted(a, k + w, "right") - np.searchsorted(a, k - w) for w in W]
            out[i] = np.maximum(*((c[q] - c[q - 1]) / np.maximum(frames[q][i] - frames[q - 1][i], (75, 250)[q - 1]) for q in (1, 2)))
    for (_, o), a, c in zip(R, np.cumsum([0] + n), n): o["still"] = np.minimum(out[a : a + c], 1)
    return R

def path(R, cal, bodies, cfg=CFG, keep=5):
    """The most believable way through the ball finder's guesses. Every step weighs two chances: that this is the ball, which moves smoothly, turns mostly beside bodies and
    scores high, against that it is something else, such as a mark that never moves or a shoe that travels with its foot. The ball may also be lost and found again.
    Returns frame numbers and (T, 3): x, y in pixels and score, NaN where hidden."""
    F = np.array([f for f, _ in R]); C = [o["ball"] for _, o in R]; T = len(F); cut = np.cumsum([0] + [len(c) for c in C]); al = np.concatenate(C) if T else np.zeros((0, 5)); N = len(al); out = np.full((T, 3), np.nan); line = lambda s, t: np.stack([np.interp(s, BAND, np.log(x)) for x in np.atleast_2d(t)])
    if not N: return F, out
    size = np.clip(np.nan_to_num(cal.scale(np.nan_to_num(al[:, 3:5], nan=99)), nan=25), 8, 80); who, limb, off, gap, tall = np.full(N, -1), np.zeros(N, int), np.zeros((N, 2)), np.full(N, 9.0), np.full(N, 50.0); here = []; still = np.concatenate([o["still"] for _, o in (R if all("still" in o for _, o in R) else spots(R))])
    for t in range(T):
        a, b = np.searchsorted(bodies.f, [F[t], F[t] + 1]); u, h, k = bodies.u[a:b], bodies.h[a:b], bodies.k[a:b]; here.append((dict(zip(k.tolist(), range(len(k)))), u)); q = al[cut[t] : cut[t + 1], :2]
        if len(k) and len(q): d = (np.nan_to_num(np.linalg.norm(q[:, None, None] - u[None], axis=3), nan=1e6) / h[None, :, None]).reshape(len(q), -1); j = d.argmin(1); z = slice(cut[t], cut[t + 1]); who[z], limb[z], gap[z], tall[z] = k[j // 13], j % 13, d.min(1), h[j // 13]; off[z] = q - u[j // 13, j % 13]
    near = (gap < .3).astype(int); s = al[:, 2]; kind = np.where(gap < .25, np.where(limb >= 9, 0, 1), 2); ball = line(s, SEEN)[near, np.arange(N)]; false = np.exp(line(s, FALSE)[kind, np.arange(N)]) / np.where(kind < 2, tall**2, 1) + .8 * still; stuck = np.exp(line(s, STUCK)[0]); M = N * keep + 9; P, V, S, W, Q, B = np.zeros((M, 2)), np.full((M, 2), np.nan), np.zeros(M), np.zeros(M, int), np.zeros(M, int), np.full(M, -1); n, start, lost, left = 0, [0], 0.0, [-1]; hide, turn = -np.log(HIDE) - np.log(1 - STAY), np.log(TURN)
    for t in range(T):                                      # every way kept: place, velocity in pixels a frame, score, frame, which guess, the way before it
        a, b = cut[t], cut[t + 1]; h = np.arange(start[max(0, t - cfg["hop"])], n); h = h[(F[t] - W[h] <= 5) | np.r_[True, Q[h][1:] != Q[h][:-1]]] if len(h) else h; begin = lost + np.log(.05 / 2e6) + ball[a:b] - np.log(false[a:b]); new = n
        if b > a:
            m = b - a; best = [(begin[i : i + 1], np.array([-1]), np.full((1, 2), np.nan)) for i in range(m)]
            if len(h):
                dt = (F[t] - W[h]).astype(float); g = Q[h]; d = al[a:b, None, :2] - P[h][None]; z = np.minimum(size[a:b][:, None], size[g][None]); by = np.maximum(near[a:b][:, None], near[g][None]); first = np.isnan(V[h, 0]); w = np.nan_to_num(V[h]); e = d - (w * dt[:, None])[None]; v = np.linalg.norm(d, axis=2) / dt; tol = (.35 + .025 * v) * dt + .008 * z * dt**2; r = (e**2).sum(2) / tol**2; free = np.logaddexp(*(np.log(.5 / (2 * np.pi * (w_ * z * dt) ** 2)) - np.linalg.norm(d, axis=2) / (w_ * z * dt) for w_ in (.05, .25))); smooth = np.where(first, -50, -np.log(2 * np.pi * tol**2) + np.logaddexp(np.log(.9) - r / 2, np.log(.1 / 9) - r / 18)); turned = np.where(first, 0, turn[by] + np.log(dt)) + free; move = np.logaddexp(smooth, turned) - np.where(v * FPS / z > cfg["top"], 1e6, 0); rows, u = here[t]; row = np.array([rows.get(k, -1) for k in who[g].tolist()]); again = np.zeros((m, len(h))); i = np.flatnonzero((row >= 0) & (gap[g] < .25) & (dt <= 3))
                if len(i): at = u[row[i], limb[g[i]]] + off[g[i]]; wd = .04 * tall[g[i]]; again[:, i] = np.nan_to_num(STICK[dt[i].astype(int) - 1] / (2 * np.pi * wd**2) * np.exp(-((al[a:b, None, :2] - at[None]) ** 2).sum(2) / (2 * wd**2))) * stuck[a:b][:, None]
                c = S[h][None] + move + ball[a:b][:, None] - np.log(false[a:b][:, None] + again) - np.where(dt > 1, hide[by] - np.log(STAY) * (dt - 2), 0); k = min(keep, len(h)); top = np.argpartition(-c, k - 1, axis=1)[:, :k]; go = np.where((smooth > turned)[..., None], w[None] + .7 * e / dt[None, :, None], d / dt[None, :, None])
                best = [(np.r_[x[0], c[i, top[i]]], np.r_[x[1], h[top[i]]], np.r_[x[2], go[i, top[i]]]) for i, x in enumerate(best)]
            for i, (x, y, q) in enumerate(best): o = np.argsort(-x)[:keep]; k = len(o); z = slice(n, n + k); P[z], S[z], W[z], Q[z], B[z], V[z] = al[a + i, :2], x[o], F[t], a + i, y[o], q[o]; n += k
        start.append(n); left.append(-1)
        if n > new: i = new + int(S[new:n].argmax()); x = S[i] - 5.5; lost, left[-1] = (x, i) if x > lost else (lost, -1)
    i = -1; t = T; now = np.searchsorted(F, W[:n]); end = np.flatnonzero(W[:n] >= F[-1] - 3)
    if len(end) and S[end].max() > lost: i = int(end[S[end].argmax()])
    while True:                                             # back from the end: along a path, or through a time in which the ball was lost
        while i < 0 and t > 0: i = left[t]; t -= 1
        if i < 0: break
        out[now[i]] = al[Q[i], :3]; t = now[i]; i = B[i]
    return F, rest(C, out)

def rest(C, Z, near=2.5, wait=6):
    """A ball lying still says nothing about whether it is the one in play. So a rest is added only where a path leaves from it, or ends at it. C: the guesses of each frame."""
    I = np.flatnonzero(np.isfinite(Z[:, 0]))
    for t, step in [(a, -1) for a, b in zip(I, np.r_[-99, I[:-1]]) if a - b > 1] + [(a, 1) for a, b in zip(I, np.r_[I[1:], len(Z) + 99]) if b - a > 1]:
        p, last, u = Z[t, :2].copy(), t, t + step
        while 0 <= u < len(Z) and not np.isfinite(Z[u, 0]) and abs(u - last) <= wait:
            q = C[u]; e = np.linalg.norm(q[:, :2] - p, axis=1) if len(q) else np.zeros(0); i = np.flatnonzero((e < near) & (q[:, 2] > .3)) if len(q) else e
            if len(i): Z[u] = q[i[q[i, 2].argmax()], :3]; last = u
            u += step
    return Z

def pieces(F, Z, close=None, cfg=CFG):
    """Cut the path into the fewest smooth pieces, in the picture. Returns a list of (first row, last row).
    close: for each frame, is some part of a body at the ball? A cut costs less there, so a gentle touch is not smoothed away."""
    I = np.flatnonzero(np.isfinite(Z[:, 0])); n = len(I)
    if n < 3: return []
    t = F[I] / FPS; X = Z[I, :2]; L = cfg["long"]; best = np.full(n + 1, np.inf); best[0] = 0; price = np.full(n + 1, cfg["cut"]); price[0] = 0; back = np.zeros(n + 1, int); s2 = cfg["noise"] ** 2; cost = np.full((n, L + 1), np.inf)
    if close is not None: c = close[I]; price[1:n][c[1:] | c[:-1]] = cfg["near"]
    for m in range(1, L + 1):                               # every stretch of m sightings at once
        a = np.arange(0, n - m + 1)
        if not len(a): break
        ix = a[:, None] + np.arange(m); tt = t[ix] - t[a][:, None]; x = X[ix]; fine = tt[:, -1] < 1.6; d = min(m, 3); P = tt[..., None] ** np.arange(d); N = np.einsum("nki,nkj->nij", P, P) + 1e-9 * np.eye(d); q = np.linalg.solve(N, np.einsum("nki,nkc->nic", P, x)); r = ((np.einsum("nki,nic->nkc", P, q) - x) ** 2).sum(-1) / s2; r = np.minimum(r, 25).sum(1); cost[a, m] = np.where(fine, r + (6 if m < 3 else 0) * (3 - min(m, 3)), np.inf)
    for e in range(1, n + 1):
        m = np.arange(1, min(L, e) + 1); c = best[e - m] + cost[e - m, m] + price[e - m]; k = int(c.argmin()); best[e] = c[k]; back[e] = e - m[k]
    out = []; e = n
    while e > 0: a = back[e]; out.append((int(I[a]), int(I[e - 1]))); e = a
    return out[::-1]

def sight(Z, cal, noise=CFG["noise"]):
    """What a sighting says: the ball is on one line from the camera. Returns (T, 2, 3): two directions across that line, so that
    their product with (ball - camera) / distance is the misfit, in units of the noise."""
    E = np.full((len(Z), 2, 3), np.nan); k = np.flatnonzero(np.isfinite(Z[:, 0]))
    if len(k): u = Z[k, :2]; d = cal.ray(u); a = np.c_[-d[:, 1], d[:, 0], np.zeros(len(d))]; a /= np.linalg.norm(a, axis=1, keepdims=True); per = [np.linalg.norm(cal.ray(u + e) - cal.ray(u - e), axis=1)[:, None] / 8 * noise for e in ([4, 0], [0, 4])]; E[k] = np.stack([a / per[0], np.cross(d, a) / per[1]], 1)
    return E

LIMIT, PULL = np.array([58.0, 39.0, BALL - .05, 22.0]), np.array([1.0, 1.0, 10.0, 1.0])            # length and width of the space the ball is looked for in, the ground, the greatest height; and how hard each is
TOP = 36.0                                                # the fastest a ball leaves a foot, metres a second

def limits(at, on):
    """For each path, the moment that breaks each limit worst. at (K, n, 3), on (K, n): the moments that count. Returns the moment, how far it is beyond (0: limit kept), and the place it should have kept to."""
    a = np.where(on[..., None], at, np.array([0, 0, 1.0])); x, y, z = (a[..., i] for i in range(3)); k = np.stack([np.abs(x).argmax(1), np.abs(y).argmax(1), z.argmin(1), z.argmax(1)], 1); q = np.take_along_axis(np.stack([x, y, z, z], 2), k[:, None], 1)[:, 0]; over = np.stack([np.abs(q[:, 0]) - 58, np.abs(q[:, 1]) - 39, LIMIT[2] - q[:, 2], q[:, 3] - 22], 1); return k, np.clip(over, 0, 40), np.where(np.arange(4) < 2, np.sign(q) * LIMIT, LIMIT)

def fit(E, eye, J, fall, rows, want, speeds, on, loops=8, again=False):
    """Robust least squares for many explanations at once. Every sighting says that the ball is on one line of sight, and the misfit is the angle by which it is not.
    E (n, 2, 3): the sightings. J (K, n, 3, u): the place at each sighting is J x + fall(x), where fall is gravity and the pull of the air. rows (K, m, u), want(x) (K, m): what each explanation
    expects, divided by how exactly it expects it. speeds(x): velocities that a ball must be able to have, each with its rows. on (K, n): which sightings count.
    The space above the pitch and the speeds are limits inside the fit: without them a ball beside the camera would explain anything. again: start once more from the best answer, since a fit can get stuck.
    Returns the unknowns (K, u), the misfit (K,) and how far each unknown could be off, as a matrix (K, u, u)."""
    K, n, _, u = J.shape; e = np.einsum("nij,knju->kniu", E, J); d = np.cross(E[:, 0], E[:, 1]); d = d / np.linalg.norm(d, axis=1, keepdims=True); first = np.clip(np.where(d[:, 2] < -.02, (eye[2] - 1) / np.maximum(-d[:, 2], .02), 80), 15, 140); R2, tiny, w4, done = np.swapaxes(rows, 1, 2) @ rows, 1e-9 * np.eye(u), np.arange(K)[:, None], None
    def look(x):
        """The place at each sighting, the misfit there in units of the noise, the distance from the camera and the direction to the ball."""
        b = fall(x); at = np.einsum("knju,ku->knj", J, x) + b; z = at - eye; far = np.maximum(np.linalg.norm(z, axis=-1), 5.0); return b, at, np.einsum("nij,knj->kni", E, z) / far[..., None], far, z / far[..., None]
    for go in (0, 1) if again else (0,):
        if go: x = np.broadcast_to(done[0][int(done[1].argmin())], (K, u)).copy(); b, at, m, far, way = look(x); keep, edge = on / (1 + (m**2).sum(-1) / 9), None
        else: x = np.zeros((K, u)); b, far, keep, edge, m, way = fall(x), np.broadcast_to(first, (K, n)), on.astype(float), None, np.zeros((K, n, 2)), np.zeros((K, n, 3))
        for it in range(loops):                             # the angle changes with the place across the line of sight, and with the distance along it: both count, or the ball would creep towards the camera
            q = np.sqrt(keep) / far; M = ((e - m[..., None] * np.einsum("knj,knju->knu", way, J)[:, :, None]) * q[..., None, None]).reshape(K, 2 * n, u); z = eye - b; y = ((np.einsum("nij,knj->kni", E, z) - m * ((way * z).sum(-1) + far * way.any(-1))[..., None]) * q[..., None]).reshape(K, 2 * n); N = np.swapaxes(M, 1, 2) @ M + R2 + tiny; right = np.einsum("kiu,ki->ku", M, y) + np.einsum("kiu,ki->ku", rows, want(x))
            if edge is not None:                            # what the last answer broke pulls on this one
                k, over, to = edge; c = np.array([0, 1, 2, 2]); A = J[w4, k, c[None]] * ((over > 0) * PULL)[..., None]; N += np.swapaxes(A, 1, 2) @ A; right += np.einsum("kij,ki->kj", A, (over > 0) * PULL * (to - b[w4, k, c[None]]))
                for v, D, rest in speeds(x): z = np.linalg.norm(v, axis=1, keepdims=True); w = (z > TOP) / 3.0; D = D * w[..., None]; N += np.swapaxes(D, 1, 2) @ D; right += np.einsum("kij,ki->kj", D, w * (v * np.minimum(1, TOP / np.maximum(z, 1e-6)) - rest))
            x = np.linalg.solve(N, right[..., None])[..., 0]; b, at, m, far, way = look(x); keep = on / (1 + (m**2).sum(-1) / 9); m = np.clip(m, -6, 6); edge = limits(at, on)
        b, at, m, far, way = look(x); over = limits(at, on)[1]; cost = (9 * np.log1p((m**2).sum(-1) / 9) * on).sum(1) + ((np.einsum("kmu,ku->km", rows, x) - want(x)) ** 2).sum(1) + ((over * PULL) ** 2).max(1) + sum((np.clip(np.linalg.norm(v, axis=1) - TOP, 0, None) / 3) ** 2 for v, _, _ in speeds(x))
        if done is None: done = [x, cost, N]
        else: z = cost < done[1]; done = [np.where(z[:, None], x, done[0]), np.where(z, cost, done[1]), np.where(z[:, None, None], N, done[2])]
    return done[0], done[1], np.linalg.inv(done[2])

def calm(v): n = np.linalg.norm(v, axis=-1, keepdims=True); return DRAG * np.minimum(n, 40) * v * np.minimum(1, 40 / np.maximum(n, 1e-6))      # pull of the air, for speeds a ball can have

def solve(E, t, eye, tc, air, pull, want):
    """Where was the ball at time tc, and how did it move before and after? For many explanations at once.
    E (n, 2, 3), t (n,): what was seen, and when. tc (K,): the moment. air (K, 2): off the ground before it, after it?
    pull (K, m, 15), want (K, m): what each explanation expects of the unknowns, divided by how exactly it expects it.
    Unknowns: place (3), velocity before and after (3, 3), and the bend of each beyond gravity and air (3, 3).
    Returns them (K, 15), the misfit (K,), and how far each could be off (K, 15)."""
    K, n = len(tc), len(t); s = t[None] - tc[:, None]; late = s >= 0; up = np.where(late, air[:, 1:], air[:, :1]).astype(float); flat = np.stack([np.ones_like(up), np.ones_like(up), up], -1); I = np.eye(3)[None, None] * flat[..., None]; S = s[..., None, None]; b4, af = (~late)[..., None, None], late[..., None, None]; J = np.concatenate([I, I * S * b4, I * S * af, I * S**2 / 2 * b4, I * S**2 / 2 * af], -1); floor = np.array([0, 0, BALL]) * (1 - up)[..., None]; low = np.stack([np.ones_like(air), np.ones_like(air), air], -1).astype(float)
    fall = lambda x: up[..., None] * (np.array([0, 0, -G]) - calm(np.where(late[..., None], x[:, None, 6:9], x[:, None, 3:6]))) * s[..., None] ** 2 / 2 + floor; Z = np.zeros((K, 3, 15)); D = [Z.copy(), Z.copy()]; r = np.arange(3)
    for i, a in enumerate((3, 6)): D[i][:, r, a + r] = low[:, i]
    x, cost, C = fit(E, eye, J, fall, pull, lambda x: want, lambda x: [(x[:, a : a + 3] * low[:, i], D[i], 0.0) for i, a in enumerate((3, 6))], np.ones((K, n), bool)); cost = cost + 4 * air.sum(1)
    for i, (a, b) in enumerate(((3, 9), (6, 12))): push = (x[:, a : a + 2] * x[:, b : b + 2]).sum(1) / np.maximum(np.hypot(x[:, a], x[:, a + 1]), .5); cost += np.where(air[:, i], 0, np.clip(push - 1.5, 0, 9) ** 2)      # nothing speeds a rolling ball up
    return x, cost, np.sqrt(np.maximum(np.diagonal(C, axis1=1, axis2=2), 0))

def usual(air):
    """What every explanation expects: speeds a ball can have, a path that hardly bends, and a height that fits rolling or flying."""
    K = len(air); P, y = np.zeros((K, 13, 15)), np.zeros((K, 13)); i = np.arange(12); s = np.ones((K, 12)); s[:, :6] = 1 / 30
    for j in (0, 1): a = air[:, j]; s[:, 3 * j + 2] = np.where(a, 1 / 30, 1); s[:, 6 + 3 * j : 8 + 3 * j] = np.where(a, 1 / 1.5, 1 / 3)[:, None]
    P[:, i, i + 3] = s; both = air.all(1); P[:, 12, 2] = np.where(both, 1 / 6, 1 / .08); y[:, 12] = np.where(both, 1.5 / 6, BALL / .08); return P, y

def motion(E, F, a, b, eye, k=None):
    """Is this stretch of the path a roll or a flight? Returns None for fewer than three sightings."""
    k = np.arange(a, b + 1) if k is None else k; k = k[np.isfinite(E[k, 0, 0])]
    if len(k) < 3: return None
    air = np.array([[False, False], [True, True]]); t = F[k] / FPS; x, c, _ = solve(E[k], t, eye, np.full(2, t[0]), air, *usual(air)); i = int(c.argmin()); return dict(chi=float(c[i]), n=len(k), air=bool(i))

def join(E, F, P, eye, close, cfg=CFG):
    """Undo cuts that one roll or one flight explains as well as two. Judged on what was seen shortly before and after the cut. Then drop
    stubs: a few sightings around a kick that belong partly to the path before it and partly to the path after."""
    ok = np.isfinite(E[:, 0, 0]); own = lambda k: (motion(E, F, 0, 0, eye, k) or dict(chi=2.0 * len(k) + 3))["chi"]; L = [list(p) for p in P]
    def sides(a, b): k = np.arange(a[0], a[1] + 1); k = k[ok[k] & (F[k] >= F[a[1]] - cfg["window"])]; q = np.arange(b[0], b[1] + 1); return k, q[ok[q] & (F[q] <= F[b[0]] + cfg["window"])]
    def gain(i):                                            # what the cut between i and i + 1 is worth, beyond its price
        a, b = L[i], L[i + 1]
        if F[b[0]] - F[a[1]] > 25: return -1e9
        k, q = sides(a, b); m = motion(E, F, 0, 0, eye, np.r_[k, q]); return (cfg["near"] if close[a[1]] or close[b[0]] else cfg["cut"]) + own(k) + own(q) - m["chi"] if m else -1e9
    W = [gain(i) for i in range(len(L) - 1)]
    while W:
        i = int(np.argmax(W))
        if W[i] <= 0: break
        L[i : i + 2] = [[L[i][0], L[i + 1][1]]]; W.pop(i)
        for j in (i - 1, i):
            if 0 <= j < len(L) - 1: W[j] = gain(j)
    i = 1
    while i < len(L) - 1:
        a, m, b = L[i - 1 : i + 2]; k = np.arange(m[0], m[1] + 1); k = k[ok[k]]
        if len(k) <= 4 and F[m[1]] - F[m[0]] <= 8 and F[b[0]] - F[a[1]] <= 25:
            p, _ = sides(a, m); _, q = sides(m, b); r = np.r_[p, k, q]; tc = np.arange(F[a[1]], F[b[0]] + .01, .5) / FPS; air = np.array([[u, v] for u in (0, 1) for v in (0, 1)] * len(tc), bool); pull, want = usual(air); _, c, _ = solve(E[r], F[r] / FPS, eye, np.repeat(tc, 4), air, pull, want)
            if c.min() < own(p) + own(k) + own(q) + cfg["cut"]: L.pop(i); continue
        i += 1
    return [(a, b, motion(E, F, a, b, eye)) for a, b in L]

def limbs(t, cal):
    """Thirteen places on each body that a ball can touch: in the picture (T, 13, 2) and in space (T, 13, 3), at the depth where the person stands. Short gaps in the skeleton are filled."""
    B = t["body"][:, :, :2].astype(float); ok = np.isfinite(B[:, 0, 0]); f = t["frame"]; g = np.maximum.accumulate(np.where(ok, f, -99)); n = np.minimum.accumulate(np.where(ok, f, 10**9)[::-1])[::-1]; fill = ~ok & (n - g <= 8)
    if ok.any(): B[fill] = np.stack([np.interp(f[fill], f[ok], B[ok][:, i, j]) for i in range(17) for j in (0, 1)], 1).reshape(-1, 17, 2) if fill.any() else B[fill]
    m = lambda *i: B[:, list(i)].mean(1); S, H = m(5, 6), m(11, 12); U = np.stack([m(0, 1, 2, 3, 4), .75 * S + .25 * H, H, B[:, 9], B[:, 10], m(11, 13), m(12, 14), B[:, 13], B[:, 14], m(13, 15), m(14, 16), B[:, 15] + .12 * (B[:, 15] - B[:, 13]), B[:, 16] + .12 * (B[:, 16] - B[:, 14])], 1)
    d = cal.ray(np.nan_to_num(U).reshape(-1, 2)).reshape(U.shape[:2] + (3,)); a = d[..., :2] / np.linalg.norm(d[..., :2], axis=-1, keepdims=True); far = np.einsum("tj,tij->ti", t["xy"] - cal.cam, a); X = np.r_[cal.cam, cal.height] + d * (far / np.linalg.norm(d[..., :2], axis=-1))[..., None]; X[~np.isfinite(U[..., 0])] = np.nan; return U, X

class Bodies:
    """All bodies of a recording, by frame."""
    def __init__(self, T, cal):
        self.T = T; Q = [limbs(t, cal) for t in T]; self.U, self.X = [q[0] for q in Q], [q[1] for q in Q]; f = np.concatenate([t["frame"] for t in T]) if T else np.zeros(0, int); self.k = np.concatenate([np.full(len(t["frame"]), i) for i, t in enumerate(T)]) if T else f; o = np.argsort(f, kind="stable"); self.f, self.k = f[o], self.k[o]; self.u = np.concatenate(self.U)[o] if T else np.zeros((0, 13, 2)); self.h = np.concatenate([t["h"] for t in T])[o] if T else f
    def at(self, frame, uv):
        """Distance in player heights from a point in the picture to each body in this frame: list of (gap, track)."""
        a, b = np.searchsorted(self.f, [frame, frame + 1]); d = np.nan_to_num(np.linalg.norm(self.u[a:b] - uv, axis=2), nan=1e6).min(1) / self.h[a:b]; return list(zip(d.tolist(), self.k[a:b].tolist()))
    def when(self, k, t):
        """One body at the times t (n,): its thirteen places in the picture and in space. NaN when it is not there."""
        f = self.T[k]["frame"]; x = np.asarray(t) * FPS; i = np.clip(np.searchsorted(f, x), 1, len(f) - 1); a, b = f[i - 1], f[i]; w = np.clip((x - a) / (b - a), -1.0, 2.0)[:, None, None]; away = (x < f[0] - 3) | (x > f[-1] + 3) | (b - a > 8); U, X = (Y[k][i - 1] * (1 - w) + Y[k][i] * w for Y in (self.U, self.X)); U[away] = X[away] = np.nan; return U, X

def ahead(F, Z, k, t, count=6):
    """Where a stretch of path points at the times t (frames), in the picture, judging by its nearest sightings k, and how far off that may be, in pixels."""
    k = k[np.isfinite(Z[k, 0])]; o = np.abs(F[k][:, None] - t[None]).min(1).argsort(kind="stable")[:count]; k = np.sort(k[o]); x = F[k].astype(float); d = min(len(k) - 1, 1 if np.ptp(x) < 4 else 2) if len(k) > 1 else 0; q = np.polyfit(x - x.mean(), Z[k, :2], d) if d else Z[k, :2].mean(0)[None]; p = np.stack([np.polyval(q[:, i], t - x.mean()) for i in (0, 1)], 1); gap = np.maximum(np.maximum(x[0] - t, t - x[-1]), 0); return p, 1.0 + (1.0 if d else 4.0) * gap + .15 * gap**2 * (d > 1)

def explain(E, F, Z, a, b, bodies, eye, cfg=CFG):
    """What happened between two pieces of the path? a, b: (first row, last row) before and after. Returns every explanation, best first.
    A body part is worth trying when both the path before and the path after lead to it."""
    k = np.arange(max(a[0], a[1] - cfg["window"]), min(b[1], b[0] + cfg["window"]) + 1); k = k[np.isfinite(E[k, 0, 0])]; t = F[k] / FPS; g = np.arange(max(F[a[1]] - 3, F[a[0]]), min(F[b[0]] + 3, F[b[1]]) + .01, .5); before, sb = ahead(F, Z, np.arange(a[0], a[1] + 1), g); after, sa = ahead(F, Z, np.arange(b[0], b[1] + 1), g); near = {}
    for f in range(int(g[0]), int(g[-1]) + 2, 2):
        i = int(np.abs(g - f).argmin())
        for p in (before[i], after[i]):
            for d, w in bodies.at(f, p):
                if d < .8: near[w] = min(d, near.get(w, 9))
    KINDS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], bool); tc, air, pull, want, who, part, hold = [], [], [], [], [], [], []
    def add(x, kinds, rows, y, w, p): P, q = usual(kinds); n = len(kinds); tc.append(np.full(n, x)); air.append(kinds); R = np.zeros((n, 7, 15)); r = np.zeros((n, 7)); R[:, : len(rows)] = rows; r[:, : len(y)] = y; pull.append(np.concatenate([P, R], 1)); want.append(np.concatenate([q, r], 1)); who.extend([w] * n); part.extend([p] * n); H = np.zeros((3, 3)); H[: min(len(rows), 3)] = rows[:3, :3]; at = np.linalg.solve(H, y[:3]) if w >= 0 else np.r_[0, 0, .8 if w == -1 else BALL]; hold.extend([(H, at)] * n)
    for i in sorted(near, key=near.get)[:5]:
        U, X = bodies.when(i, g / FPS); h = np.median(bodies.T[i]["h"]); e = sum((np.linalg.norm(U - p[:, None], axis=2) / (.12 * h + q[:, None])) ** 2 for p, q in ((before, sb), (after, sa))) + HAND; e = np.where(np.isfinite(e), e, 1e9)
        for _ in range(4):                                  # the best few, each at another moment or another part
            x, j = np.unravel_index(int(e.argmin()), e.shape)
            if e[x, j] > 60: break
            P = X[x, j]; o = P[:2] - eye[:2]; o = o / np.linalg.norm(o); rows = np.zeros((3, 15)); rows[0, :2] = o / (.5 if j > 6 else .9); rows[1, :2] = np.array([-o[1], o[0]]) / .25; rows[2, 2] = 1 / .25; add(g[x] / FPS, KINDS, rows, rows[:, :3] @ P, i, j); e[max(0, x - 1) : x + 2, j] = 1e9
    for x in g[:: max(1, len(g) // 7)] / FPS:
        add(x, KINDS, np.eye(15)[2:3] / 1.2, np.array([.8 / 1.2]), -1, -1)                              # nobody: any place at the height of a body, but it costs
        R = np.zeros((6, 15)); y = np.zeros(6); R[0, 2] = 1 / .04; y[0] = BALL / .04                      # a bounce: on the ground, keeping most of its speed along it, losing some of its height
        for j in (0, 1): R[1 + j, 6 + j] = 1 / 2.0; R[1 + j, 3 + j] = -.8 / 2.0
        R[3, 8] = 1 / 1.5; R[3, 5] = .55 / 1.5; add(x, KINDS[3:], R, y, -2, -1); Q = R.copy(); Q[3] = 0; add(x, KINDS[2:3], Q, y, -2, -1)
    tc, air, pull, want, who, part = np.concatenate(tc), np.concatenate(air), np.concatenate(pull), np.concatenate(want), np.array(who), np.array(part); x, c, _ = solve(E[k], t, eye, tc, air, pull, want); price = np.where(who == -1, cfg["nobody"], np.where((part == 3) | (part == 4), HAND[3], 0)); c = c + price; out = []
    for w in np.unique(who): i = np.flatnonzero(who == w); i = i[c[i].argmin()]; out.append(dict(who=int(w), cost=float(c[i]), t=float(tc[i]), limb=int(part[i]), ball=x[i, :3], place=hold[i][1], hold=hold[i][0], price=float(price[i])))
    return sorted(out, key=lambda o: o["cost"])

def leg(E, t, eye, air, t0, p0, w0, t1, p1, w1):
    """One roll or flight between two explained ends, for many pairs of ends at once. air (K,), times t0, t1 (K,), places p0, p1 (K, 3),
    and how exactly each place is known, w0, w1 (K, 3, 3). Returns misfit (K,), velocity leaving (K, 3) and arriving (K, 3), and how far each could be off."""
    K, n = len(t0), len(t); up = air.astype(float); flat = np.stack([np.ones(K), np.ones(K), up], 1); s = t[None] - t0[:, None]; T = np.maximum(t1 - t0, .02); on = (s > -.01) & (t[None] < t1[:, None] + .01); I = np.eye(3)[None] * flat[:, None]; at = lambda q: np.concatenate([np.broadcast_to(I, (K, 3, 3)), I * q[:, None, None], I * q[:, None, None] ** 2 / 2], -1); S = s[..., None, None]; J = np.concatenate([np.broadcast_to(I[:, None], (K, n, 3, 3)), I[:, None] * S, I[:, None] * S**2 / 2], -1); floor = np.stack([0 * up, 0 * up, BALL * (1 - up)], 1)
    q = np.where(air[:, None], np.array([1 / 30] * 3 + [1 / 1.5, 1 / 1.5, 1.0]), np.array([1 / 30] * 2 + [1] + [1 / 3, 1 / 3, 1.0])); pr = np.zeros((K, 6, 9)); pr[:, np.arange(6), np.arange(3, 9)] = q; rows = np.concatenate([w0 @ at(0 * T), w1 @ at(T), pr], 1); pullg = lambda x: up[:, None] * (np.array([0, 0, -G]) - calm(x[:, 3:6] + (x[:, 6:9] - np.array([0, 0, G])) * T[:, None] / 2 * up[:, None]))
    want = lambda x: np.concatenate([np.einsum("kij,kj->ki", w0, p0 - floor), np.einsum("kij,kj->ki", w1, p1 - floor - pullg(x) * T[:, None] ** 2 / 2), np.zeros((K, 6))], 1); out, end = np.concatenate([np.zeros((K, 3, 3)), I, np.zeros((K, 3, 3))], -1), np.concatenate([np.zeros((K, 3, 3)), I, I * T[:, None, None]], -1); go = lambda x: [(np.einsum("kij,kj->ki", out, x), out, 0.0)] + [(np.einsum("kij,kj->ki", end, x) + p, end, p) for p in (pullg(x) * T[:, None],)]
    x, cost, C = fit(E, eye, J, lambda x: pullg(x)[:, None] * (s**2 / 2)[..., None] + floor[:, None], rows, want, go, on, again=True); (v0, _, _), (v1, _, _) = go(x); push = (x[:, 3:5] * x[:, 6:8]).sum(1) / np.maximum(np.hypot(x[:, 3], x[:, 4]), .5); cost = cost + 4 * air + np.where(air, 0, np.clip(push - 1.5, 0, 9) ** 2); off = lambda D: np.sqrt(np.maximum(np.einsum("kij,kjl,kil->ki", D, C, D), 0)); return cost, v0, v1, off(out), off(end)

def bounce(v, dv, w, dw, flew, rolls):
    """How unlike a bounce: velocity arriving v (dv: how far it could be off) and leaving w. Only a falling ball bounces. It keeps most of its speed along the ground and loses some of its height. rolls: it stays down."""
    c = (((w[..., :2] - .8 * v[..., :2]) ** 2) / (4 + dw[..., :2] ** 2 + dv[..., :2] ** 2)).sum(-1); return c + np.where(rolls, 0, (w[..., 2] + .55 * v[..., 2]) ** 2 / (2.25 + dw[..., 2] ** 2 + dv[..., 2] ** 2)) + np.clip(v[..., 2] + 1, 0, 9) ** 2 * 4 + np.where(flew, 0, 40)

def chain(E, F, K, X, eye, doubt=4.0):
    """Choose one explanation for every change of a stretch, so that each roll or flight fits both of its ends. K: pieces, X[i]: explanations of the change after piece i.
    Returns for every change the chosen explanation, its chance, and the ball's velocity before and after."""
    n = len(X); none = dict(t=None, place=np.r_[0, 0, 1.0], hold=np.diag([1e-3, 1e-3, .25]), price=0.0, who=-1); X = [[none]] + X + [[none]]; W, V = [], []
    for i in range(n + 1):
        a, b = K[i][:2]; k = np.arange(K[i - 1][1] if i else a, (K[i + 1][0] if i < n else b) + 1); k = k[np.isfinite(E[k, 0, 0])]; P, Q = X[i], X[i + 1]; S = [(p["t"] if p["t"] else F[a] / FPS, p["place"], p["hold"] / 2**.5, q["t"] if q["t"] else F[b] / FPS, q["place"], q["hold"] / 2**.5) for p in P for q in Q]; m = len(S); g = leg(E[k], F[k] / FPS, eye, np.r_[np.zeros(m, bool), np.ones(m, bool)], *(np.array([z[j] for z in S] * 2) for j in range(6))); c = g[0].reshape(2, m); j = c.argmin(0) * m + np.arange(m); short = np.array([z[3] - z[0] < .03 for z in S]); best = c.min(0); poor = max(1.0, best.min() / max(2.0 * len(k), 6.0)); W.append((best / poor + 30 * short).reshape(len(P), len(Q))); V.append([z[j].reshape(len(P), len(Q), 3) for z in g[1:]] + [(j >= m).reshape(len(P), len(Q))])
    def turn(i):                                            # cost of the change X[i], for every explanation before it, of it, and after it
        c = np.tile(np.array([o["price"] for o in X[i]])[None, :, None], (len(X[i - 1]), 1, len(X[i + 1])))
        for v, o in enumerate(X[i]):
            if o["who"] == -2: c[:, v] += bounce(V[i - 1][1][:, v][:, None], V[i - 1][3][:, v][:, None], V[i][0][v][None], V[i][2][v][None], V[i - 1][4][:, v][:, None], ~V[i][4][v][None])
        return c
    M = [turn(i) for i in range(1, n + 1)]; f, bk, A = W[0], [], [W[0]]; soft = lambda c, ax: -np.logaddexp.reduce(-c / doubt, axis=ax) * doubt
    for i in range(n): c = f[:, :, None] + M[i] + W[i + 1][None]; bk.append(c.argmin(0)); f = c.min(0); A.append(soft(A[-1][:, :, None] + M[i] + W[i + 1][None], 0))
    B = [np.zeros_like(W[n])]
    for i in range(n - 1, -1, -1): B.append(soft(M[i] + W[i + 1][None] + B[-1][None], 2))
    B = B[::-1]; u, v = np.unravel_index(int(f.argmin()), f.shape); pick = [v, u]
    for b in bk[::-1]: pick.append(int(b[pick[-1], pick[-2]]))
    pick = pick[::-1]; out = []
    for i in range(1, n + 1): c = soft(A[i - 1] + B[i - 1], 0); p = np.exp(-(c - c.min()) / doubt); p /= p.sum(); u, v, w = pick[i - 1 : i + 2]; l, r = V[i - 1], V[i]; out.append(dict(X[i][v], chance=float(p[v]), others=[(o["who"], float(q)) for o, q in zip(X[i], p)], before=l[1][u, v], before_off=l[3][u, v], after=r[0][v, w], after_off=r[2][v, w], air=(bool(l[4][u, v]), bool(r[4][v, w]))))
    return out

STRIKE, NAMED = np.array([11.0, 11.0, 15.0]), .94        # travel, lift, closeness: their balance comes from 31 labelled shots and 50 receptions judged by eye (training/fit_chances.py); NAMED is how often a sure leg carries the right name
def feet(t, x, ball):
    """Which foot plays the ball? The one that travels while the other stands, that was lifted before, and that is closest to the ball.
    ball(u): the ball's place in the picture u frames after the touch. Returns right leg less left leg for each of the three, in player heights: travel of the ankle from the frame before to the frame after,
    greatest height above the ground in the four frames before, and closeness of shin and foot to the ball on average over those three frames."""
    f = t["frame"]; w = np.flatnonzero((f >= x * FPS - 8) & (f <= x * FPS + 8) & np.isfinite(t["body"][:, 15, 0]))
    if len(w) < 2: return np.zeros(3)
    B, h = t["body"][w][:, :, :2], np.median(t["h"][w]); at = lambda i, u: np.array([np.interp(x * FPS + u, f[w], B[:, i, d]) for d in (0, 1)]); out = []
    for knee, ankle in ((13, 15), (14, 16)):
        near = []
        for u in (-1, 0, 1): a, b, p = at(knee, u), at(ankle, u), ball(u); b = b + .12 * (b - a); s = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1); near.append(np.linalg.norm(p - a - s * (b - a)))
        out.append((np.linalg.norm(at(ankle, 1) - at(ankle, -1)), -min(at(ankle, -d)[1] for d in (1, 2, 3, 4)), -np.mean(near)))
    return (np.array(out[1]) - np.array(out[0])) / h

CLEAR = np.array([-3.8, .38, .46, .88, 1.8, 1.0, .79])    # what makes a found touch true: fitted on sixteen minutes of labelled play (training/fit_chances.py)
def clues(chance, alone, seen, score, leg, same=False):
    """What says whether a touch happened and was this player's. The choice between explanations knows only the ones it was given; this adds how far away the next body was (player heights, up to 1),
    the share of the frames around the touch in which the ball was seen, how strongly, whether a leg played it, since a ball at chest height often just passes a body, and whether the touch before or after it was by the same player."""
    c = np.clip(chance, 0, .995); return np.array([1, np.log((c + .005) / (1.005 - c)), min(alone, 1), seen, score, leg, same], float)
def honest(x): return float(1 / (1 + np.exp(-CLEAR @ x)))

def contacts(E, F, Z, L, bodies, cal, cfg=CFG):
    """Every change of motion: what made it, how sure that is, and the ball before and after. run: changes with the same number belong to one stretch in which the ball was never lost for a second or more."""
    eye = np.r_[cal.cam, cal.height]; K = [l for l in L if l[2]]; out = []; i = 0
    while i < len(K) - 1:
        j = i; X = []                                       # a stretch without a gap of a second or more, in which too much could have happened
        while j < len(K) - 1 and F[K[j + 1][0]] - F[K[j][1]] <= 25 and len(X) < 60: X.append(explain(E, F, Z, K[j][:2], K[j + 1][:2], bodies, eye)); j += 1
        if not X: i += 1; continue
        for q, o in enumerate(chain(E, F, K[i : j + 1], X, eye)):
            a, b = K[i + q], K[i + q + 1]; dv = float(np.linalg.norm(o["after"] - o["before"])); c = dict(o, change=dv, first=int(F[a[1]]), last=int(F[b[0]]), seen=(a[2]["n"], b[2]["n"]), run=i, track=None, part={-1: "nobody", -2: "ground"}.get(o["who"], ""), side="", side_sure=0.0)
            if o["who"] >= 0:
                t = bodies.T[o["who"]]; r = int(np.abs(t["frame"] - o["t"] * FPS).argmin()); n = LIMBS[o["limb"]]; c |= dict(track=o["who"], row=r, part=n.split()[-1], uv=cal.see(o["ball"])[0]); m = int(round(o["t"] * FPS)); w = Z[max(0, m - F[0] - 6) : m - F[0] + 7]; w = w[np.isfinite(w[:, 0]), 2]; c["clues"] = clues(o["chance"], min((d for d, k in bodies.at(m, c["uv"]) if k != o["who"]), default=9), len(w) / 13, float(np.median(w)) if len(w) else 0, o["limb"] > 8)
                if o["limb"] > 6: k = np.flatnonzero(np.isfinite(Z[:, 0]) & (np.abs(F - m) <= 8)); z = feet(t, o["t"], (lambda u: np.array([np.interp(o["t"] * FPS + u, F[k], Z[k, d]) for d in (0, 1)])) if len(k) else (lambda u: c["uv"])); p = 1 / (1 + np.exp(-z @ STRIKE)); s = min(t["side_legs"][r], NAMED); p = p * s + (1 - p) * (1 - s); c |= dict(side="right" if p > .5 else "left", side_sure=float(max(p, 1 - p)), z=z)
                elif " " in n: c |= dict(side=n.split()[0], side_sure=float(t["side_torso" if o["limb"] < 5 else "side_legs"][r]))
            if not (o["who"] == -1 and dv < cfg["small"]): out.append(c)              # no cause and hardly any change: there was nothing
        i = max(j, i + 1)
    for i, c in enumerate(out):
        if c["track"] is not None: c["clues"][-1] = any(o["track"] == c["track"] and abs(o["t"] - c["t"]) < 2 for o in out[max(0, i - 1) : i] + out[i + 1 : i + 2]); c["chance"] = honest(c["clues"])
    return out

def read_match(R, cal):
    """Everything above in one go. Returns the bodies, the ball's path, its pieces, and the contacts."""
    from .bodies import gather, join as join_bodies, settle
    T = [settle(t) for t in gather(R, join_bodies(R), cal.cam)]; B = Bodies(T, cal); F, Z = path(R, cal, B); full = np.full((int(F[-1] - F[0]) + 1, 3), np.nan); full[F - F[0]] = Z; F = np.arange(F[0], F[0] + len(full)); close = np.array([np.isfinite(z[0]) and min((d for d, _ in B.at(f, z[:2])), default=9) < CFG["reach"] for f, z in zip(F, full)]); E = sight(full, cal); L = join(E, F, pieces(F, full, close), np.r_[cal.cam, cal.height], close); return T, F, full, L, contacts(E, F, full, L, B, cal)
