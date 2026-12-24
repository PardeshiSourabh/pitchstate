"""An invented passage of play, where who touched the ball, when, with which foot and how hard is known exactly."""
import numpy as np
from conftest import body, frame
from pitchstate import touches
from pitchstate.bodies import FPS
BLUE, WHITE, G = (.1, .2, .7), (.9, .9, .9), 9.81
def play(cal, men, events, end, rng, clutter=(), rests=True):
    """men: {name: (place, facing, colour)}. events: list of (second, name, foot, where the ball is then, speed upwards after it). Between two events the ball rolls or flies.
    Whoever plays the ball lifts that foot behind them first and swings it to the ball."""
    R = []; far = [((-30, -25), 0, WHITE), ((30, -28), 3, BLUE), ((-35, 20), 0, BLUE), ((35, 22), 3, WHITE)]
    def ball(t):
        k = [i for i, e in enumerate(events) if e[0] <= t]
        if not k: return np.asarray(events[0][3], float)
        i = k[-1]; a = events[i]; b = events[i + 1] if i + 1 < len(events) else None; p = np.asarray(a[3], float)
        if b is None: return p
        s, h = t - a[0], b[0] - a[0]; q = p + (np.asarray(b[3], float) - p) * s / h; q[2] = p[2] + a[4] * s - G * s * s / 2 if a[4] else touches.BALL; return q
    for f in range(int(end * FPS)):
        t = f / FPS; P = []
        for n, (p, face, c) in men.items():
            reach = {}
            for e in events:
                if e[1] == n and e[2] and -.24 <= t - e[0] <= .2: u = t - e[0]; d = np.array([np.cos(face), np.sin(face)]); s = 1 if e[2] == "right" else -1; home = np.array(p) + s * .11 * np.array([-np.sin(face), np.cos(face)]); way = np.interp(u, [-.24, -.12, 0, .2], [0, -1, 0, 0]); at = home + (np.asarray(e[3][:2]) - d * .12 - home) * np.interp(u, [-.12, 0, .2], [0, 1, 0]) + d * .45 * way; reach[e[2]] = np.r_[at, .09 + .3 * -way]
            P.append((body(p, face, reach=reach), face, c))
        P += [(body(p, a), a, c) for p, a, c in far]; b = [(ball(t), .92)]; b += [(q, .3) for q in clutter]; b += [(P[i][0][15 + i % 2], .06) for i in range(len(P)) if rng.uniform() < .3]; R.append((f, frame(cal, P, b, rng)))
    return R
def found(R, cal): T, F, Z, L, C = touches.read_match(touches.spots(R), cal); return T, F, Z, C, [c for c in C if c["track"] is not None and c["chance"] > .35]
who = lambda T, c, men: min(men, key=lambda n: np.linalg.norm(T[c["track"]]["xy"][c["row"]] - men[n][0]))
MEN = dict(a=((-10.0, 0.0), .1, BLUE), b=((6.0, 2.0), np.pi, BLUE), c=((9.0, -9.0), 2.0, BLUE))
def test_a_pass_a_first_touch_and_a_pass_on(dome):
    E = [(1.0, "a", "right", (-9.6, .1, .11), 0), (2.6, "b", "right", (5.6, 1.9, .11), 0), (3.3, "b", "right", (4.8, 1.6, .11), 0), (4.4, "c", "left", (8.8, -8.5, .11), 0)]; T, F, Z, C, B = found(play(dome, MEN, E, 5.2, np.random.default_rng(0), clutter=[(0, 20, 0)]), dome)
    for t, n, foot, at, _ in E: near = [c for c in B if abs(c["t"] - t) < .1]; assert near and who(T, near[0], MEN) == n, (t, n, [(round(c["t"], 2), who(T, c, MEN)) for c in B]); assert np.linalg.norm(near[0]["ball"][:2] - at[:2]) < .6
    kick = next(c for c in B if abs(c["t"] - 1) < .1); trap = next(c for c in B if abs(c["t"] - 2.6) < .1); assert abs(np.linalg.norm(kick["after"]) - 9.6) < 1 and abs(np.linalg.norm(trap["before"]) - 9.6) < 1 and abs(np.linalg.norm(trap["after"]) - 1.2) < .8 and not trap["air"][0] and kick["run"] == trap["run"]
    assert kick["part"] == "foot" and kick["side"] == "right" and kick["side_sure"] > .6
def test_a_chip_that_bounces(dome):
    T0, up = 1.0, 6.0; land = T0 + (up + np.sqrt(up * up)) / G; v = 13.0; x = lambda t: -9.6 + v * (t - T0); hop = 3.3; T1 = land + 2 * hop / G; E = [(T0, "a", "right", (-9.6, 0, .11), up), (land, "", "", (x(land), 0, .11), hop), (T1, "b", "right", (x(land) + .8 * v * (T1 - land), 0, .11), 0), (T1 + 1.5, "c", "left", (14.0, -8.6, .11), 0)]
    men = dict(a=((-10.0, 0.0), 0, BLUE), b=((E[2][3][0] + .3, 0.0), np.pi, BLUE), c=((14.3, -9.0), 2.0, BLUE)); T, F, Z, C, B = found(play(dome, men, E, T1 + 2, np.random.default_rng(1)), dome); drop = [c for c in C if c["part"] == "ground" and abs(c["t"] - land) < .1]
    assert drop and abs(drop[0]["ball"][0] - E[1][3][0]) < 1.2 and drop[0]["air"] == (True, True); kick = [c for c in B if abs(c["t"] - T0) < .1]; assert kick and kick[0]["air"][1] and abs(kick[0]["after"][2] - up) < 1.5
def test_a_ball_that_runs_past_a_player_was_not_touched(dome):
    E = [(1.0, "a", "right", (-9.6, .1, .11), 0), (3.0, "c", "left", (8.8, -3.0, .11), 0)]; men = dict(a=MEN["a"], b=((0.0, -2.6), np.pi / 2, WHITE), c=((9.0, -3.5), 2.0, BLUE)); T, F, Z, C, B = found(play(dome, men, E, 3.8, np.random.default_rng(2)), dome); assert not [c for c in B if who(T, c, men) == "b"]
def test_the_path_leaves_out_marks_and_shoes(dome):
    E = [(1.0, "a", "right", (-9.6, .1, .11), 0), (2.6, "b", "right", (5.6, 1.9, .11), 0)]; T, F, Z, C, B = found(play(dome, MEN, E, 3.2, np.random.default_rng(3), clutter=[(0, 20, 0), (3, -20, 0)]), dome); roll = (F > 28) & (F < 62) & np.isfinite(Z[:, 0]); true = dome.exact(np.stack([np.r_[np.array([-9.6, .1]) + np.array([15.2, 1.8]) * (f / 25 - 1) / 1.6, .11] for f in F[roll]])); assert roll.sum() > 30 and np.linalg.norm(Z[roll, :2] - true, axis=1).max() < 3
def test_the_foot_that_strikes(dome):
    for foot in ("left", "right"):
        E = [(1.0, "a", foot, (-9.6, .1, .11), 0), (2.6, "b", "right", (5.6, 1.9, .11), 0)]; T, F, Z, C, B = found(play(dome, dict(MEN, a=((-10.0, 0.0), -.6, BLUE)), E, 3.0, np.random.default_rng(4)), dome); k = [c for c in B if abs(c["t"] - 1) < .1]; assert k and k[0]["side"] == foot, (foot, k[0]["side"], k[0]["side_sure"], k[0]["z"])
def test_nothing_seen_nothing_found(dome):
    R = [(f, frame(dome, [(body((0, 0), 0), 0, BLUE)])) for f in range(40)]; T, F, Z, C, B = found(R, dome); assert not C and np.isnan(Z[:, 0]).all()
