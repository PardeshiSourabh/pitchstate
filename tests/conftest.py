import numpy as np, pytest
from pitchstate.calib import Calibration, STEP

class Flat(Calibration):
    """A simple tilted camera, so tests need no video."""
    def __init__(s):
        W, H = 4096, 704; gx, gy = np.meshgrid(np.arange(-60, 60.5, .5), np.arange(-42, 42.5, .5)); s.q = np.array([0.0, 90.0]); d = 90 - gy; inv = np.stack([2048 + gx * 2050 / d, 20 + 40000 / (d + 8)], -1)
        U, V = np.meshgrid(np.arange(0, W + STEP, STEP), np.arange(0, H + STEP, STEP)); dd = 40000 / np.maximum(V - 20, 1) - 8; g = np.stack([(U - 2048) * dd / 2050, 90 - dd], -1); g[(np.abs(g[..., 0]) > 60) | (np.abs(g[..., 1]) > 42)] = np.nan
        super().__init__(g.astype(np.float32), inv.astype(np.float32), s.q, (W, H), 7.6)

@pytest.fixture(scope="session")
def cal(): return Flat()

@pytest.fixture(scope="session")
def lineup():
    out = []
    for t in (0, 1):
        for i in range(11): x = -48 if i == 0 else -40 + 7 * (i % 5 + 1); out.append(dict(name=f"{('home', 'away')[t]}-{i + 1}", shirt=i + 1, team=t, gk=i == 0, x=float(x if t == 0 else -x), y=float(-26 + 5.2 * i)))
    return out

def observe(cal, P, team, ball=None, rng=None, hide=()):
    """What the perception stage would say about players standing at P."""
    rng = rng or np.random.default_rng(0); k = np.array([i for i in range(len(P)) if i not in hide], int); u = cal.to_pixel(P[k]) + rng.normal(0, .5, (len(k), 2)); h = 1.75 * cal.scale(P[k]); box = np.c_[u[:, 0] - h * .2, u[:, 1] - h, u[:, 0] + h * .2, u[:, 1]].astype(np.float32); col = np.where(team[k][:, None] == 0, [[.1, .2, .7] * 2], [[.9, .9, .9] * 2]).astype(np.float32)
    b = np.zeros((0, 5), np.float32) if ball is None else np.r_[cal.to_pixel(cal.cam + (np.array([ball]) - cal.cam) * cal.height / (cal.height - .11))[0], .9, ball][None].astype(np.float32)          # the middle of a ball on the grass is .11 m up, so it is seen in front of a point a little further away
    return dict(box=box, conf=np.full(len(k), .9, np.float32), xy=cal.to_pitch(u).astype(np.float32), facing=np.zeros(len(k), np.float32), sure=np.full(len(k), 20, np.float32), colour=col, who=np.zeros((len(k), 149), np.float16), ball=b)

class Dome(Calibration):
    """A wide camera that knows where every pixel points, turned a little to one side, so that upright people lean in its picture."""
    W, H, F, UP = 3840, 1080, 1400.0, 380
    def __init__(s, roll=.05):
        c, q = np.cos(roll), np.sin(roll); s.turned = np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]]); s.cam, s.height = np.array([0.0, 50.0]), 7.5; U, V = np.meshgrid(np.arange(0, s.W + STEP, STEP), np.arange(0, s.H + STEP, STEP)); a, e = (U - s.W / 2) / s.F, (s.UP - V) / s.F
        d = np.stack([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)], -1) @ s.turned.T; far = 7.5 / np.maximum(-d[..., 2], 1e-3); g = s.cam + d[..., :2] * far[..., None]; g[(d[..., 2] > -.02) | (np.abs(g[..., 0]) > 60) | (np.abs(g[..., 1]) > 42)] = np.nan
        x, y = np.meshgrid(np.arange(-60, 60.5, .5), np.arange(-42, 42.5, .5)); super().__init__(g.astype(np.float32), s.exact(np.stack([x, y, 0 * x], -1)).astype(np.float32), s.cam, (s.W, s.H), 7.5); s._rays = d
    def exact(s, P): d = (np.asarray(P, float) - np.r_[s.cam, s.height]) @ s.turned; d = d / np.linalg.norm(d, axis=-1, keepdims=True); return np.stack([s.W / 2 + s.F * np.arctan2(d[..., 0], -d[..., 1]), s.UP - s.F * np.arcsin(d[..., 2])], -1)

@pytest.fixture(scope="session")
def dome(): return Dome()

def body(p, face, step=0.0, reach=None):
    """A figure of 1.75 m at p, facing that way: 17 points in space. step: how far the right foot is ahead of the left. reach: {"left" or "right": where that ankle is instead}."""
    f, r, up = np.array([np.cos(face), np.sin(face), 0]), np.array([-np.sin(face), np.cos(face), 0]), np.array([0, 0, 1.0]); at = lambda a, b, h: np.r_[p, 0] + a * f + b * r + h * up; B = [at(.1, 0, 1.62), at(.08, -.03, 1.66), at(.08, .03, 1.66), at(0, -.08, 1.63), at(0, .08, 1.63)]
    for w, h in ((.2, 1.45), (.25, 1.15), (.27, .9), (.11, .93)): B += [at(0, -w, h), at(0, w, h)]
    legs = [np.asarray((reach or {}).get(n), float) if n in (reach or {}) else at(k * step / 2, k * .11, .09) for n, k in (("left", -1), ("right", 1))]; knees = [(B[11 + i] + a) / 2 + .06 * f for i, a in enumerate(legs)]; return np.array(B + knees + legs)

def frame(cal, people, balls=(), rng=None, noise=.3):
    """What a recording holds for one frame. people: list of (points in space, facing, shirt colour). balls: list of (place in space, score)."""
    rng = rng or np.random.default_rng(0); B = np.array([b for b, _, _ in people]); n = len(B); uv = cal.exact(B) + rng.normal(0, noise, (n, 17, 2)); top = cal.exact(np.c_[B[:, 5:7, :2].mean(1), np.full(n, 1.75)]); low = cal.exact(np.c_[B[:, 15:17, :2].mean(1), np.zeros(n)]); h = low[:, 1] - top[:, 1]; box = np.c_[np.minimum(uv[..., 0].min(1), top[:, 0]) - 1, top[:, 1], np.maximum(uv[..., 0].max(1), top[:, 0]) + 1, low[:, 1]]
    b = np.array([np.r_[cal.exact(np.asarray(q, float)) + rng.normal(0, noise, 2), s] for q, s in balls]).reshape(-1, 3); return dict(box=box.astype(np.float32), conf=np.full(n, .9, np.float32), xy=cal.stand(box).astype(np.float32), pose=np.dstack([uv, np.full((n, 17), .9)]).astype(np.float32), spread=np.full((n, 17), 1.0, np.float32), belief=np.tile([.8, .1], (n, 1)).astype(np.float32), facing=np.array([a for _, a, _ in people], np.float32), sure=np.full(n, 20, np.float32), colour=np.array([np.tile(c, 2) for _, _, c in people], np.float32), who=np.zeros((n, 149), np.float16), ball=np.c_[b, cal.to_pitch(b[:, :2])].astype(np.float32))
