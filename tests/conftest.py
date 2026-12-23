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
    b = np.zeros((0, 5), np.float32) if ball is None else np.r_[cal.to_pixel(np.array([ball]))[0], .9, ball][None].astype(np.float32)
    return dict(box=box, conf=np.full(len(k), .9, np.float32), xy=cal.to_pitch(u).astype(np.float32), facing=np.zeros(len(k), np.float32), sure=np.full(len(k), 20, np.float32), colour=col, who=np.zeros((len(k), 149), np.float16), ball=b)
