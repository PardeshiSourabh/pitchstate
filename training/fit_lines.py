"""Fit a camera to the painted lines and the goal frames, starting from the hand-marked points.

fit_lines.py MATCH...   writes data/cams/lines/MATCH.npz

The hand marks are good to a few pixels, and on the far side one pixel is almost a metre. The lines are visible to a
fraction of a pixel. The goal frames stand 2.44 m high, and only something off the ground can tell where the camera is.
A lens model does most of the work, and one smooth bend of the picture takes up what the stitching did.
"""
import sys
from pathlib import Path
import cv2, numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from pitchstate.calib import STEP, Calibration, load_points
LINE, POST = .12, .12                                     # widths in metres; distances on a pitch are measured to the outer edges
L, W = 52.5 - LINE / 2, 34 - LINE / 2

def markings():
    """Every painted line and both goal frames as (name, points (n, 3): x, y, height)."""
    at = lambda a, b, n: np.array(a, float) + np.linspace(0, 1, n)[:, None] * (np.array(b, float) - a); flat = lambda p: np.c_[p, np.zeros(len(p))]; M = [("far touchline", at((-L, -W), (L, -W), 200)), ("near touchline", at((-L, W), (L, W), 200)), ("halfway line", at((0, -W), (0, W), 120))]; a = np.linspace(0, 2 * np.pi, 160); r = 9.15 - LINE / 2; M.append(("centre circle", np.c_[r * np.cos(a), r * np.sin(a)]))
    for s, n in ((-1, "left"), (1, "right")):
        M.append((n + " goal line", at((s * L, -W), (s * L, W), 140)))
        for d, h, k in ((16.5, 20.16, "penalty area"), (5.5, 9.16, "goal area")): x, y = s * (52.5 - d + LINE / 2), h - LINE / 2; M += [(f"{n} {k}", at((s * L, -y), (x, -y), 40)), (f"{n} {k}", at((x, -y), (x, y), 80)), (f"{n} {k}", at((x, y), (s * L, y), 40))]
        c = s * (52.5 - 11); a = np.linspace(-np.pi, np.pi, 240); p = np.c_[c - s * r * np.cos(a), r * np.sin(a)]; M.append((n + " arc", p[np.abs(p[:, 0]) < 52.5 - 16.5 - .1]))
    M = [(n, flat(p)) for n, p in M]
    for s, n in ((-1, "left"), (1, "right")): y, z = 3.66 + POST / 2, 2.44 + POST / 2; M += [(n + " post", at((s * L, q * y, .15), (s * L, q * y, z), 30)) for q in (-1, 1)] + [(n + " bar", at((s * L, -y, z), (s * L, y, z), 60))]
    return M

TURN = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0.0]])        # pitch axes to camera axes: right, down, ahead
SCALE = np.r_[.3, .3, .3, .01, .01, .01, 10, 10, 10, .01, .01, .01, .01, .01]
class Lens:
    """Where a point in space appears. The picture is a panorama: across it goes the angle to the side, down it the angle down, seen by a
    camera tilted towards the pitch. That takes 14 numbers: eye (3), turn (3), centre (2), size, aspect, bend of each angle (1 + 3). Then one smooth bend of the picture."""
    def __init__(self, p, size, knots=(11, 5)):
        self.p, self.size, self.k = np.array(p, float), size, []
        for n, s in zip(knots, size): h = (s + 400) / n; self.k.append(np.arange(-3, n + 4) * h - 200)
        self.n = [len(k) - 4 for k in self.k]; self.c = np.zeros((self.n[0] * self.n[1], 2))
    @staticmethod
    def down(e, p): return e * (1 + p[11] * e + p[12] * e**2 + p[13] * e**3)
    def straight(self, X, p=None):
        p = self.p if p is None else p; c = (X - p[:3]) @ (cv2.Rodrigues(p[3:6])[0] @ TURN).T; a, e = np.arctan2(c[:, 0], c[:, 2]), np.arctan2(c[:, 1], np.hypot(c[:, 0], c[:, 2])); return np.c_[p[6] + p[8] * a * (1 + p[10] * a**2), p[7] + p[8] * p[9] * self.down(e, p)]
    def basis(self, q):
        B = [BSpline.design_matrix(np.clip(q[:, i], k[3] + 1e-6, k[-4] - 1e-6), k, 3).toarray() for i, k in enumerate(self.k)]; return (B[0][:, :, None] * B[1][:, None, :]).reshape(len(q), -1)
    def __call__(self, X): q = self.straight(X); return q + self.basis(q) @ self.c
    @property
    def eye(self): return self.p[:3]
    def rays(self, uv):
        """The other way: pixels to directions x, y, up."""
        p, q = self.p, uv.copy()
        for _ in range(15): q = uv - self.basis(q) @ self.c
        g = np.linspace(-1.8, 1.8, 7201); a = np.interp((q[:, 0] - p[6]) / p[8], g * (1 + p[10] * g**2), g); g = np.linspace(-.6, 1.0, 6401); y = self.down(g, p); k = np.r_[True, np.diff(np.maximum.accumulate(y)) > 0]; e = np.interp((q[:, 1] - p[7]) / p[8] / p[9], y[k], g[k]); d = np.c_[np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]; return d @ (cv2.Rodrigues(p[3:6])[0] @ TURN)

def begin(xy, uv, size):
    """The 14 numbers from the hand marks alone."""
    w, h = size; X = np.c_[xy, np.zeros(len(xy))]; R = []
    for tilt in (.2, .35):
        for y, z in ((45, 7), (52, 9), (60, 14)):
            p0 = np.r_[0, y, z, tilt, 0, 0, w / 2, .37 * h, .37 * w, 1, 0, 0, -.3, 0]; f = lambda p: np.r_[(Lens(p, size, (1, 1)).straight(X) - uv).ravel() / 3, (p[2] - 8) / 3, (p[9] - 1) / .03, p[10] / .01, p[11] / .1, (p[12] + .3) / .3, p[13] / .1]; R.append(least_squares(f, p0, loss="soft_l1", x_scale=SCALE * 5, max_nfev=200))
    return min(R, key=lambda r: r.cost).x

def still(m, count=16):
    """The empty pitch: the middle value of many frames."""
    v = cv2.VideoCapture(f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4"); n = int(v.get(cv2.CAP_PROP_FRAME_COUNT)); I = []
    for f in np.linspace(.03 * n, .97 * n, count).astype(int): v.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = v.read(); I += [im] if ok else []
    return np.median(np.stack(I), 0).astype(np.uint8)

def look(white, lens, M, far):
    """At each point of each line, look across it for the white stripe. Returns index of line, points, direction across, offset found, strength."""
    out = []
    for i, (n, X) in enumerate(M):
        q = lens(X); d = np.gradient(q, axis=0); s = np.linalg.norm(d, axis=1, keepdims=True); a = np.c_[-d[:, 1], d[:, 0]] / np.maximum(s, 1e-9)
        e = np.gradient(X, axis=0); e /= np.linalg.norm(e, axis=1, keepdims=True); side = np.c_[-e[:, 1], e[:, 0], np.zeros(len(e))] if X[0, 2] == X[-1, 2] == 0 else np.cross(e, X - lens.eye); side /= np.linalg.norm(side, axis=1, keepdims=True); w = np.clip(np.abs(((lens(X + side * .06) - lens(X - side * .06)) * a).sum(1)), 1.2, 14)
        g = np.arange(-far - 8, far + 8.01, .25); P = q[:, None] + g[None, :, None] * a[:, None]; I = map_coordinates(white, [P[..., 1], P[..., 0]], order=1, mode="nearest"); C = np.c_[np.zeros(len(I)), np.cumsum(I, 1)] * .25; at = lambda x: np.stack([np.interp(np.clip(g + v, g[0], g[-1]), np.r_[g - .125, g[-1] + .125], c) for v, c in zip(x, C)])
        r = 2 * (at(w / 2) - at(-w / 2)) / w[:, None] - (at(1.5 * w + .5) - at(w / 2 + .5) + at(-w / 2 - .5) - at(-1.5 * w - .5)) / w[:, None]; r[:, np.abs(g) > far] = -1e9; k = np.clip(r.argmax(1), 1, len(g) - 2); j = np.arange(len(r)); y0, y1, y2 = r[j, k - 1], r[j, k], r[j, k + 1]; f = np.clip((y0 - y2) / np.minimum(2 * (y0 - 2 * y1 + y2), -1e-6), -1, 1); inside = (q > 6).all(1) & (q[:, 0] < lens.size[0] - 6) & (q[:, 1] < lens.size[1] - 6); good = inside & (y1 / 2 > 9) & (np.abs(g[k]) < far - .3); out.append((np.full(good.sum(), i), X[good], a[good], (g[k] + f * .25)[good], np.minimum(y1[good] / 2, 60)))
    return [np.concatenate(z) for z in zip(*out)]

def fit(m, size, white, keep=None, verbose=True):
    xy, uv = load_points(f"data/st2/raw/{m}/{m}_keypoints.json"); lens = Lens(begin(xy, uv, size), size); M = markings(); H = np.c_[xy, np.zeros(len(xy))]; nu, nv = lens.n; D2 = lambda n: np.diff(np.eye(n), 2, axis=0); Su = np.kron(D2(nu), np.eye(nv)); Sv = np.kron(np.eye(nu), D2(nv)); S = np.r_[Su, Sv, .15 * np.eye(nu * nv)]; n = len(lens.p); guess = np.r_[np.full(9, np.nan), 1, 0, 0, np.nan, 0]; tight = np.r_[np.full(9, np.nan), .02, .01, .1, np.nan, .1]; known = np.flatnonzero(np.isfinite(guess))
    if keep is not None: M = [x for x in M if keep(x[0])]
    for it, far in enumerate((0, 0, 14, 12, 10, 8, 6, 6, 4, 4, 3, 3, 3)):
        rows, rhs = [], []; hard = .35 if it < 2 else 1 / 5.0   # hand marks: 3 pixels at first, then little more than a guide
        def add(X, dirs, off, w):                             # one equation for each point: moved this far in this direction
            q = lens.straight(X); B = lens.basis(q); base = q + B @ lens.c; J = [((lens.straight(X, lens.p + SCALE * (np.arange(n) == k)) - q) * dirs).sum(1) for k in range(n)]; rows.append(np.c_[np.stack(J, 1), B * dirs[:, :1], B * dirs[:, 1:]] * w[:, None]); rhs.append(off * w)
        r = uv - lens(H)
        for a in np.eye(2): e = r @ a; add(H, np.tile(a, (len(H), 1)), e, hard / (1 + (e * hard / 2) ** 2) ** .5)
        if far:
            i, X, a, d, s = look(white, lens, M, far); tall = X[:, 2] > 0; sg = np.where(tall, .7, .5); w = 1 / sg / (1 + (d / sg / 3) ** 2) * np.where(tall, 1.5, 1); add(X, a, d, w)
        soft = 1.0 if it < 2 else .25; E = np.kron(np.eye(2), S) * soft; rows.append(np.c_[np.zeros((len(E), n)), E]); rhs.append(-E @ lens.c.T.ravel()); P = np.zeros((len(known), n + 2 * nu * nv)); P[np.arange(len(known)), known] = SCALE[known] / tight[known]; rows.append(P); rhs.append((guess - lens.p)[known] / tight[known]); rows.append(np.eye(n, n + 2 * nu * nv) * .02); rhs.append(np.zeros(n)); x, *_ = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None); lens.p += SCALE * x[:n]; lens.c += x[n:].reshape(2, -1).T
        if verbose and far: print(f"  {it}: {len(d)} places on the lines, off by {np.median(np.abs(d)):.2f} px (90%: {np.percentile(np.abs(d), 90):.2f}); goal frames {np.median(np.abs(d[tall])) if tall.any() else np.nan:.2f} px; camera at {lens.eye.round(2)}; bend up to {np.abs(lens.basis(lens.straight(H)) @ lens.c).max():.1f} px", flush=True)
    return lens

def tables(lens):
    """The same lookup tables as before, and the viewing direction for the whole picture."""
    w, h = lens.size; gx, gy = np.meshgrid(np.arange(-60, 60.5, .5), np.arange(-42, 42.5, .5)); inv = lens(np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]).reshape(gx.shape + (2,)); U, V = np.meshgrid(np.arange(0, w + STEP, STEP), np.arange(0, h + STEP, STEP)); d = lens.rays(np.c_[U.ravel(), V.ravel()].astype(float)).reshape(U.shape + (3,)); e = lens.eye
    with np.errstate(divide="ignore", invalid="ignore"): g = e[:2] + d[..., :2] * (e[2] / -d[..., 2:])
    g[(d[..., 2] > -.02) | (np.abs(g[..., 0]) > 60) | (np.abs(g[..., 1]) > 42)] = np.nan; c = Calibration(g.astype(np.float32), inv.astype(np.float32), e[:2], lens.size, e[2]); c._rays = d; return c

if __name__ == "__main__":
    Path("data/cams/lines").mkdir(exist_ok=True)
    for m in sys.argv[1:]:
        p = Path(f"data/cams/lines/{m}.png")
        if not p.exists(): cv2.imwrite(str(p), still(m))
        im = cv2.imread(str(p)).astype(np.float32); white = gaussian_filter(im.min(2), .5); print(m, flush=True); lens = fit(m, (im.shape[1], im.shape[0]), white); c = tables(lens); c.save(f"data/cams/lines/{m}.npz")
