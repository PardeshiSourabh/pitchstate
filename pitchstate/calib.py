"""Pixel to pitch metres for a fixed camera.

Fitted once from hand-marked pitch points: a fisheye camera model plus a smooth correction for what the
model cannot explain (the panorama is stitched). Saved as lookup tables, so using it live costs almost nothing.
Pitch coordinates are centred metres: x to the right, y towards the camera.
"""
from __future__ import annotations
import ast, json
import cv2, numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

STEP = 8  # lookup spacing in pixels

def load_points(path):
    k = json.load(open(path)); xy = np.array([ast.literal_eval(a) for a in k], float) - [52.5, 34]
    return xy, np.array(list(k.values()), float)

def _project(p, xy):
    X = np.c_[xy, np.zeros(len(xy))]; K = np.array([[p[0], 0, p[1]], [0, p[0] * p[12], p[2]], [0, 0, 1.0]])
    return cv2.fisheye.projectPoints(X[:, None], p[3:6], p[6:9], K, np.r_[p[9:12], 0.0])[0][:, 0]

def _fit_model(xy, uv, w, h):
    best = None
    for f in (900, 1400, 2000):
        for tilt in (1.75, 1.95, 2.2):
            p0 = np.r_[f * w / 4096, w / 2, h / 2, tilt, 0, 0, 0, 5, 70, 0, 0, 0, 1.0]
            try: r = least_squares(lambda p: (_project(p, xy) - uv).ravel(), p0, loss="soft_l1", f_scale=5, x_scale=np.r_[1000, 1000, 1000, 1, 1, 1, 30, 30, 50, .1, .1, .1, 1], max_nfev=250)
            except cv2.error: continue
            if best is None or r.cost < best.cost: best = r
    return best.x

class Calibration:
    def __init__(self, grid_xy, inv_uv, camera_xy, size, height=10.0): self.g, self.i, self.cam, self.size, self.height = grid_xy, inv_uv, camera_xy, size, float(height)

    @classmethod
    def fit(cls, xy, uv, size, smoothing=0.1):
        w, h = size; p = _fit_model(xy, uv, w, h)
        fwd = RBFInterpolator(xy / 50, uv - _project(p, xy), smoothing=smoothing, kernel="thin_plate_spline")
        gx, gy = np.meshgrid(np.arange(-60, 60.5, 0.5), np.arange(-42, 42.5, 0.5)); pts = np.c_[gx.ravel(), gy.ravel()]
        px = _project(p, pts) + fwd(pts / 50); inv = px.reshape(gx.shape + (2,))
        # invert by triangulated interpolation of the dense forward grid
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        U, V = np.meshgrid(np.arange(0, w + STEP, STEP), np.arange(0, h + STEP, STEP)); q = np.c_[U.ravel(), V.ravel()]
        ok = np.isfinite(px).all(1) & (px[:, 0] > -600) & (px[:, 0] < w + 600) & (px[:, 1] > -100) & (px[:, 1] < h + 900)
        a = LinearNDInterpolator(px[ok], pts[ok])(q); g = a.reshape(U.shape + (2,)).astype(np.float32)
        c = -cv2.Rodrigues(p[3:6])[0].T @ p[6:9]; return cls(g, inv.astype(np.float32), c[:2], size, abs(c[2]))

    def to_pitch(self, uv):
        """Pixels (n, 2) to metres. Points off the mapped ground are NaN."""
        uv = np.asarray(uv, float).reshape(-1, 2); c = [uv[:, 1] / STEP, uv[:, 0] / STEP]
        return np.stack([map_coordinates(self.g[..., k], c, order=1, cval=np.nan) for k in (0, 1)], -1)

    def to_pixel(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2); c = [(xy[:, 1] + 42) * 2, (xy[:, 0] + 60) * 2]
        return np.stack([map_coordinates(self.i[..., k], c, order=1, cval=np.nan) for k in (0, 1)], -1)

    def scale(self, xy):
        """Pixels per metre across the line of sight, at each ground point."""
        return np.linalg.norm(self.to_pixel(np.asarray(xy) + [.5, 0]) - self.to_pixel(np.asarray(xy) - [.5, 0]), axis=1)

    def save(self, path): np.savez_compressed(path, g=self.g, i=self.i, cam=self.cam, size=self.size, height=self.height)
    @classmethod
    def load(cls, path): z = np.load(path); return cls(z["g"], z["i"], z["cam"], tuple(int(v) for v in z["size"]), z["height"] if "height" in z.files else 10.0)
