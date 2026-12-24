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
BALL = .11                                            # metres: the middle of a ball on the grass is this far up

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

    def to_pitch(self, uv, up=0.0):
        """Pixels (n, 2) to metres. Points off the mapped ground are NaN. up: how high above the ground the thing seen is. The middle of a ball on the grass is .11 m up, and without that it lands up to 1.2 m too far away."""
        uv = np.asarray(uv, float).reshape(-1, 2); c = [uv[:, 1] / STEP, uv[:, 0] / STEP]
        g = np.stack([map_coordinates(self.g[..., k], c, order=1, cval=np.nan) for k in (0, 1)], -1); return g - (g - self.cam) * up / self.height if up else g

    def to_pixel(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2); c = [(xy[:, 1] + 42) * 2, (xy[:, 0] + 60) * 2]
        return np.stack([map_coordinates(self.i[..., k], c, order=1, cval=np.nan) for k in (0, 1)], -1)

    def ray(self, uv):
        """Pixels (n, 2) to viewing directions (n, 3): x, y, up, of length 1. Works above the pitch too, where a high ball is seen. Only a camera fitted to the lines and goal frames has these."""
        if not hasattr(self, "_rays"): raise ValueError("this calibration knows the ground only; run training/fit_lines.py for this match")
        uv = np.asarray(uv, float).reshape(-1, 2); c = [uv[:, 1] / STEP, uv[:, 0] / STEP]; d = np.stack([map_coordinates(self._rays[..., k], c, order=1, mode="nearest") for k in range(3)], -1); return d / np.linalg.norm(d, axis=1, keepdims=True)

    def see(self, P):
        """Points in space (n, 3), metres and height above the ground, to pixels. NaN if they are out of the picture."""
        P = np.asarray(P, float).reshape(-1, 3); d = P - np.r_[self.cam, self.height]; d /= np.linalg.norm(d, axis=1, keepdims=True); self.ray([[0, 0]]); T = self._rays[::2, ::2].reshape(-1, 3); T = T / np.linalg.norm(T, axis=1, keepdims=True); n = self._rays[::2, ::2].shape[1]; k = np.concatenate([(d[i : i + 256] @ T.T).argmax(1) for i in range(0, len(d), 256)]) if len(d) else np.zeros(0, int); uv = np.c_[k % n, k // n] * 2.0 * STEP
        for _ in range(4):                                  # from the closest cell, follow the slope
            r = self.ray(uv); J = np.stack([(self.ray(uv + e) - self.ray(uv - e)) / 8 for e in ([4, 0], [0, 4])], -1); uv = uv + np.einsum("nij,nj->ni", np.linalg.pinv(J), d - r)
        uv[((self.ray(uv) * d).sum(1) < np.cos(3e-3)) | (uv < -STEP).any(1) | (uv > np.array(self.size) + STEP).any(1)] = np.nan; return uv

    def stand(self, box):
        """Boxes (n, 4) to the ground point each person stands on. People lean in the picture as goalposts do, so their feet are not under the middle of the box."""
        box = np.asarray(box, float).reshape(-1, 4); uv = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]]; g = self.to_pitch(uv)
        if not hasattr(self, "_rays") or not len(box): return g
        if not hasattr(self, "_lean"): x, y = np.meshgrid(np.arange(-60, 60.1, 3), np.arange(-42, 42.1, 3)); a = np.c_[x.ravel(), y.ravel()]; d = self.see(np.c_[a, np.full(len(a), 1.7)]) - self.to_pixel(a); self._lean = np.nan_to_num(d[:, 0] / np.minimum(d[:, 1], -1)).reshape(x.shape) * -1
        for _ in range(2): lean = map_coordinates(self._lean, [(np.nan_to_num(g[:, 1]) + 42) / 3, (np.nan_to_num(g[:, 0]) + 60) / 3], order=1, mode="nearest"); g = self.to_pitch(uv - np.c_[lean * (box[:, 3] - box[:, 1]) / 2, np.zeros(len(box))])
        return g

    def scale(self, xy):
        """Pixels per metre across the line of sight, at each ground point."""
        return np.linalg.norm(self.to_pixel(np.asarray(xy) + [.5, 0]) - self.to_pixel(np.asarray(xy) - [.5, 0]), axis=1)

    def save(self, path): np.savez_compressed(path, g=self.g, i=self.i, cam=self.cam, size=self.size, height=self.height, **(dict(rays=self._rays.astype(np.float32)) if hasattr(self, "_rays") else {}))
    @classmethod
    def load(cls, path):
        z = np.load(path); c = cls(z["g"], z["i"], z["cam"], tuple(int(v) for v in z["size"]), z["height"] if "height" in z.files else 10.0)
        if "rays" in z.files: c._rays = z["rays"].astype(float)
        return c
