"""Player crops from a clip with position, velocity and identity taken from boxes and corrected calibration."""
import sys, json, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d
from pitchstate.calib import Calibration
from training.align_clips import boxes
m = sys.argv[1]; cal = Calibration.load(f"data/cams/{m}.npz"); B = boxes(m); N = len(B); J = json.load(open(f"data/labels/{m}_clip.json"))
foot = np.stack([B[..., 0] + B[..., 2] / 2, B[..., 1] + B[..., 3]], -1); P = cal.to_pitch(foot.reshape(-1, 2)).reshape(N, 22, 2)
for j in range(22):
    a = np.flatnonzero(np.isfinite(P[:, j, 0]))
    for d in (0, 1): P[:, j, d] = gaussian_filter1d(np.interp(np.arange(N), a, P[a, j, d]), 6) if len(a) > 50 else np.nan
V = np.gradient(P, axis=0) * 25; cap = cv2.VideoCapture(f"data/st2/mot/clips/{m}.mp4"); S, pad = 96, 120; K = np.arange(0, N, 6); X = np.zeros((len(K) * 22, S, S, 3), np.uint8); M = np.zeros((len(K) * 22, 9), np.float32); n = 0
for k in range(N):
    cap.grab()
    if k % 6: continue
    im = cv2.copyMakeBorder(cap.retrieve()[1], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    for j in range(22):
        x, y, w, h = B[k, j]
        if not np.isfinite(x) or not np.isfinite(P[k, j, 0]): continue
        s = h * 1.2; A = np.array([[S / s, 0, S / 2 - (x + w / 2 + pad) * S / s], [0, S / s, S / 2 - (y + h / 2 + pad) * S / s]])
        X[n] = cv2.warpAffine(im, A, (S, S), flags=cv2.INTER_AREA if s > S else cv2.INTER_LINEAR); ray = P[k, j] - cal.cam
        o = np.maximum(0, np.minimum(B[k, :, 0] + B[k, :, 2], x + w) - np.maximum(B[k, :, 0], x)) * np.maximum(0, np.minimum(B[k, :, 1] + B[k, :, 3], y + h) - np.maximum(B[k, :, 1], y)); o[j] = 0
        M[n] = (k, j, h, *P[k, j], *V[k, j], np.arctan2(ray[1], ray[0]), np.nanmax(o) / (w * h)); n += 1
np.savez(f"data/crops_{m}.npz", X=X[:n], M=M[:n]); sp = np.hypot(M[:n, 5], M[:n, 6]); print(m, n, "crops, running over 3 m/s", int((sp > 3).sum()), flush=True)
