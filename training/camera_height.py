"""Set each camera's height from the players themselves: average height 1.73 m, seen at known distances."""
import sys, numpy as np
from pitchstate.calib import Calibration
from training.align_clips import boxes
for m in sys.argv[1:]:
    cal = Calibration.load(f"data/cams/{m}.npz"); B = boxes(m)[::50].reshape(-1, 4); B = B[np.isfinite(B[:, 0])]; asp = B[:, 3] / B[:, 2]; B = B[(asp > 2.2) & (asp < 4)]
    u = np.c_[B[:, 0] + B[:, 2] / 2, B[:, 1] + B[:, 3]]; p = cal.to_pitch(u); r = p - cal.cam; D = np.hypot(*r.T); e = r / D[:, None]
    g = np.linalg.norm(cal.to_pixel(p + e) - cal.to_pixel(p - e), axis=1) / 2; H = D * g / (B[:, 3] / 1.73); ok = np.isfinite(H) & (D > 20) & (np.abs(p[:, 0]) < 35); H, D = H[ok], D[ok]
    q = [np.median(H[(D >= a) & (D < b)]).round(1) for a, b in ((20, 35), (35, 50), (50, 65), (65, 90))]; old = cal.height; cal.height = float(np.median(H)); cal.save(f"data/cams/{m}.npz")
    print(m, f"height from fit {old:.1f} m, from players {np.median(H):.1f} m (middle half {np.percentile(H, 25):.1f} to {np.percentile(H, 75):.1f}); by distance {q}", flush=True)
