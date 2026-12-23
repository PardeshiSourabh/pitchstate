import sys, numpy as np, cv2
from pathlib import Path
from pitchstate.calib import Calibration, load_points
Path("data/cams").mkdir(exist_ok=True); m = sys.argv[1]
p = next(iter(list(Path(f"data/st2/mot/clips").glob(f"{m}.mp4"))), None); size = (4096, 1080)
if p: c = cv2.VideoCapture(str(p)); size = (int(c.get(3)), int(c.get(4)))
xy, uv = load_points(f"data/st2/raw/{m}/{m}_keypoints.json"); err = []
idx = np.random.default_rng(0).permutation(len(xy))
for f in np.array_split(idx, 5):
    t = np.setdiff1d(idx, f); err += list(np.linalg.norm(Calibration.fit(xy[t], uv[t], size).to_pitch(uv[f]) - xy[f], axis=1))
c = Calibration.fit(xy, uv, size); c.save(f"data/cams/{m}.npz"); e = np.array(err)
print(m, "size", size, "clip" if p else "size guessed", "left-out error m: median %.2f p95 %.2f" % tuple(np.nanpercentile(e, [50, 95])), "unmapped", int(np.isnan(e).sum()), "camera", c.cam.round(1), "height %.1f m" % c.height, "round trip m %.3f" % np.nanmedian(np.linalg.norm(c.to_pitch(c.to_pixel(xy)) - xy, axis=1)), flush=True)
