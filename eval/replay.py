"""Stand in for the perception service: send recorded observations and preview pictures at true speed.
replay.py MATCH_ID OBS.npz        (needs no graphics card; for working on the viewer and the later stages)"""
import sys, time, cv2, numpy as np
from pitchstate.bus import Bus
from pitchstate.calib import Calibration
from pitchstate.clock import now
from pitchstate.perceive import region
from pitchstate.source import Source
from services.common import config
from training.cache_obs import load
m = sys.argv[1]; c = config(m); bus = Bus(); [bus.r.delete(f"{k}:{m}") for k in ("obs", "state", "play", "preview", "snapshot", "anchor", "recorded")]; tick, O = load(sys.argv[2]); O = dict(zip(map(int, tick), O))
for t in Source(c["video"], region(Calibration.load(f"{c['dir']}/calibration.npz")), start_s=c.get("start_s", 0), end_s=c.get("end_s"), live=True):
    if t.n in O: bus.send(f"obs:{m}", dict(tick=t.n, frame=t.frame, arrived=t.arrived, seen=now(), **O[t.n]))
    if t.n % 2 == 0: y, uv = t.planes[1]; im = cv2.cvtColor(np.concatenate([y.reshape(-1), uv.reshape(-1)]).reshape(-1, y.shape[1]), cv2.COLOR_YUV2BGR_I420); bus.send(f"preview:{m}", dict(tick=t.n, jpg=cv2.imencode(".jpg", cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()), keep=80)
