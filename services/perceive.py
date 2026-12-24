"""Video in, observations out. The only service that needs the graphics card."""
import os, time
import cv2, numpy as np, torch
from pitchstate.bus import Bus
from pitchstate.clock import boot, now
from pitchstate.calib import Calibration
from pitchstate.perceive import Perceiver
from pitchstate.source import Source, length
from services.common import BUCKETS, MATCH, Counter, Gauge, Histogram, Stop, config, metrics

LATE = float(os.environ.get("MAX_LATE_SECONDS", 0.8))
def main():
    stop, bus, c = Stop(), Bus(), config(); metrics(9101); W = os.environ.get("WEIGHTS", "weights"); film = "://" not in c["video"]
    for p in [f"{W}/{n}.pt" for n in ("ball", "direction", "identity")] + [c["video"]] * film:
        if not os.path.exists(p): raise SystemExit(f"{p} is missing. The README says where to get the networks and the film.")
    cal = Calibration.load(f"{c['dir']}/calibration.npz")
    P = Perceiver(cal, f"{W}/ball.pt", f"{W}/direction.pt", f"{W}/identity.pt"); x0, y0, x1, y1 = P.roi
    t_inf = Histogram("pitchstate_perceive_seconds", "Time to read one tick on the graphics card", buckets=BUCKETS); done = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("perceive"); drop = Counter("pitchstate_ticks_dropped_total", "Ticks skipped because the system was behind"); people = Gauge("pitchstate_people_seen", "People found in the latest tick"); mem = Gauge("pitchstate_gpu_memory_bytes", "Graphics memory held"); up = Gauge("pitchstate_match_clock_seconds", "Match clock of the latest tick")
    blank = [(np.zeros((y1 - y0, x1 - x0), np.uint8), np.full((2, (y1 - y0) // 2, (x1 - x0) // 2), 128, np.uint8))] * 3
    for _ in range(5): P(blank)                                             # warm up before the clock starts
    live, rate = c.get("live", True), c.get("fps", 25.0); key = f"anchor:{MATCH}"; saved = bus.get(key); anchor = saved["at"] if saved and saved["boot"] == boot() else None; start = c.get("start_s", 0.0)
    if live and film:
        # a file stands in for a camera: after a restart the match has moved on, exactly as it would have. Once it would be over, it begins anew
        if anchor is not None and now() - anchor > (c.get("end_s") or length(c["video"])): anchor = None
        if anchor is None: anchor = now() + 1.0 - start; bus.put(key, dict(at=anchor, boot=boot())); bus.send(f"obs:{MATCH}", dict(start=True))
        start = max(start, now() - anchor)
    src = Source(c["video"], P.roi, start_s=start, end_s=c.get("end_s"), live=live, fps=rate, anchor=anchor if live else None); dropped = 0; every = int(os.environ.get("PREVIEW_EVERY", 2)); print("ready", MATCH, "from", round(start, 1), "s", flush=True)
    for t in src:
        if stop.now: break
        if live and now() - t.arrived > LATE: src.dropped += 1; src.dropped_ticks.append(t.n)
        else:
            a = time.perf_counter(); o = P(t.planes); d = time.perf_counter() - a; t_inf.observe(d); done.inc(); people.set(len(o["conf"])); up.set(t.t)
            bus.send(f"obs:{MATCH}", dict(tick=t.n, frame=t.frame, arrived=t.arrived, seen=now(), **{k: o[k] for k in o}))
            if t.n % every == 0:
                y, uv = t.planes[1]; im = cv2.cvtColor(np.concatenate([y.reshape(-1), uv.reshape(-1)]).reshape(-1, y.shape[1]), cv2.COLOR_YUV2BGR_I420); im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); bus.send(f"preview:{MATCH}", dict(tick=t.n, jpg=cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()), keep=80)
            if t.n % 50 == 0: mem.set(torch.cuda.memory_reserved())
        if src.dropped > dropped: drop.inc(src.dropped - dropped); dropped = src.dropped
    src.stop.set()
    if not stop.now: bus.send(f"obs:{MATCH}", dict(end=True)); bus.r.delete(key); print("end of video", flush=True)
if __name__ == "__main__": main()
