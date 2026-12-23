"""Time the perception stage part by part on real video, with nothing else on the card."""
import sys, time, numpy as np, torch
from pitchstate.calib import Calibration; from pitchstate.perceive import Perceiver; from pitchstate.source import Source
m = sys.argv[1]; cal = Calibration.load(f"data/cams/{m}.npz"); P = Perceiver(cal, "data/ball_v3.pt", "data/dir_v2.pt"); T = []; wait = []
it = iter(Source(f"data/st2/mot/clips/{m}.mp4", P.roi, end_s=float(sys.argv[2]) if len(sys.argv) > 2 else 40)); parts = {}
def timed(mod, name):
    f = mod.forward
    def g(*a, **k): torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **k); torch.cuda.synchronize(); parts.setdefault(name, []).append(time.perf_counter() - t); return r
    mod.forward = g
if len(sys.argv) > 3: timed(P.ball, "ball"); timed(P.det, "people"); timed(P.dir, "direction")
while True:
    a = time.perf_counter(); t = next(it, None); b = time.perf_counter()
    if t is None: break
    P(t.planes); torch.cuda.synchronize(); T.append(time.perf_counter() - b); wait.append(b - a)
T = np.array(T[10:]) * 1e3; print(m, f"strip {P.W}x{P.H}, {len(P.tiles)} tiles of {P.S} px | {len(T)} ticks: median {np.median(T):.0f} ms, p95 {np.percentile(T, 95):.0f}, max {T.max():.0f} | waiting for video {np.median(wait[10:])*1e3:.0f} ms | memory {torch.cuda.max_memory_reserved()/1e9:.1f} GB |", {k: round(np.median(v) * 1e3, 1) for k, v in parts.items()})
