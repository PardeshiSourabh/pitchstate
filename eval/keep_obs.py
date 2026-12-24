"""Keep everything the live perception service sent, so accuracy can be scored on the real live output. keep_obs.py MATCH_ID OBS.npz"""
import signal, sys
import numpy as np
from pitchstate.bus import Bus
from training.cache_obs import KEYS, save
m, out = sys.argv[1:3]; bus = Bus(); last = b"0"; T, O = [], []; stop = []; signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
while not stop:
    for i, o in bus.read(f"obs:{m}", last, block=500):
        last = i
        if o.get("end"): stop.append(1); break
        if o.get("start"): T, O = [], []; continue
        T.append(o["tick"]); O.append({k: o[k].astype(np.float16) if k == "who" else o[k].astype(np.float32) for k in KEYS})
if T: save(out, T, O); print("kept", len(T), "ticks", flush=True)
