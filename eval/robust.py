"""Put a whole recording through the state stage and count anything that breaks. robust.py OBS.npz MATCH_ID"""
import sys, traceback, collections
from pitchstate.engine import Engine
from pitchstate.calib import Calibration
from pitchstate.schema import to_state
from services.common import config
from training.cache_obs import load
f, m = sys.argv[1:3]; c = config(m); E = Engine(Calibration.load(f"{c['dir']}/calibration.npz"), c["lineup"]); bad = collections.Counter(); n = 0; tick, O = load(f)
for t, o in zip(tick, O):
    try:
        for s in E.step(int(t), o):
            s["attack"] = list(E.attack); n += 1
            if s["has"] is not None: s["options"] = E.options(s, s["has"])
            to_state(s, c["lineup"])
    except Exception as e: bad[traceback.format_exc().strip().splitlines()[-3].strip()[:110] + " | " + repr(e)[:80]] += 1
print(f, n, "states, failures:", dict(bad) or "none")
