"""Observations in, match state out. Restarts from its last snapshot and replays what it missed."""
import os, pickle, time
import numpy as np
from pitchstate.bus import Bus, pack
from pitchstate.clock import now
from pitchstate.calib import Calibration
from pitchstate.engine import Engine
from services.common import BUCKETS, MATCH, Counter, Gauge, Histogram, Stop, config, metrics

def main():
    stop, bus, c = Stop(), Bus(), config(); metrics(9102); snap = f"snapshot:{MATCH}"; new = lambda: Engine(Calibration.load(f"{c['dir']}/calibration.npz"), c["lineup"])
    tm = Histogram("pitchstate_state_seconds", "Time to update the match state", buckets=BUCKETS); done = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("state"); gaps = Counter("pitchstate_gap_ticks_total", "Ticks missing from the video and marked as a gap"); conf = Gauge("pitchstate_confidence", "Average confidence of the latest tick", ["field"]); evs = Counter("pitchstate_events_total", "Match events found", ["kind"]); blind = Gauge("pitchstate_players_unseen", "Players whose position is not measured right now")
    raw = bus.r.get(snap)                                  # our own snapshot in our own Redis, never data from outside
    if raw: E, last = pickle.loads(raw); print("resumed at tick", E.tick, flush=True)
    else: E, last = new(), b"0"; print("ready", MATCH, flush=True)
    keep = lambda: bus.r.set(snap, pickle.dumps((E, last), protocol=5)); n = 0; seen = len(E.gaps); m = bus.latest(f"state:{MATCH}")[1] if raw else None; sent = m["tick"] if m and "tick" in m else -1        # already published before a restart
    while not stop.now:
        for i, o in bus.read(f"obs:{MATCH}", last):
            if o.get("end"): bus.send(f"state:{MATCH}", dict(end=True)); last = i; keep(); continue
            if o.get("start"): E, last, seen, sent = new(), i, 0, -1; bus.send(f"state:{MATCH}", dict(start=True)); keep(); continue      # the match begins anew, so its ticks count from the start again
            if E.tick is not None and o["tick"] <= E.tick: last = i; continue       # already counted
            a = time.perf_counter(); S = E.step(o["tick"], {k: o[k] for k in ("box", "conf", "xy", "facing", "sure", "colour", "who", "ball")}); tm.observe(time.perf_counter() - a); last = i; done.inc(); n += 1
            for g in E.gaps[seen:]: gaps.inc(g[1] - g[0] + 1); print("gap", g, flush=True)
            seen = len(E.gaps)
            for s in S:
                if s["tick"] <= sent: continue
                s["gap"] = any(g[0] <= s["tick"] <= g[1] for g in E.gaps[-5:]); s["attack"] = list(E.attack); s["arrived"] = o["arrived"] - (o["tick"] - s["tick"]) * .1; s["sent"] = now()   # arrived: when the moment described reached us
                if s["has"] is not None: s["options"] = E.options(s, s["has"])
                bus.send(f"state:{MATCH}", s); [evs.labels(e["kind"]).inc() for e in s["events"]]
            if S: s = S[-1]; conf.labels("position").set(float(np.mean(s["seen"])) if len(s["seen"]) else 0); conf.labels("facing").set(float(np.mean(s["face_conf"])) if len(s["seen"]) else 0); conf.labels("identity").set(float(np.mean(s["name_sure"])) if len(s["seen"]) else 0); conf.labels("ball").set(s["ball"]["conf"]); blind.set(int((~s["seen"]).sum()))
            if n % 10 == 0: keep()
if __name__ == "__main__": main()
