"""Match state in, each player's likely next play out."""
import os, time
import numpy as np, torch
from pitchstate.bus import Bus
from pitchstate.clock import now
from pitchstate.predict import PLAYS, OldPlayNet, load, play_inputs
from services.common import BUCKETS, MATCH, Counter, Gauge, Histogram, Stop, config, metrics

# HAS-BALL SHIM: OldPlayNet, here and in main, goes once new weights are taught. See pitchstate/predict.py.
def main():
    torch.set_num_threads(int(os.environ.get("THREADS", 4))); stop, bus, c = Stop(), Bus(), config(); metrics(9103); nets = load(f"{os.environ.get('WEIGHTS', 'weights')}/play.pt"); gk = np.array([bool(p["gk"]) for p in c["lineup"]])
    tm = Histogram("pitchstate_predict_seconds", "Time to predict every player's next play", buckets=BUCKETS); done = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("predict"); lag = Histogram("pitchstate_end_to_end_seconds", "From the frame arriving to the prediction leaving", buckets=BUCKETS); skip = Counter("pitchstate_predict_skipped_total", "Ticks passed over to catch up")
    last, m = bus.latest(f"play:{MATCH}"); last = m["src"].encode() if m and "src" in m else b"0"; print("ready", MATCH, flush=True)
    while not stop.now:
        ms = bus.read(f"state:{MATCH}", last)
        for j, (i, s) in enumerate(ms):
            last = i
            if s.get("end"): bus.send(f"play:{MATCH}", dict(end=True, src=i.decode())); continue
            hurry = len(ms) - j > 20 and j % 3 > 0                    # behind: pass the state on without a prediction, so nothing is lost downstream
            if hurry: skip.inc()
            a = time.perf_counter(); r = None if hurry else play_inputs(s, gk, isinstance(nets[0], OldPlayNet)); out = dict(tick=s["tick"], src=i.decode(), ids=s["id"])
            if r is not None:
                with torch.inference_mode(): o = [n(*r) for n in nets]
                P, T, Q = (torch.stack(x).mean(0).numpy() for x in ([k[0].softmax(1) for k in o], [k[1].softmax(1) for k in o], [k[2].sigmoid() for k in o])); out |= dict(play=P.astype(np.float32), to=T[:, : len(s["id"])].astype(np.float32), quick=Q.astype(np.float32))
            out["sent"] = now(); bus.send(f"play:{MATCH}", out); tm.observe(time.perf_counter() - a); done.inc(); lag.observe(max(0, out["sent"] - s["arrived"]))
if __name__ == "__main__": main()
