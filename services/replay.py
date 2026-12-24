"""A recorded match in, observations out, at true speed. Takes the place of the video stage where there is no film or no graphics card.

Plays observations.npz from the match folder again and again. Each round begins with a "start" message, so that the stages after it begin the match anew."""
import os, time
from pitchstate.bus import Bus
from pitchstate.clock import now
from pitchstate.recorded import load
from services.common import MATCH, Counter, Stop, config, metrics

PAUSE = float(os.environ.get("REPLAY_PAUSE_SECONDS", 4))
def main():
    stop, bus, c = Stop(), Bus(), config(); path = f"{c['dir']}/observations.npz"
    if not os.path.exists(path): raise SystemExit(f"{path} is missing. Only a recorded match can be replayed, such as MATCH=sample.")
    metrics(9101); done = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("replay"); T, O = load(path); print("ready", MATCH, f"{len(T) / 10:.0f} seconds, again and again", flush=True)
    def wait(until):
        while not stop.now and (left := until - now()) > 0: time.sleep(min(left, .2))
    while not stop.now:
        bus.send(f"obs:{MATCH}", dict(start=True)); t0 = now()
        for t, o in zip(T, O):
            wait(t0 + (t - T[0]) * .1)
            if stop.now: return
            bus.send(f"obs:{MATCH}", dict(tick=int(t), arrived=now(), seen=now(), **o)); done.inc()
        bus.send(f"obs:{MATCH}", dict(end=True)); wait(now() + PAUSE)
if __name__ == "__main__": main()
