"""Save the live match as Parquet. Each run writes its own part, so a restart never damages what is already saved."""
import os
from pitchstate.bus import Bus
from pitchstate.clock import now
from pitchstate.dataset import Writer
from pitchstate.schema import to_state
from services.common import MATCH, Counter, Stop, config, metrics
def main():
    stop, bus, c = Stop(), Bus(), config(); metrics(9104); done = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("record"); mark = f"recorded:{MATCH}"; last = (bus.r.get(mark) or b"0"); w = None; t0 = now(); print("ready", MATCH, flush=True)
    def shut():
        nonlocal w
        if w: w.close(); bus.r.set(mark, last); w = None
    while not stop.now:
        for i, p in bus.read(f"play:{MATCH}", last):
            if p.get("end"): last = i; shut(); print("match saved", flush=True); continue
            x = bus.r.xrange(f"state:{MATCH}", min=p["src"], count=1)
            if x:
                from pitchstate.bus import unpack
                if w is None: w = Writer(f"{os.environ.get('OUT', 'out')}/{MATCH}/part-{p['tick']:06d}", dict(source="SoccerTrack v2 (CC BY 4.0)", match=MATCH, version="0.1.0"))
                w.add(to_state(unpack(x[0][1][b"d"]), c["lineup"], p)); done.inc()
            last = i
        if w and now() - t0 > 60: shut(); t0 = now()          # a crash loses at most a minute
    shut()
if __name__ == "__main__": main()
