"""Make a recorded match for services/replay.py: what the video stage reads from the first seconds of a film, without the film.

Usage: make_sample.py MATCH SECONDS [NAME]      from matches/MATCH to matches/NAME (sample)
Needs the graphics card, the film, and the networks in weights/."""
import json, shutil, sys
from pathlib import Path
from pitchstate.calib import Calibration
from pitchstate.perceive import Perceiver
from pitchstate.recorded import save
from pitchstate.source import Source
KEEP = ("name", "team", "gk", "shirt", "x", "y")
if __name__ == "__main__":
    a, secs, b = Path("matches") / sys.argv[1], float(sys.argv[2]), Path("matches") / (sys.argv[3] if len(sys.argv) > 3 else "sample"); b.mkdir(parents=True, exist_ok=True); c = json.load(open(a / "match.json"))
    P = Perceiver(Calibration.load(a / "calibration.npz"), *(f"weights/{n}.pt" for n in ("ball", "direction", "identity"))); T, O = [], []
    for t in Source(c["video"], P.roi, end_s=secs):
        if t.n > secs * 10: break
        T.append(t.n); O.append(P(t.planes))
    save(b / "observations.npz", T, O, small=True); shutil.copy(a / "calibration.npz", b / "calibration.npz")
    c |= dict(source="SoccerTrack v2 (CC BY 4.0)", video="/video/mot/clips/" + Path(c["video"]).name, lineup=[{k: p[k] for k in KEEP} for p in c["lineup"]]); json.dump(c, open(b / "match.json", "w"), indent=1); print(b, len(T), "moments,", round(sum(p.stat().st_size for p in b.iterdir()) / 1e6, 1), "MB")
