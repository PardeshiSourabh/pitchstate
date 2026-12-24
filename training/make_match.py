"""Set up a match folder: calibration, video path and the line-up a club would type in before kick-off.
Players get neutral ids (home-7). Usage: make_match.py MATCH half|clip [NAME]"""
import json, shutil, sys
from pathlib import Path
from eval.tracking import lineup, truth
from pitchstate.calib import Calibration
from pitchstate.perceive import region
m, what = sys.argv[1:3]; name = sys.argv[3] if len(sys.argv) > 3 else f"{m}-{what}"; d = Path(f"matches/{name}"); d.mkdir(parents=True, exist_ok=True); shutil.copy(f"data/cams/{m}.npz", d / "calibration.npz"); G = truth(m, what); L = lineup(G); seen = {}
for p in L: k = f"{('home', 'away')[p['team']]}-{p['shirt']}"; seen[k] = seen.get(k, 0) + 1; p["label"] = p.pop("j"); p["name"] = k if seen[k] == 1 else f"{k}b"
v = Path(f"data/st2/mot/clips/{m}.mp4" if what == "clip" else f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4").resolve(); json.dump(dict(title=f"SoccerTrack v2, match {m}", source="SoccerTrack v2 (CC BY 4.0)", video=str(v), fps=25.0, live=True, strip=[int(x) for x in region(Calibration.load(d / "calibration.npz"))], lineup=L), open(d / "match.json", "w"), indent=1); print(d, len(L), "players")
