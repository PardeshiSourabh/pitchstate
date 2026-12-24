"""The dataset names the foot used for shots, which is the only outside truth about left and right feet.
shots.py record MATCH...   records five seconds around each of them, in the first half"""
import json, sys
from pathlib import Path
from pitchstate.capture import main
AROUND = 2.5                                              # seconds either side of the label
def shots(m, half=1):
    """Frame, player and foot (0 left, 1 right) of every shot whose foot is labelled."""
    return [(e["frame"], e["player"], int("footRight" in e["types"])) for e in json.load(open(f"data/labels/{m}_{half}.json"))["nodes"] if {"footLeft", "footRight"} & set(e["types"])]
def record(m):
    F = sorted({f for f, _, _ in shots(m)}); S = []
    for f in F:                                             # join the clips of shots that follow each other closely
        a, b = max(0, f / 25 - AROUND), f / 25 + AROUND
        if S and a <= S[-1][1]: S[-1][1] = b
        else: S.append([a, b])
    sheet = Path(f"data/sheet_{m}.json")
    if not sheet.exists(): sheet.write_text(json.dumps(dict(match=m, footage_rights="SoccerTrack v2, CC BY 4.0", lineup=[])))
    main(f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4", f"data/cams/{m}.npz", sheet, f"data/capture/shots_{m}_1", clips=S)
if __name__ == "__main__": [record(m) for m in sys.argv[2:]] if sys.argv[1] == "record" else sys.exit(__doc__)
