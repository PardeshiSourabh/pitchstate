"""Write docs/data-format.md from the code, so the document cannot disagree with the files."""
from pathlib import Path
from pitchstate.dataset import COLS
INTRO = {"ball": "One row per tenth of a second: the ball and who has it.", "players": "One row per player per tenth of a second.", "options": "For the player on the ball, one row per teammate per tenth of a second.", "events": "One row per event."}
out = ["# Data Format", "", "Every match is saved as folders named `part-<first tick>`, one for each minute or so of play. Each part holds the Parquet files below. The descriptions are also stored inside the files, on every column.", "", "Distances are metres from the centre of the pitch: `x` runs along the pitch to the right, `y` runs across it towards the camera. Time is counted in ticks, ten per second of video. A status is always one of three words: **measured** (seen in the picture at that moment), **estimated** (worked out from what was seen before and after) or **unknown**. A confidence is a chance between 0 and 1.", ""]
for k, cols in COLS.items():
    out += [f"## {k}.parquet", "", INTRO.get(k, ""), "", "| Column | Type | Meaning |", "|---|---|---|"] + [f"| `{n}` | {str(t).replace('DataType(', '').replace(')', '')} | {d} |" for n, t, d in cols] + [""]
out += ["## Source and Credit", "", "Data made from SoccerTrack v2 stays under its licence, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and must credit the [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) authors. Players appear only as a side and a shirt number.", ""]
Path("docs/data-format.md").write_text("\n".join(out)); print(len(out), "lines")
