# Contributing

Read [the overview](docs/overview.md) first: the task, the results and the known bottlenecks. Then [Recording](docs/capture.md): recording comes first, and prediction is one use of it.

## Set Up

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.12 or newer
pip install -r requirements-dev.txt
python -m pytest
```

The tests need no video and no graphics card. The repository holds one recorded minute of a match and the prediction network. The footage, the labels and the other three networks are not in it: the [README](README.md#from-the-film-with-an-nvidia-card) says where to get them. If an idea needs them, say what should be run and what outcome would count against it.

## Where Things Are

| What | Where |
|---|---|
| What a network is told | `pitchstate/features.py` |
| The network | `pitchstate/predict.py` |
| How questions are made | `training/plays.py` |
| Facts known before a decision | `training/history.py` |
| The comparison of inputs | `training/ablate.py` |

## Rules

- **Anything that needs pixels goes in the recording** (`pitchstate/capture.py`), raw and with a confidence. Anything else is calculated from it. Every planned signal is listed in `pitchstate/statespace.py` with what it needs; run `python -m pitchstate.statespace` after changing it.
- **Features need a reason first.** Do not add features in bulk and test them end to end. Propose each one in the form at the end of the overview, in `docs/ideas/<short-name>.md`, one idea per file. Model code comes after an idea has been picked.
- **Test matches 128057 and 132831 are never used for choosing or tuning.**
- **Only what was known 0.6 s before a question** may go into its inputs (`SHIFT` in `pitchstate/features.py`). `tests/test_known_in_time.py` checks it for everything a network is told.
- **Compare scores from video and from labels only on exactly the same questions.** Otherwise the difference may come from the questions.
- **Players, teams and universities are never named.** A player is a side and a shirt number. The films show lettering around the pitch, so no picture from them goes into the repository uncut.
- Data made from SoccerTrack v2 keeps its [credit and licence](LICENSE-DATA.md).
