# Working on Pitchstate

Read `docs/overview.md` first: the task, the results and the known bottlenecks. Then `docs/capture.md`: recording comes first, prediction is one use of it.

- **Anything that needs pixels goes in the recording** (`pitchstate/capture.py`), raw and with a confidence. Anything else is calculated from it. Every planned signal is listed in `pitchstate/statespace.py` with what it needs; run `python -m pitchstate.statespace` after changing it.
- **Features need a reason first.** Do not add features in bulk and test them end to end. Propose each one in the form at the end of `docs/overview.md`, and wait for the owner to pick before writing model code.
- **Footage, labels and trained weights are not in this repository.** Anything that needs them cannot be run here, so do not invent results. Say what should be run and what outcome would count against the idea.
- **Test matches 128057 and 132831 are never used for choosing or tuning.**
- **Only what was known 0.6 s before a question** may go into its inputs (`SHIFT` in `pitchstate/features.py`). `tests/test_known_in_time.py` checks it for everything a network is told.
- **Compare scores from video and from labels only on exactly the same questions.** Otherwise the difference may come from the questions.
- Where things are: model inputs `pitchstate/features.py`, network `pitchstate/predict.py`, how questions are made `training/plays.py`, facts known before a decision `training/history.py`, the comparison `training/ablate.py`.
- Tests: `pip install -r requirements-dev.txt torch`, then `python -m pytest`. They need no video or graphics card.
- Credit SoccerTrack v2 (CC BY 4.0). Never write team or university names.
- Put proposals in `docs/ideas/<short-name>.md`, one idea per file, on your own branch.
