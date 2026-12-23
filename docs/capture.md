# Recording a Match

The aim is to collect, from video alone, everything needed to understand how a match is played. Predicting the next play is one use of it.

## The Rule

**Save everything that needs pixels, for every frame, once. Calculate everything else from that recording.** A new idea then needs a new calculation, not the video.

| Layer | Holds | When it changes |
|---|---|---|
| Recording | Every person and ball candidate in every frame, doubtful ones included: position, 17 body points, body direction, colours, appearance code, confidence | Only if a network is replaced |
| Signals | Names, touches, passes, pressure, state of play and the rest of [the state space](state-space.md) | Recalculated whenever a method improves |
| Profiles | What one person or team tends to do, over many matches | Grows with each match |
| Predictions | Chances of what happens next | Any time |

Nothing in the recording is a decision. Labels such as "through ball" or "clearance" belong to the signals layer, as chances, and can be replaced.

## Use

```
python -m pitchstate.capture VIDEO CALIBRATION.npz SHEET.json FOLDER [START END]
```

It saves a part every 1,500 frames and carries on where it stopped. `pitchstate.capture.read(folder)` plays it back; `read(folder, every=10)` gives what the live system would have seen. What video cannot show (line-up, positions, score, competition, weather) goes in the match sheet, and unknown entries stay empty.

## Checked on One Minute of Match 118576

Checked on 2026-12-23 with `eval/capture_check.py`, on an RTX 4070 Ti SUPER.

- Every player the live system saw came back within 10 cm, and 99.9% of ball places.
- A skeleton was found for 97.3% of players, including 91.7% of those under 35 pixels tall.
- 7.3 frames a second, 34 MB for a minute.
- **Left and right are unreliable in the raw skeleton.** On players running towards or away from the camera, the shoulders are the right way round 76% of the time; the direction network is right 93% of the time. Legs change places between frames 29% of the time. Larger cuts did not help. Side has to be settled later from body direction and neighbouring frames, and checked, before any signal about the foot used is trusted.

One minute of one match is a first check, not proof for other cameras.

## Faults in the Prediction So Far

Found by an outside review and confirmed on the labels or in the code. The published scores predate any fix.

- The model is told "has the ball" at arrival, although its input is from 0.6 s earlier, when the ball was within 1.5 m of the player in only 5% of labelled cases and 7% of video cases.
- "Through" can only be a completed pass; the same ball cut out is called something else. Whether a pass arrives is never predicted.
- The "before" and "arrival" questions always share one answer, so there are far fewer independent examples than questions.
- The two test matches were part of the comparison that chose the shipped model, so they are no longer a clean test.
- `training/history.py` is for showing facts to a person. It reads up to the moment itself and must not feed a model.
