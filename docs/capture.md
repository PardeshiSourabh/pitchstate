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

On an RTX 4070 Ti SUPER it reads 7 to 8 frames a second. Half a match takes about 2 hours 40 minutes and fills 1.6 GB.

## From the Recording to Touches

Three steps, calculated from the recording alone:

| Step | File | What It Does |
|---|---|---|
| Bodies | `pitchstate/bodies.py` | Joins one person from frame to frame and settles which side is left. One picture often cannot say which leg is which; movement can |
| Touches | `pitchstate/touches.py` | Cuts the ball's path wherever a single roll or flight cannot explain it, and asks what was there: a foot, a chest, a bounce, or nothing that can be seen |
| Spells | `pitchstate/spells.py` | Gathers the touches one player makes in a row |

A spell holds measurements, each with how sure it is. None of them is a name such as trap or lay-off.

| Group | What It Holds |
|---|---|
| How it came | From whom and how far; speed, height, bounces; which side of the body; how fast the player was going when it was sent, and how much faster they then had to go to meet it |
| First touch | Part of the body, left or right; direction and speed of the ball after it; its distance half a second and a second later |
| Pressure | The nearest opponent, how fast they were closing in and from which side; how many were within 5 m |
| How it left | Number of touches, time on the ball, foot, speed, direction, and who had it next |

`pitchstate.spells.stretch(folder, calibration, first, last)` gives all of it between two frames. It needs a calibration fitted to the painted lines (`training/fit_lines.py`). A touch is a matter of centimetres. Hand-marked points are good to a few pixels, and on the far side one pixel is almost a metre.

## How Well It Works

Checked on the first half of match 118576, on 2026-12-24, unless it says otherwise. **One half from one camera is a first check, not proof for other cameras.** "By eye" means that somebody looked at enlarged pictures of moments drawn at random.

### The Recording

`eval/capture_check.py`, on seven stretches of three minutes spread over the half.

- Every player the live system saw came back within 10 cm, and 99% of ball places.
- A skeleton was found for 97% of players, and for 89% of those under 35 pixels tall.
- The two networks agree on whether a player is seen from the front or the back in 94% of frames.
- In the raw skeleton, the legs change places from one frame to the next 11% of the time. Read sides from `bodies.py`, never from the raw points.

### Left and Right

`eval/sides.py`, `training/fit_chances.py foot`

- **Shoulders** were the right way round in all 33 moments checked by eye. In 27 of those the player seemed to be moving the other way, so they were the hard ones.
- **Hips** agree with the shoulders 99.5% of the time where both are sure.
- **Which leg met the ball:** right in 90% of 29 moments checked by eye.
- **Left or right foot, by the player's own body:** right in all 28 labelled shots and in 87% of 30 receptions checked by eye. The clips below are the harder test, and there it was right in only 7 of 11. Until that is understood, treat a foot below 90% as unknown. The code does not do so yet.

### Touches and Receptions

`eval/touches_check.py`, `eval/receptions_check.py`, `training/fit_chances.py`. The dataset says who received each pass and who played it. The method was built on the first 32 minutes. The last 16 were looked at once it was finished.

| What the Labels Say | Last 16 Minutes | First 32 Minutes |
|---|---|---|
| A player was on the ball: found, with the right player | 81% of 263 | 84% of 722 |
| A player received a pass: found, with the right player | 72% of 125 | 76% of 362 |
| Who passed it: the same player | 81% of 85 | 90% of 248 |

Players whom nobody in the picture could be matched to are left out (5 to 8% of moments). Half of the touches fall within a tenth of a second of the label.

**The chances mean what they say.** That matters more than the share found, because anything built on top can use the sure ones and leave the rest. On the last 16 minutes:

| | Doubtful | | | | Sure |
|---|---|---|---|---|---|
| It says a pass was received with a chance of | 22% | 49% | 71% | 86% | 96% |
| It was | 20% of 25 | 44% of 25 | 75% of 28 | 80% of 20 | 98% of 82 |
| It says a player touched the ball with a chance of | 28% | 51% | 71% | 86% | 93% |
| They did | 32% of 38 | 38% of 39 | 71% of 90 | 89% of 106 | 94% of 194 |

The whole half holds 734 possible receptions, and 407 of them are at least 80% sure.

**Two things changed after the last 16 minutes had been looked at,** so they are no longer a clean test, and the next one needs another recording:

- **How silence in the labels is counted.** At first only 81% of the surest receptions seemed right. Most of the others were moments the labels say nothing about. Of 23 such moments, rated 60% or more and looked at by eye, 19 were real, 2 were not and 2 were unclear. The labels sometimes leave a reception out or give it a second late. A touch now counts as right if the labels name the same player next, and is left out where they cannot tell. Over the whole half this decides 38 of 633 receptions. Without it, those rated 90% or more would be right in 91% instead of 97%.
- **Who sent the ball.** A ball that rolls close past somebody was sometimes taken for their pass. A doubtful touch is now skipped if a likelier one came before it, and each passer has a chance of their own. Judged on parts of the half it was not fitted on, it says 51, 73, 85 and 95%, and is right in 60% of 10, 66% of 44, 89% of 53 and 95% of 219.

### Twelve Clips, Judged on Film

Drawn at random from the receptions rated surest, at most two for each player. Each film was compared by hand with the sentences written below it. Out of 72 sentences 58 were judged right or wrong, 5 could not be settled from the film, and 9 were left open.

| What the Sentence Says | Right |
|---|---|
| First touch: who, and that they got the ball | 12 of 12 |
| Where the ball went after it | 8 of 8 |
| Pressure: who was close, and how they moved | 7 of 7 |
| Weight of the pass | 9 of 10 |
| How it came: from whom, and from which side | 7 of 10 |
| What they used: which foot | 7 of 11 |
| **All** | **50 of 58** |

- **The foot** is right when it is sure and close to a coin toss when it is not: 5 of 5 that said 90% or more, 2 of 6 below that. By its own chances it should have had 9 or 10 of the 11 right.
- **How it came** went wrong three times within one minute of play. One was a blocked shot that came off an opponent. In one the ball came from the left and not from the right. For the third no reason was given.
- **Weight of the pass** went wrong once, where the linesman's flag was taken for the ball for a moment.
- One note was no mistake in the football but one in the wording: the sentence said the ball had been lost on its way, and the film showed it followed all along.

Twelve clips from one half are enough to find faults, not to put a number on how often they happen.

### Known Limits

- **People are lost and found again.** In one minute a player is spread over 2.8 tracks on average, and the longest covers 72% of it. Inside a track, 94% of the frames belong to the same person. Profiles need names that hold for a whole half, so this is the next thing to mend.
- **Light touches are missed** when they hardly change the ball's course.
- **Hard shots blur the ball.** It is often lost for the first frames after a strike, and only 52% of labelled touches around shots were found.
- **The live ball still lands a little beyond the player's feet:** 0.34 m at 3,388 labelled touches in eight matches, and 0.41 m between 60 and 75 m from the camera. Why that much is left is not known. Until 2026-12-24 it was 1.10 and 1.40 m, because the live system took the middle of the ball for a point on the grass. Now it counts the ball's height of 0.11 m, as `read(folder, cal=...)` does. Between 60 and 75 m the ball is within reach of the player in 83% of touches instead of 39%. A player who keeps the ball is named as having it in 71.7% of moments instead of 65.3%, and somebody else in 6.6% instead of 6.4%. Passes it is at least 50% sure of are real in 79.5% of cases (79.3% before) and cover 67.4% of the labelled ones (66.0% before).
- **Other white things** are taken for the ball now and then. In one of the twelve clips it was the linesman's flag, only for a moment, but the weight of the pass came out wrong. The next round of teaching the ball finder should include such flags.
- **Standing players** can be read as facing the wrong way.

## Faults in the Prediction So Far

Found by an outside review and confirmed on the labels or in the code. The published scores predate any fix.

- **Mended in teaching on 2026-12-24.** The model was told "has the ball" at arrival, although its input is from 0.6 s earlier, when the ball was within 1.5 m of the player in only 5% of labelled cases and 7% of video cases. That made its scores on video look better than they were live. Asked with what the live system knows, the same network got the play right 0.9 points less often (0.4 to 1.5) and the receiver 0.5 (−0.2 to 1.1). Even when it is true, "has the ball" does not clearly help, so networks are taught without it now. `tests/test_known_in_time.py` fails if anything a network is told comes from later than the live system can know. The weights that ship were taught with it and still get the live one. The code for that is marked `HAS-BALL SHIM` and goes with the next weights.
- "Through" can only be a completed pass; the same ball cut out is called something else. Whether a pass arrives is never predicted.
- The "before" and "arrival" questions always share one answer, so there are far fewer independent examples than questions: 13,094 about the receiver come from 6,483 spells on the ball. The ranges in `docs/ideas/` treat a whole match as one example, so they allow for this. The ranges in the README count each minute as one and are too narrow. `training/ablate.py` now counts whole matches as well (`eval/ranges.py`).
- The two test matches were part of the comparison that chose the shipped model, so they are no longer a clean test. Since then neither the comparison nor `training/moments.py` reads them; only `ablate.py final test` does.
- `training/history.py` is for showing facts to a person. It reads up to the moment itself and must not feed a model.
