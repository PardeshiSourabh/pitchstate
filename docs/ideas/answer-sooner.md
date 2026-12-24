# Answer Sooner

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). Parked: on video it gains less than its bar asks for. Not built.

## 1. The Football Reason

Players decide late. In the last half second a teammate checks their run, an opponent steps across, or the ball sits up. Whoever has to guess the next pass from a picture that is 0.6 seconds old misses exactly that.

## 2. The Situation

Every live question, all match long.

## 3. What It Adds

Newer positions. By definition, the older picture cannot hold them.

## 4. How to Measure It

The live system is about 0.66 seconds behind the video. Only 0.06 of that is computing. The rest is a wait on purpose (`LAG` in `pitchstate/track.py`), so that each answer can be corrected with what came next.

The idea is to give two answers: a quick one for the prediction, after 0.2 seconds, and the careful one for the record, as today.

## 5. What Would Prove It Wrong

**Is the quick picture good enough? Nearly.** The tracker was run again with shorter waits on 4-minute clips of eight matches, whose boxes were checked by hand:

| Wait | Right Name | Typical Position Error | Typical Speed Error | Ball Within 1 m of the Careful Answer |
|---|---|---|---|---|
| 0.6 s | 84.0% | 0.24 m | 0.54 m/s | |
| 0.4 s | 83.9% | 0.24 m | 0.55 m/s | 95.8% |
| 0.2 s | 83.8% | 0.24 m | 0.58 m/s | 93.4% |
| None | 83.6% | 0.26 m | 0.73 m/s | 90.2% |

Players hardly suffer. The ball does: one time in fifteen, a quick answer puts it somewhere else, or does not know. The last column counts only moments where the careful answer was sure. These clips were run before the live ball's height was counted.

**Does the prediction get better? On video, not enough.** The bar, set before looking: with 0.2 seconds the receiver is right at least 1.0 point more often on video, and the whole range is above zero.

The network has the design of the one that ships and is taught again for each wait, always without the match it is judged on. The tracker waits exactly as long as the inputs are old. Six networks were taught for each match and wait, each from a random start of its own. The numbers are for four of them averaged, as they ship, over all 15 ways of picking four. Every row answers the same questions, 7,616 about the play and 3,525 about the receiver:

| Known Before the Question | Right Receiver, Video | Right Receiver, Labels | Right Play, Video | Right Play, Labels |
|---|---|---|---|---|
| 0.6 s, as today | 46.6% | 46.2% | 47.8% | 49.6% |
| 0.4 s | 46.7% | 47.5% | 48.1% | 50.6% |
| 0.2 s | 47.2% | 48.6% | 48.1% | 50.9% |

- **0.2 seconds gain 0.6 points for the receiver on video** (0.1 to 1.1), in 6 of 8 matches. That misses the bar. One network by itself gains 0.8 and six averaged gain 0.3, so averaging more of them does part of the same work.
- **0.4 seconds gain the receiver nothing clear on video:** 0.2 points (−0.2 to 0.5).
- **The play gains nothing clear on video:** 0.3 points with 0.4 seconds (0.0 to 0.7), and 0.3 with 0.2 (−0.7 to 1.4).
- **The network is a little less surprised by who gets the ball:** 1.8% (0.5 to 3.1%) with 0.2 seconds on video. So the newer picture does help, but it seldom changes the first choice.
- **From labels, the same questions gain 2.3 points** (0.8 to 3.9), in all eight matches. On video 1.7 of the 2.3 are missing.

**That gap is the most useful thing this check found.** Newer positions hold a real gain, and most of it is lost between the film and the network. The likely reason is that the quick picture is too rough. The other possible reason is that labels are smoother than video and hold a little of what comes next. Which of the two it is has not been checked.

So the idea is parked, and the live system goes on waiting 0.6 seconds.

**Before anybody comes back to it, or teaches the ball finder again,** find out where the 1.7 points go. Put the labelled value into the inputs from video, one kind at a time, and see how much of the gain comes back: the ball where it is more than 5 m off, speeds that jump, players who are missing. A wrong name cannot be the reason by itself, because these inputs take every player's name from the labels. A track that changes from one person to another shows only as a jump in speed or as somebody missing. If nothing brings the gain back, the labels knew too much. The answer says which part of finding people and the ball is worth mending first. It needs no recording.

It is worth another look when the same questions from video gain at least 1 point. Then it also has to hold on matches nobody has used, and people must not find the quicker answers too restless to follow.

## 6. What Could Fool Us

- **The pass is already on its way.** The shorter the wait, the more questions are asked while the leg is swinging. Without the 442 passes played within a quarter of a second of the question, the receiver gains 0.5 points on video (−0.3 to 1.3) and 2.4 on labels (0.4 to 4.4).
- **Labels are smoother than video** and may hold a little of what comes next. That is why the gain on video is the one to believe.
- **Familiar matches.** Six of the eight also taught the networks that find people and the ball. On a new match the ball is harder to find, and a quick answer may suffer more. The other two hold only 176 of these questions, too few to say anything (gain 1.0, 3.7 either way). A half of each read from video would give about 1,500 and leave 1.4 points either way. That is enough to notice a gain of 2 points, not one of 1.
- **Quick answers flicker.** A name or the ball may jump and be put right 0.4 seconds later. The page should show the careful picture and take only the prediction from the quick one.

## What It Would Take

The tracker gives a second, quicker answer beside the careful one, and the network that ships is taught again on inputs from 0.2 seconds before the question (`SHIFT` in `pitchstate/features.py`). Its design stays the same.
