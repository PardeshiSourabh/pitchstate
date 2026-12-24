# Answer Sooner

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The cheap checks are done and passed. Not built.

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

Players hardly suffer. The ball does: one time in fifteen, a quick answer puts it somewhere else, or does not know. The last column counts only moments where the careful answer was sure.

**Does the prediction get better? Yes.** A network with the design of the one that ships, given pressure and passing lanes as well, was trained again on labelled positions, with each match judged by the other seven, on 26,262 questions:

| Known Before the Question | Right Play | Right Receiver | Receiver in the Top Three |
|---|---|---|---|
| 0.6 s, as today | 48.5% | 47.0% | 80.0% |
| 0.4 s | 48.8% | 48.7% | 81.4% |
| 0.2 s | 49.8% | 49.8% | 82.5% |
| Nothing missing | 50.4% | 52.0% | 83.4% |

With 0.2 seconds the receiver is right 2.8 points more often (2.2 to 3.4) and the play 1.3 points (1.0 to 1.7), both in all eight matches. In surprise, that is 5.5% less about the receiver, against 0.5 to 0.9% for knowing the player's own history. Nothing else tried so far comes close.

**Does it hold with positions read from video? Yes, for the receiver.** What the networks saw in the same eight matches was run through the tracker twice, once with each wait, and the prediction was taught and judged on the results. The bar, set before looking, was 1 point for the receiver.

| Wait | Right Play | Right Receiver | Receiver in the Top Three |
|---|---|---|---|
| 0.6 s, as today | 47.7% | 45.8% | 80.1% |
| 0.2 s | 48.2% | 47.6% | 82.0% |

The receiver gains 1.9 points (0.6 to 3.1) on 3,536 questions, in 7 of 8 matches. The play gains 0.5 on 7,630, which could be chance (−0.6 to 1.6).

It would count against the idea if the receiver gained less than 1 point on matches nobody has used, or if people found the quicker answers too restless to follow.

## 6. What Could Fool Us

- **The pass is already on its way.** The shorter the wait, the more questions are asked while the leg is swinging. That is part of the gain, but not all of it. Without the passes played within a quarter of a second of the question, 1.4 points are left on video (0.2 to 2.7) and 2.8 on labels (2.2 to 3.4).
- **Labels are smoother than video** and may hold a little of what comes next. That is why the smaller gain on video is the one to believe.
- **The network was told too much.** As the ball arrives it was told that the player already has it, with either wait. The live system does not know that yet. The comparison has to be run again without it.
- **Familiar matches.** Six of the eight also taught the networks that find people and the ball. On a new match the ball is harder to find, and a quick answer may suffer more. The other two gain 2.8 points, but they hold only 176 questions, so the true gain there could be anything from −3 to +9. They need a recorded half each before they can say anything.
- **Quick answers flicker.** A name or the ball may jump and be put right 0.4 seconds later. The page should show the careful picture and take only the prediction from the quick one.

## What It Would Take

The tracker gives a second, quicker answer beside the careful one, and the network that ships is taught again on inputs from 0.2 seconds before the question (`SHIFT` in `pitchstate/features.py`). Its design stays the same.
