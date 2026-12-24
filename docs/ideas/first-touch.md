# First Touch

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The signal exists (`pitchstate/spells.py`), and the cheap check is mixed. No model uses it, and none should until people have looked at the clips and agree with them.

## 1. The Football Reason

The first touch gives a player away. Taken forward and into space, it says attack. Taken across the body, it says they are looking for the other side. The pass before it matters just as much: a ball that comes too hard, too softly or bouncing costs time, and with somebody closing in there may be only one thing left to do.

## 2. The Situation

Every time a player receives the ball: 350 to 550 times in a half. In nearly three out of four of those they take at least one more touch, so there is something to set up.

## 3. What It Adds

Positions and speeds at that instant do not say which way the ball was taken, with which foot, how hard and how high it came, or how far it ran away.

## 4. How to Measure It

From a recording, for each reception: speed, height, bounces and side of arrival; how much faster the player had to go to meet it; foot; direction and distance of the ball half a second later; the nearest opponent, and how fast they were closing. Film clips with these numbers written out can be made with `eval/receptions_page.py`.

## 5. What Would Prove It Wrong

The recorded half has 278 receptions where a player took two touches or more and then sent the ball away, after 1.4 seconds in the typical case. In which direction? Each piece of the half was judged by a rule learned from the rest.

| What Is Known | Within 45° | Half of the Guesses Are Off by Less Than |
|---|---|---|
| Chance | 25% | 90° |
| Which way they face and run, where the ball came from, the nearest opponent, the goal, their place | 48% | 46° |
| and the first touch | 55% | 39° |

That gain of 7 points (2 to 12) comes almost entirely from those who play quickly:

| Ball Sent Away | Receptions | Gain From the First Touch |
|---|---|---|
| Within 1.16 seconds | 108 | 14 points (5 to 23) |
| Later | 170 | 3 points (−4 to 9) |

**So it is worth measuring, but today it comes too late to help the live prediction.** It takes up to half a second to see where the touch sent the ball, and the live system answers 0.66 seconds late. That makes 1.16 seconds, and by then most of the gain is gone. A quicker system would change this. With an answer after 0.26 seconds the first touch would be known 0.76 seconds after it happened. The ball is still there in 86% of these receptions, and the gain on those is 7 points (2 to 12). See [Answer Sooner](answer-sooner.md). For a player's profile, or for looking back at a match, the delay does not matter.

What comes before the touch counts as well, on 306 to 316 receptions:

- **An opponent close by changes everything.** With somebody within 4.6 m (a third of receptions), players keep the ball for 0.8 seconds on average, play it first time in 46% and lose it in 21%. With nobody within 8.8 m (another third) it is 1.5 seconds, 16% and 1%.
- **A harder pass runs further off the foot,** but only a little: the ball leaves the first touch at 4.1 metres a second after the hardest third of passes, and at 3.3 after the softest.
- **How high the ball arrives** made no difference that one half could show.

It would count against the idea if, on more recorded halves:

- the gain for balls sent away within 1.16 seconds fell below 5 points;
- people who look at the clips often disagree with what is written under them.

## 6. What Could Fool Us

- **One pass counted twice.** If a single roll of the ball is cut in two by mistake, the "first touch" and the "next ball" are the same ball, and of course they agree. That is not the whole story: where the ball was kept for 0.8 seconds or more and was still within 1.5 m after half a second, the gain is 8 points (3 to 14).
- **Weak touches are missed.** A light touch that hardly changes the ball's course is not found, so what is called the first touch is sometimes the second.
- **Which foot** is often wrong when it is not sure. In twelve clips judged on film it was right in 7 of 11: in all 5 that said 90% or more, and in 2 of the other 6. When this is taken up again, a foot should count only at 90% or more and be called unknown below that. See [Recording a Match](../capture.md).
- **One half, one camera.** Everything here comes from the first half of one match, and the smaller groups are small.
