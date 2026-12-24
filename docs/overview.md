# Pitchstate: Overview and Known Bottlenecks

## What It Is

Pitchstate watches a football match through one fixed camera that sees the whole pitch. Ten times a second it writes down where all 22 players and the ball are, how fast each player moves, which way their body faces, who is closing in, which passes are open and what just happened. It then predicts, for every player, what they would do next and who they would pass to. It runs live, about 0.66 seconds behind the video, on one consumer graphics card (RTX 4070 Ti SUPER).

The goal is close prediction of each player's next play, using all the information available, and filling the gaps in public football data along the way.

## How It Works

1. **Perceive.** RF-DETR finds people. Three small networks trained for this project find the ball, body direction and shirt identity.
2. **State.** Follows 22 named players and the ball, then derives speed, pressure, passing lanes and events. Each value is marked measured, estimated or unknown, with a confidence.
3. **Predict.** A small transformer looks at the players as a set and answers two questions: which kind of play, and which teammate receives it.
4. **Record and show.** Parquet files, a live API, a viewer beside the video, and dashboards.

The stages are separate processes joined by Redis Streams, and each one can restart mid-match.

## The Prediction Task

A question is asked one second before a player gets the ball, when it arrives, and every second while they keep it. The model may only use what was known 0.6 seconds before the question, because the live system answers 0.6 seconds late. The answer is one of seven plays, plus the receiver when it is a pass:

| Play | Meaning |
|---|---|
| simple | Short or medium pass, sideways or back |
| forward | Short or medium pass forward |
| through | Forward pass played beyond the receiver, past at least three opponents |
| long | Long pass |
| keep | Holds or carries the ball for two more seconds, or carries it 6 m |
| finish | Shot or cross |
| lose | Dispossessed, miscontrolled or a rushed clearance |

Set pieces are left out.

## The Data

SoccerTrack v2: ten full university matches, 25 frames a second, CC BY 4.0. Players are pseudonymous.

- 33,140 questions from the dataset's own labels, and 9,559 with inputs read from video by this system.
- Split: train 117092, 118575, 118576, 118577, 118578, 128058. Tuning 117093, 132877. Test 128057, 132831.
- Also available and **not used by the model**: every earlier pass, duel, foul, shot and goal with its player; passing pairs; the score; the clock; distance run and sprints; each player's listed position (GK, CB, LB, CM, RM, CF and so on); match dates; 58 players who appear in two or more of the ten matches.
- Every pass label names the zone it began and ended in, such as `From8To15`: 18 zones, six along the pitch and three across. For 204 of 1,355 failed passes a label names the teammate, mostly one who did reach the ball and then lost the duel. The others do not say who the pass was meant for.
- Not available: player ability ratings, height, weight, preferred foot as a listed field, coach instructions, league table.

## Results So Far

Each of the eight matches that are not test matches is predicted by four networks that never saw it. Together they hold 8,017 questions from video. The receiver columns count the 3,696 whose receiver both the video and the labels can place.

| What the model is told | Right play | Right receiver | Receiver in top three |
|---|---|---|---|
| Most common play, nearest open teammate | 32.9% | 24.7% | 67.1% |
| Positions and speed, from video | 47.6% | 45.5% | 80.2% |
| Plus pressure and passing lanes | 47.2% | 46.4% | 80.5% |
| Plus body direction | 46.9% | 46.5% | 80.6% |
| Positions and speed from the dataset's labels | 49.4% | 46.2% | 79.8% |

Measured on 2026-12-24 with the networks taught as the ones that ship: ten rounds on labelled questions, then five on film.

## Known Bottlenecks

### Prediction, the Main One

1. **The model sees one frozen moment.** It has positions and speeds, and no memory of how the attack built up, what the player did before, the score, or who the player is. For the receiver, plain versions of all four have been tried on top of it since: only the player's own history added anything, and not much ([proposals](ideas/learning-design.md)).
2. **Derived features did not help.** Pressure and passing lanes are calculated from positions the model already has. With them and body direction the network gets the play right 0.7 points less often (95% range −0.9 to −0.4) and the receiver 1.1 points more often, which may be chance (−0.1 to +2.3).
3. **Body direction has not had a fair test.** It is read well for runners (within 30° for 96% of confident readings), but for them it mostly repeats their movement. For standing players, where it should matter, the reading is least certain and has not been scored against enough hand labels.
4. **Better positions are not the answer alone.** The dataset's own positions raise the play score by only 1.8 points.
5. **The ceiling is unknown.** Two good players may choose differently in the same situation, so some of the error cannot be removed. How much is not measured.
6. **The seven plays are coarse and lopsided,** and "keep" depends on a two-second rule. Some misses may be label definitions rather than bad predictions.
7. **Few matches.** Ten matches limit anything about individual players, and most players appear in only one.
8. **It answers late on purpose,** 0.6 seconds behind. With 0.2 seconds the receiver would be right 0.6 points more often on video (0.1 to 1.1), too little to build it yet ([Answer Sooner](ideas/answer-sooner.md)).

### Perception

9. **Names.** Right 83% of the time on a familiar camera and 61% on an unfamiliar one, in 4-minute clips; 76% over a full half. Features tied to a player's identity inherit these errors when they come from video.
10. **The ball is hidden at players' feet.** It is clearly seen in 59% of live play on a full unseen half.
11. **Events.** Keeping confident passes only, 74% are real and 59% of labelled passes are found. Tackles, shots and lost balls are mostly wrong.
12. **The dataset's positions are offset** by up to several metres near corners, and its ball track is interpolated between events rather than measured.
13. **Fixed camera only,** with the line-up supplied before the match and no substitutions.

## What Good Help Looks Like

Proposals so far are in [How Pitchstate Should Learn](ideas/learning-design.md).

Do not list features. Start from a reason a player would choose one play over another, then work towards something measurable. For each idea give:

1. **The football reason,** in one or two sentences.
2. **The situation** in which it should matter, and roughly how often that occurs.
3. **What it adds** that positions and speeds at that instant do not already contain.
4. **How to measure it** from the data listed above, using only what was known before the decision.
5. **What would prove it wrong,** as a cheap check on the raw data before any model is trained.
6. **What could fool us,** such as leaking the answer, or standing in for something simpler.

An idea that cannot fill in point 3 or point 5 should be dropped.
