# Pitchstate

Pitchstate watches a football match on video and writes down, ten times a second, what each player could see and do: where they are, which way their body faces, which side the pressure comes from, which passes are open. From that it predicts every player's next play, not only the one on the ball.

Public football datasets mostly stop at positions and events. Pitchstate makes the missing fields from ordinary video, live, and marks every value as **measured**, **estimated** or **unknown**, with a confidence that has been compared with labels.

The project began with a belief: that body direction, pressure and open lanes are what next-play models lack. Tested on 9,559 real decisions, **they added nothing** beyond position and speed. That result is below, along with what does work.

## What It Records

| Group | Fields |
|---|---|
| Player | Position, speed, acceleration, team, shirt number, body direction |
| Ball | Position, speed, height, on the ground or in the air, who controls it |
| Pressure | Seconds until each opponent could arrive, and from which side of the body |
| Options | For each teammate: chance a ground pass gets through, space around them, direction, whether the passer is facing them |
| Events | Passes with length, height and direction, dribbles, shots, challenges, losses, ball out of play |
| Next play | For all 22 players: chance of each kind of play, and of each receiver |

Every column is described in [docs/data-format.md](docs/data-format.md).

## Results

Accuracy is measured on two matches that no network was trained or tuned on. The first uses the same camera as most training matches; the second uses a different camera with a softer picture.

### Live Speed

One full 45-minute half, played at true speed through every stage on an RTX 4070 Ti SUPER:

| | |
|---|---|
| Updates delivered | 27,043 of 27,043, ten a second |
| Typical delay | 0.66 s, of which 0.6 s is deliberate |
| Slowest 5% | 0.69 s or more |
| Longest delay | 0.78 s |
| Graphics memory | 2.1 GB |

That run used a smaller stand-in for the prediction model. The model that ships was checked live for one minute, at the same speed and delay.

In a separate run all four stages were killed, one at a time, and restarted. Every moment was saved once, and the 10 seconds the video reader missed were marked as a gap. Right after a restart the feed was up to 11 seconds behind until it caught up.

### Positions, Names and the Ball

| | Unseen match, same camera | Unseen match, different camera |
|---|---|---|
| Someone tracked within 2 m of each player | 99.3% | 97.3% |
| Typical position error | 0.17 m | 0.21 m |
| Right name on the player | 83% | 61% |
| Right team | 97% | 91% |
| Ball sightings called "measured" that were the ball, checked by eye | 46 of 46 | 46 of 46 |

These come from 4-minute clips with hand-checked boxes. Position error counts players with the right name. Over the full 45-minute half of the first match, scored against the dataset's less exact positions, the typical error is 0.44 m and names are right 76% of the time. Against the dataset's positions exactly as supplied, without correcting their offset, it is 1.7 m on that half and 3.6 m on the second match's clip.

### Events

Passes on the full unseen half, 511 labelled:

| Keep passes with a confidence over | Labelled passes found | Reported passes that were real |
|---|---|---|
| 0 | 86% | 35% |
| 0.3 | 68% | 61% |
| 0.5 | 59% | 74% |

Tackles, shots, lost balls and ball out of play are mostly wrong. Their confidences say so, and the viewer hides them.

### When It Says It Is Sure

Values given at least 90% confidence, on the full unseen half (first match) and the clip (second match):

| | Said | Right, same camera | Right, different camera |
|---|---|---|---|
| Position within 1 m | 96% | 90% | 90% |
| Name | 95% | 91% | 82% |
| Body direction within 30°, fast runners | 95% | 96% | 96% |
| Pass is real | 93% | 100% of 48 | too few |

### Next Play

Each of ten matches was predicted by models that never saw it. Every question is asked 0.6 seconds early.

| What the model is told | Right play | Right receiver | Receiver in top three |
|---|---|---|---|
| Rule: the most common play, to the nearest open teammate | 32.0% | 25.7% | 67.7% |
| Positions and speed, from video | **47.8%** | **46.2%** | **80.3%** |
| The same, plus pressure and options | 47.7% | 46.4% | 80.5% |
| The same, plus body direction | 47.5% | 46.6% | 80.2% |
| Positions and speed from the dataset's labels | 49.8% | 47.1% | 80.4% |

- **Prediction from live video works.** It beats the simple rule by 16 points on the play and 21 on the receiver, and comes within 2 points of using the dataset's own positions.
- **The new fields did not help.** From positions and speed to all the new fields, the change is −0.3 points on the play (95% range −0.9 to +0.3) and +0.4 on the receiver (−0.9 to +1.7).

The table is from before two faults were mended ([list](docs/capture.md#faults-in-the-prediction-so-far)), and the two test matches are among the ten. It will be measured again with the next weights. One of the faults told the networks something the live system cannot know yet. Taught without it, they do as well on the other eight matches: 47.6% for the play and 46.2% for the receiver, against 47.5% and 46.0% on the same 7,726 questions.

Pressure and options are worked out from positions, so the network may already find them by itself. Body direction is new information, but it is unknown or unsure for many standing players, which may hide a small effect. The model that ships uses positions and speed only.

## How It Works

```
video ─▶ perceive ─▶ state ─▶ predict ─▶ api ─▶ viewer
         (GPU)         │         │
                       └─────────┴──▶ record (Parquet)
```

Each stage is its own process. Redis Streams carry messages between them.

1. **Perceive** reads the video and finds people, the ball, body direction and shirt numbers. People come from RF-DETR; the ball, body direction and identity networks were trained for this project.
2. **State** follows 22 named players and the ball through occlusions, then works out pressure, options and events. It answers 0.6 seconds late on purpose, because seeing a little of the future removes most mistakes.
3. **Predict** asks the same question for every player: what would you do if the ball came to you now?
4. **Record** saves everything as Parquet, and **api** streams it to the viewer.

If the graphics card falls behind, moments are skipped and marked as a gap, never silently lost. Any stage can be stopped and restarted during a match. The state stage continues from its last snapshot.

### Labels Nobody Had to Draw

- **Body direction** has no labels in the dataset. A sprinting player faces where they run, so running players supply labels for free. For standing players, a pose model supplies a second opinion while training, and is not needed live.
- **The ball** is a few pixels wide, and the dataset's ball track is a reconstruction. The ball network was trained in three rounds, each using the previous network's certain sightings, and its mistakes on boots, hands and heads as counter-examples.
- **Camera calibration** uses the pitch points supplied with the dataset. The camera's height, needed to tell how high the ball is, is worked out from how tall players appear.

## Run It

You need Docker with the NVIDIA container toolkit, and a graphics card with 4 GB free.

```bash
cp .env.example .env            # choose the match and the video folder
docker compose up --build
```

| Page | Address |
|---|---|
| Viewer | http://127.0.0.1:3100 |
| API documentation | http://127.0.0.1:8100/docs |
| Dashboards | http://127.0.0.1:3101 |

A match is a folder in `matches/` with a line-up, a calibration and the video's location; `training/make_match.py` writes one from the dataset. Trained weights go in `weights/` and are not in the repository. The footage is not included: accept its terms at [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) and download it with your own account.

```bash
python -m pytest                          # tests, no video or graphics card needed
python eval/live_run.py MATCH 2700        # a full half at true speed, every delay timed
python eval/live_run.py MATCH 240 --break # kill and restart every stage during a match
```

`infra/` holds Terraform modules for one private machine with a graphics card on Google Cloud. They pass validation and have not been applied.

## Limits

- **Fixed camera only.** The whole pitch must stay in view. Television footage, with cuts and moving cameras, is not supported.
- **The line-up is given.** Names, shirt numbers and starting positions are supplied before the match, and substitutions are not handled.
- **Names drift** when players bunch together, most of all with an unfamiliar camera.
- **Body direction has no hand-labelled score yet.** The figures above use running players, whose direction is known from their movement. Standing players are harder.
- **University matches, two of them held out.** Results for professional football may differ.
- **Physical strength cannot be seen,** so it is not reported.

## Credit

Footage and labels: [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The boxes, numbers and event labels are theirs; positions were corrected for a slowly varying offset before use. People are found with [RF-DETR](https://github.com/roboflow/rf-detr) (Apache 2.0). Code in this repository is under the [Apache 2.0](LICENSE) licence.
