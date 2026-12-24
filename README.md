# Pitchstate

Pitchstate watches a football match on video and writes down, ten times a second, what each player could see and do: where they are, which way their body faces, which side the pressure comes from, which passes are open. From that it predicts every player's next play, not only the one on the ball.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/demo-still.jpg">
  <img src="docs/media/demo.webp" width="968" alt="A football pitch from the side, with a ring and a shirt number under every player and a circle around the ball. Below it, a map of the pitch with lines from the player on the ball to the likeliest receivers, and those receivers with their chances. Four passes are played, and each joins a list with the forecast made 0.6 seconds before it.">
</picture>

Twelve seconds of a match that no network learned from. They were chosen for having the most passes, before anyone looked at the forecasts. The player who got the ball was the first choice for two of the four passes and the second choice for the other two. There is also a [still picture](docs/media/demo-still.jpg). The film is from [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) ([CC BY 4.0](LICENSE-DATA.md)), cut out along the pitch lines and drawn on.

Public football datasets mostly stop at positions and events. Pitchstate makes the missing fields from ordinary video, live, and marks every value as **measured**, **estimated** or **unknown**, with a confidence that has been compared with labels.

The project began with a belief: that body direction, pressure and open lanes are what next-play models lack. Tested on 8,017 real decisions, **they added nothing** beyond position and speed. That result is below, along with what does work.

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

Each of eight matches was predicted by four networks that never saw it. Every question is asked 0.6 seconds early, 8,017 of them in all. The receiver columns count the 3,696 whose receiver both the video and the labels can place.

| What the model is told | Right play | Right receiver | Receiver in top three |
|---|---|---|---|
| Rule: the most common play, to the nearest open teammate | 32.9% | 24.7% | 67.1% |
| Positions and speed, from video | **47.6%** | **45.5%** | **80.2%** |
| The same, plus pressure and options | 47.2% | 46.4% | 80.5% |
| The same, plus body direction | 46.9% | 46.5% | 80.6% |
| Positions and speed from the dataset's labels | 49.4% | 46.2% | 79.8% |

- **Prediction from live video works.** It beats the simple rule by 15 points on the play and 21 on the receiver, and comes within 2 points of using the dataset's own positions.
- **The new fields did not help.** Told all of them, the networks get the play right 0.7 points less often (95% range −0.9 to −0.4). They get the receiver right 1.1 points more often, but that may be chance (−0.1 to +2.3). Play and receiver taken together come out the same.

The two test matches are not in the table. What was wrong with earlier versions of it is listed in [Faults in the Prediction So Far](docs/capture.md#faults-in-the-prediction-so-far).

Pressure and options are worked out from positions, so the network may already find them by itself. Body direction is new information, but it is unknown or unsure for many standing players, which may hide a small effect. The model that ships uses positions and speed only.

## How It Works

```
video ─▶ perceive ─▶ state ─▶ predict ─▶ api ─▶ viewer
         (GPU)         │         │
                       └─────────┴──▶ record (Parquet)
```

Each stage is its own process. Redis Streams carry messages between them.

1. **Perceive** reads the video and finds people, the ball, body direction and shirt numbers. It is the only stage that needs a graphics card. People come from RF-DETR; the ball, body direction and identity networks were trained for this project.
2. **State** follows 22 named players and the ball through occlusions, then works out pressure, options and events. It answers 0.6 seconds late on purpose, because seeing a little of the future removes most mistakes.
3. **Predict** asks the same question for every player: what would you do if the ball came to you now?
4. **Record** saves everything as Parquet, and **api** streams it to the viewer.

If the graphics card falls behind, moments are skipped and marked as a gap, never silently lost. Any stage can be stopped and restarted during a match. The state stage continues from its last snapshot.

### Labels Nobody Had to Draw

- **Body direction** has no labels in the dataset. A sprinting player faces where they run, so running players supply labels for free. For standing players, a pose model supplies a second opinion while training, and is not needed live.
- **The ball** is a few pixels wide, and the dataset's ball track is a reconstruction. The ball network was trained in three rounds, each using the previous network's certain sightings, and its mistakes on boots, hands and heads as counter-examples.
- **Camera calibration** uses the pitch points supplied with the dataset. The camera's height, needed to tell how high the ball is, is worked out from how tall players appear.

## Run It

### One Recorded Minute, Without a Graphics Card

You need Docker. The repository holds one minute of a match exactly as the first stage read it from the film: every person, body direction and ball sighting, but no picture. It also holds the network that predicts the next play.

```bash
git clone https://github.com/PardeshiSourabh/pitchstate
cd pitchstate
docker compose --profile sample up --build
```

| Page | Address |
|---|---|
| Viewer | http://127.0.0.1:3100 |
| API documentation | http://127.0.0.1:8100/docs |
| Dashboards | http://127.0.0.1:3101 |

The minute plays again and again until you stop it. The delay it shows leaves out the time it takes to read a film. After the first minute, `docker compose cp record:/app/out/sample saved` copies what was recorded into a folder named `saved`.

Press Ctrl+C to stop. `docker compose --profile sample down --volumes` removes the containers and everything they saved.

### From the Film, With an NVIDIA Card

You need Docker with the NVIDIA container toolkit, and a graphics card with 4 GB free.

1. Accept the terms of [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) with your own Hugging Face account. Then download one clip of four minutes (291 MB):

   ```bash
   pip install huggingface_hub
   hf auth login
   hf download atomscott/soccertrack-v2 mot/clips/128057.mp4 --repo-type dataset --local-dir video
   ```

2. Put `ball.pt`, `direction.pt` and `identity.pt` from the [releases](https://github.com/PardeshiSourabh/pitchstate/releases) into `weights/`.
3. Run `docker compose --profile video up --build`. The first start also downloads RF-DETR's weights (about 400 MB).

The viewer now shows the film with every player outlined.

A match is a folder in `matches/` with a line-up, a calibration and the place of its video. `training/make_match.py` writes one from the dataset, and `.env.example` shows how to choose another.

### Tests

They need Python 3.12 or newer, and no video or graphics card.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

The live speed above was measured with `eval/live_run.py`, which plays a match at true speed and times every update. With `--break` it also kills and restarts every stage.

`infra/` holds Terraform modules for one private machine with a graphics card on Google Cloud. They pass validation and have not been applied.

## Limits

- **Fixed camera only.** The whole pitch must stay in view. Television footage, with cuts and moving cameras, is not supported.
- **The line-up is given.** Names, shirt numbers and starting positions are supplied before the match, and substitutions are not handled.
- **Names drift** when players bunch together, most of all with an unfamiliar camera.
- **Body direction has no hand-labelled score yet.** The figures above use running players, whose direction is known from their movement. Standing players are harder.
- **University matches, two of them held out.** Results for professional football may differ.
- **Physical strength cannot be seen,** so it is not reported.

## Credit

Footage and labels are from [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) (release 1.2) by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The boxes, numbers and event labels are theirs; positions were corrected for a slowly varying offset before use. Please cite their paper, [SoccerTrack v2: A Full-Pitch Panoramic Video Dataset for Game State Reconstruction and Ball Action Spotting](https://arxiv.org/abs/2508.01802).

People are found with [RF-DETR](https://github.com/roboflow/rf-detr) (Apache 2.0).

Code in this repository is under the [Apache 2.0](LICENSE) licence. The recorded minute, the demo film and the trained networks are under [CC BY 4.0](LICENSE-DATA.md).
