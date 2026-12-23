# Pitchstate

Pitchstate watches a football match on video and writes down, ten times a second, what each player could see and do: where they are, which way their body faces, which side the pressure comes from, which passes are open. From that it predicts every player's next play, not only the one on the ball.

Public football datasets stop at positions and events. The fields that explain a decision are missing, so models keep being trained on the same thin data. Pitchstate makes those fields from ordinary video, and marks every value as **measured**, **estimated** or **unknown**, with a confidence that has been checked against labels.

<!-- picture -->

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

<!-- results -->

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

A match is a folder in `matches/` with a line-up, a calibration and the video's location; `training/make_match.py` writes one from the dataset. The footage is not included: accept its terms at [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) and download it with your own account.

```bash
python -m pytest                          # tests, no video or graphics card needed
python eval/live_run.py MATCH 2700        # a full half at true speed, every delay timed
python eval/live_run.py MATCH 240 --break # kill and restart every stage during a match
```

`infra/` holds Terraform modules for one private machine with a graphics card on Google Cloud. They pass validation and have not been applied.

## Limits

<!-- limits -->

## Credit

Footage and labels: [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The boxes, numbers and event labels are theirs; positions were corrected for a slowly varying offset before use. People are found with [RF-DETR](https://github.com/roboflow/rf-detr) (Apache 2.0). Code in this repository is under the [Apache 2.0](LICENSE) licence.
