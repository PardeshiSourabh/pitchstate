# Data Format

Every match is saved as folders named `part-<first tick>`, one for each minute or so of play. Each part holds the Parquet files below. The descriptions are also stored inside the files, on every column.

Distances are metres from the centre of the pitch: `x` runs along the pitch to the right, `y` runs across it towards the camera. Time is counted in ticks, ten per second of video. A status is always one of three words: **measured** (seen in the picture at that moment), **estimated** (worked out from what was seen before and after) or **unknown**. A confidence is a chance between 0 and 1.

## players.parquet

One row per player per tenth of a second.

| Column | Type | Meaning |
|---|---|---|
| `tick` | int32 | Tenths of a second since the start of the video |
| `player` | string | Pseudonymous player id |
| `team` | string | home or away |
| `x` | float | Metres from the centre spot along the pitch |
| `y` | float | Metres from the centre spot, positive towards the camera |
| `position_status` | string | measured, estimated or unknown |
| `position_confidence` | float | Chance the position is within 1 m |
| `identity_confidence` | float | Chance the name is right |
| `speed` | float | Metres per second |
| `heading` | float | Direction of travel in degrees; empty below 0.7 m/s |
| `acceleration` | float | Metres per second squared along the direction of travel |
| `facing` | float | Body direction in degrees; empty if unknown |
| `facing_confidence` | float | Chance the direction is within 30 degrees |
| `pressure_by` | string | Opponent who would arrive first |
| `pressure_seconds` | float | Seconds until that opponent could arrive |
| `pressure_side` | string | front, left, right or behind; empty if body direction is unknown |
| `opponents_within_1_5s` | int32 | Opponents who could arrive within 1.5 seconds |
| `next_simple` | float | Chance the next play would be: a pass sideways or back |
| `next_forward` | float | Chance the next play would be: a pass forward |
| `next_through` | float | Chance the next play would be: a through ball |
| `next_long` | float | Chance the next play would be: a long ball |
| `next_keep` | float | Chance the next play would be: keeping it or dribbling |
| `next_finish` | float | Chance the next play would be: a shot or cross |
| `next_lose` | float | Chance the next play would be: losing it |
| `next_receiver` | string | Most likely receiver if the player passed |
| `next_receiver_chance` | float | Chance of that receiver |

## ball.parquet

One row per tenth of a second: the ball and who has it.

| Column | Type | Meaning |
|---|---|---|
| `tick` | int32 | Tenths of a second since the start of the video |
| `x` | float | Metres |
| `y` | float | Metres |
| `height` | float | Metres above the ground, estimated |
| `speed` | float | Metres per second |
| `in_air` | float | Chance it is off the ground |
| `status` | string | measured, estimated or unknown |
| `confidence` | float | Chance the position is right |
| `controlled_by` | string | Player in control, if any |
| `gap` | bool | True if video was missing |

## options.parquet

For the player on the ball, one row per teammate per tenth of a second.

| Column | Type | Meaning |
|---|---|---|
| `tick` | int32 | Tenths of a second |
| `player` | string | Player on the ball |
| `to` | string | Teammate |
| `length` | float | Metres |
| `lane_open` | float | Chance a ground pass gets through |
| `space` | float | Metres from the teammate to the nearest opponent |
| `way` | string | forward, sideways or back |
| `in_view` | bool | In front of the passer's body |

## events.parquet

One row per event.

| Column | Type | Meaning |
|---|---|---|
| `tick` | int32 | Tenths of a second |
| `kind` | string | pass, dribble, shot, tackle, loss or ball out |
| `player` | string | Player |
| `team` | string | home or away |
| `x` | float | Metres |
| `y` | float | Metres |
| `confidence` | float | Chance the event is real |
| `to` | string | Receiver of a completed pass |
| `complete` | bool | Reached a teammate |
| `long` | bool | Over 30 m |
| `high` | bool | Mostly off the ground |
| `header` | bool | Played with the head |
| `one_touch` | bool | Released within half a second |
| `way` | string | forward, sideways or back |
| `length` | float | Metres |
| `seconds` | float | Time in flight |

## Source and Credit

Data made from SoccerTrack v2 stays under its licence, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and must credit [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii ([paper](https://arxiv.org/abs/2508.01802)). [LICENSE-DATA.md](../LICENSE-DATA.md) has the wording. Players appear only as a side and a shirt number.
