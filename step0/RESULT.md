# Step 0 results, 2026-12-23

## Speed (RTX 4070 Ti SUPER, synthetic input, plain PyTorch fp16, batches of 16)
Sustained tiles per second = runs x 16 / 2 s window, from bench_detect.json.

| RF-DETR size | Tile | Sustained tiles/s | Tiles per update at 10 updates/s |
|---|---|---|---|
| Nano | 384 px | 456 | 45 |
| Small | 512 px | 432 | 43 |
| Medium | 576 px | 352 | 35 |

About 1 run in 20 or more stalled to 53-75 ms in most settings; cause not investigated.
4K H.264 decoding on the card: 240 frames/s, against 25 needed.

## Real footage (SoccerTrack v2 matches 117093 and 132877, 4-minute clips, 4096 px wide, 25 fps)
Labels line up with decoded frame numbers at offset 0. Do not seek by time: the clips start at 1.000 s.

| | 117093 | 132877 |
|---|---|---|
| Labelled player height, median (5th to 95th percentile) | 46 px (32-86) | 50 px (34-90) |
| Ball diameter, far / middle / near (computed from calibration) | 3 / 5 / 11 px | 3 / 5 / 11 px |
| Players found, RF-DETR Medium untrained, 7 tiles, one box each, 29 frames | 96.1% | 100.0% |
| Real ball found, judged by eye, same 29 frames | about 11 | about 21 |
| Pitch position error on left-out marked points, median / 95th percentile | 0.23 / 1.16 m | 0.54 / 1.63 m |

Detector time with 7 tiles through predict(): 78 and 46 ms per frame, budget 100 ms at 10 updates/s.
The released camera_intrinsics.npz needs pickle, so it was not opened; calibration is our own fit
(fisheye plus thin-plate correction, calib2.py) from the 65 marked points.

## Body direction (direction.py)
Label is movement direction of players above 3.5 m/s. Train on one match, test on the other.
These runs used the uncorrected calibration.

| Test match | Crops | Median error | Within 30 deg | Within 30 deg, most confident 70% | Under 40 px, within 30 deg |
|---|---|---|---|---|---|
| 132877 | 3440 | 13 deg | 80% | 88% | 68% |
| 117093 | 5789 | 18 deg | 69% | 78% | 61% |

Constant guess: about 90 deg, 15% within 30 deg.
Limits: only fast runners are scored. Standing players were looked at by eye (48 crops) and not scored.
Goalkeepers look weakest, with low confidence. Both matches have one blue and one white team.
