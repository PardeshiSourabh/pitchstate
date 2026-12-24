# Licence of the Recorded Minute, the Demo Film and the Trained Networks

The recorded minute in `matches/sample/`, the demo film in `docs/media/` and the trained networks are licensed under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/legalcode) (CC BY 4.0). The networks are `weights/play.pt` in this repository, and `ball.pt`, `direction.pt` and `identity.pt` in its releases.

Copyright (c) 2026 Sourabh Pardeshi

You may use, change and share them, also commercially. When you share them or something made from them, link to the licence, say what you changed, and give this credit:

> Pitchstate by Sourabh Pardeshi, https://github.com/PardeshiSourabh/pitchstate, made from SoccerTrack v2 by Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii, https://huggingface.co/datasets/atomscott/soccertrack-v2, CC BY 4.0

## What Was Made From SoccerTrack v2

- **The recorded minute** is what the networks read from the first 60 seconds of the clip of match 128057: boxes around people, their positions on the pitch, body directions, shirt colours, who each person may be, and ball sightings. It holds no picture. The line-up and the camera calibration are worked out from the dataset's labels.
- **The demo film** is twelve seconds of the same clip, cut out along the pitch lines, with rings, shirt numbers, a map and forecasts drawn on it.
- **The networks** learned from its footage and labels. Matches 128057 and 132831 were kept out, for testing.

The networks for body direction and identity started from torchvision's ResNet-18 weights, trained on ImageNet-1k.

All of it comes without any warranty. The code has its own licence, [Apache 2.0](LICENSE). [RF-DETR](https://github.com/roboflow/rf-detr) is not included here: it is downloaded from its makers, under Apache 2.0.
