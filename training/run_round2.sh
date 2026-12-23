set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=.; T=118575,118576,118577,118578,128058,117092
.venv/bin/python training/train_ball.py $(echo $T | sed 's/,/_r2,/g')_r2 24 data/ball_v3.pt 600
.venv/bin/python training/train_direction.py $T 117093,132877 data/dir_v2.pt 12
