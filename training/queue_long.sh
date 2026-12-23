#!/bin/bash
# The long jobs, strictly one at a time under the guard. Waits for whatever is running now.
cd "$(dirname "$0")/.."; flock data/.heavy.lock true
until grep -q "gpu exit" "$1"; do sleep 5; done       # let the image build finish: the live test needs a quiet machine
python3 training/guard.py 9 live_half .venv/bin/python eval/live_run.py 128057-half 2720 --keep data/obs_128057_half.npz | tail -30
for m in 118575 118577 118578 128058; do
  while [ ! -s data/st2/videos/$m/${m}_panorama_1st_half.mp4 ]; do sleep 10; done
  python3 training/guard.py 5 obs_${m}_half .venv/bin/python training/cache_obs.py $m half | grep -E "done|guard|Error|code"
done
