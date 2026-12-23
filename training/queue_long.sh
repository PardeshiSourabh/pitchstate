#!/bin/bash
# The long jobs, strictly one at a time under the guard. Waits for whatever is running now.
# Usage: queue_long.sh BUILD_OUTPUT    (the live test waits for the image build, because it needs a quiet machine)
cd "$(dirname "$0")/.."; flock data/.heavy.lock true
until grep -qE "gpu image" "$1"; do sleep 5; done
python3 training/guard.py 7 live_trial .venv/bin/python eval/live_run.py 128057-half 60 > data/logs/queue_trial.log 2>&1
tail -25 data/logs/queue_trial.log
if ! grep -q "finished with code 0" data/logs/queue_trial.log || ! grep -q per_second data/logs/queue_trial.log; then echo "trial failed, live test not started"; exit 1; fi
python3 training/guard.py 7 live_half .venv/bin/python eval/live_run.py 128057-half 2720 --keep data/obs_128057_half.npz | tail -30
for m in 118577 118578 128058; do
  while [ ! -s data/st2/videos/$m/${m}_panorama_1st_half.mp4 ]; do sleep 10; done
  python3 training/guard.py 5 obs_${m}_half .venv/bin/python training/cache_obs.py $m half | grep -E "done|guard|Error|code"
done
