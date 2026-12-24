import json, os, signal
from prometheus_client import Counter, Gauge, Histogram, start_http_server
BUCKETS = (.01, .02, .03, .05, .075, .1, .15, .2, .3, .5, .75, 1, 1.5, 2, 3, 5, 10)
MATCH = os.environ.get("MATCH", "sample")
def config(match=MATCH):
    """Match set-up: video, calibration, line-up. Written once before kick-off."""
    d = os.environ.get("MATCH_DIR", "matches"); c = json.load(open(f"{d}/{match}/match.json")); c["dir"] = f"{d}/{match}"; return c
class Stop:
    def __init__(self): self.now = False; [signal.signal(s, self._f) for s in (signal.SIGTERM, signal.SIGINT)]
    def _f(self, *_): self.now = True
def metrics(default): start_http_server(int(os.environ.get("METRICS_PORT", default)))
