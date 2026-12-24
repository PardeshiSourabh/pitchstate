"""Video in. A file can be played at true speed (to stand in for a camera) or as fast as possible (for evaluation).

Yields ticks at 10 per second. Each tick carries three neighbouring frames, because the ball finder uses motion.
In live mode a tick that is already too old is dropped and reported, never silently lost.
"""
from __future__ import annotations
import queue, threading, time
from dataclasses import dataclass
import av, numpy as np
from pitchstate.clock import now

@dataclass
class Tick:
    n: int              # tick number, 10 per second of match time
    frame: int          # middle video frame
    t: float            # match clock, seconds
    arrived: float      # wall clock when the newest of the three frames was available
    planes: list        # three (y, uv) crops, still in the camera's own colour format

def length(path):
    """Seconds of film in a file."""
    with av.open(path) as f: s = f.streams.video[0]; return float(s.duration * s.time_base if s.duration else f.duration / av.time_base)

class Source:
    def __init__(self, url, roi, start_s=0.0, end_s=None, live=False, fps=25.0, rate=10.0, max_wait=4, anchor=None):
        self.url, self.roi, self.live, self.fps, self.rate, self.start, self.end = url, roi, live, fps, rate, start_s, end_s
        self.q = queue.Queue(max_wait); self.dropped = 0; self.dropped_ticks = []; self.stop = threading.Event(); self.error = None; self.anchor = anchor
        self.thread = threading.Thread(target=self._read, daemon=True); self.thread.start()

    def _crop(self, f):
        x0, y0, x1, y1 = self.roi; W = f.planes[0].line_size; Y = np.frombuffer(f.planes[0], np.uint8).reshape(-1, W)[y0:y1, x0:x1]
        U, V = (np.frombuffer(f.planes[i], np.uint8).reshape(-1, f.planes[i].line_size)[y0 // 2:y1 // 2, x0 // 2:x1 // 2] for i in (1, 2))
        return Y.copy(), np.stack([U, V])

    def _read(self):
        try:
            c = av.open(self.url, options={"rtsp_transport": "tcp"} if self.url.startswith("rtsp") else {}); s = c.streams.video[0]; s.thread_type = "AUTO"
            k0 = int(round(self.start * self.fps)); n = int(np.ceil(self.start * self.rate)); keep = {}; wall0 = self.anchor; k = -1
            if k0 > 500:                                   # jump near the start, then count exactly
                s0 = s.start_time or 0; c.seek(int(s0 + (k0 - 60) / self.fps / s.time_base), stream=s)
            for f in c.decode(s):
                if f.format.name not in ("yuv420p", "yuvj420p"): f = f.reformat(format="yuv420p")
                k = int(round(float((f.pts - (s.start_time or 0)) * s.time_base) * self.fps)) if f.pts is not None else k + 1
                if k < k0 - 1: continue
                if self.stop.is_set() or (self.end is not None and k > self.end * self.fps + 1): break
                if self.live and "://" not in self.url:
                    wall0 = wall0 or now() - k / self.fps; d = wall0 + k / self.fps - now()
                    if d > 0: time.sleep(d)
                mid = int(round(n * self.fps / self.rate))
                if k < mid - 1: continue
                keep[k] = self._crop(f)
                if k >= mid + 1:
                    if all(j in keep for j in (mid - 1, mid, mid + 1)):
                        t = Tick(n, mid, mid / self.fps, now(), [keep[j] for j in (mid - 1, mid, mid + 1)])
                        if self.live:
                            try: self.q.put_nowait(t)
                            except queue.Full: self.dropped += 1; self.dropped_ticks.append(n)
                        else: self.q.put(t)
                    n += 1; nm = int(round(n * self.fps / self.rate)); keep = {a: b for a, b in keep.items() if a >= nm - 1}
        except Exception as e: self.error = e
        finally: self.q.put(None)

    def __iter__(self):
        while (t := self.q.get()) is not None: yield t
        if self.error: raise self.error
