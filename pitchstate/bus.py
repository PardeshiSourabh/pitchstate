"""Messages between services, over Redis Streams. Arrays travel as raw bytes, so nothing is ever unpickled from the wire."""
from __future__ import annotations
import os
import msgpack, numpy as np, redis

URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6390/0")
def _enc(o):
    if isinstance(o, np.ndarray): return msgpack.ExtType(1, msgpack.packb((o.dtype.str, o.shape, np.ascontiguousarray(o).tobytes())))
    if isinstance(o, np.generic): return o.item()
    raise TypeError(type(o))
def _dec(code, data):
    if code != 1: return msgpack.ExtType(code, data)
    t, s, b = msgpack.unpackb(data); return np.frombuffer(b, np.dtype(t)).reshape(s).copy()
def pack(d): return msgpack.packb(d, default=_enc)
def unpack(b): return msgpack.unpackb(b, ext_hook=_dec, strict_map_key=False)

class Bus:
    def __init__(self, url=URL): self.r = redis.Redis.from_url(url, socket_keepalive=True, health_check_interval=10, retry_on_timeout=True)
    def send(self, stream, msg, keep=6000): return self.r.xadd(stream, {b"d": pack(msg)}, maxlen=keep, approximate=True)
    def read(self, stream, last, block=1000, count=64):
        """New messages after id `last`, as (id, message)."""
        r = self.r.xread({stream: last}, count=count, block=block); return [(i, unpack(f[b"d"])) for _, ms in r for i, f in ms]
    def latest(self, stream):
        r = self.r.xrevrange(stream, count=1); return (r[0][0], unpack(r[0][1][b"d"])) if r else (b"0", None)
    def put(self, key, msg, ttl=None): self.r.set(key, pack(msg), ex=ttl)
    def get(self, key): b = self.r.get(key); return unpack(b) if b else None
