"""Live feed over WebSocket, latest state over HTTP, preview pictures, health and metrics."""
import asyncio, json, os, time
from contextlib import asynccontextmanager
import redis.asyncio as aredis
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pitchstate.clock import now
from pitchstate.bus import URL, unpack
from pitchstate.schema import State, to_state
from services.common import BUCKETS, config

DIR = os.environ.get("MATCH_DIR", "matches"); watching = Gauge("pitchstate_viewers", "Open live connections"); delay = Histogram("pitchstate_feed_delay_seconds", "From the frame arriving to the feed sending it", buckets=BUCKETS); sent = Counter("pitchstate_ticks_total", "Ticks processed", ["stage"]).labels("api")
@asynccontextmanager
async def life(app): app.state.r = aredis.Redis.from_url(URL); yield; await app.state.r.aclose()
app = FastAPI(title="Pitchstate", version="0.1.0", description="Football video turned into match state, live.", lifespan=life)
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ORIGINS", "http://127.0.0.1:3100,http://localhost:3100").split(","), allow_methods=["GET"])
def lineup(m):
    if not m.replace("-", "").replace("_", "").isalnum(): raise HTTPException(404)
    try: return config(m)
    except FileNotFoundError: raise HTTPException(404, "No such match")
async def last(stream, n=1): return [(i, unpack(f[b"d"])) for i, f in await app.state.r.xrevrange(stream, count=n)]
@app.get("/api/matches")
async def matches():
    """All matches, the one with the most recent live state first."""
    out = [dict(id=d, title=config(d).get("title", d)) for d in sorted(os.listdir(DIR)) if os.path.exists(f"{DIR}/{d}/match.json")]
    try: at = {o["id"]: int((await app.state.r.xrevrange(f"play:{o['id']}", count=1) or [(b"0-0",)])[0][0].split(b"-")[0]) for o in out}
    except Exception: at = {}
    return sorted((o | dict(live=at.get(o["id"], 0) > 0) for o in out), key=lambda o: -at.get(o["id"], 0))
@app.get("/api/matches/{m}")
def match(m: str): c = lineup(m); return dict(id=m, title=c.get("title", m), lineup=[{k: p.get(k) for k in ("name", "team", "gk", "shirt")} for p in c["lineup"]], strip=c.get("strip"))
@app.get("/api/matches/{m}/state", response_model=State)
async def state(m: str):
    """The latest state, with each player's predicted next play."""
    c = lineup(m); s = [x for _, x in await last(f"state:{m}", 3) if "tick" in x]
    if not s: raise HTTPException(503, "No live state yet")
    p = {x["tick"]: x for _, x in await last(f"play:{m}", 10) if "tick" in x}; s = next((x for x in s if x["tick"] in p), s[0]); return to_state(s, c["lineup"], p.get(s["tick"]))        # a prediction comes a moment after its state
@app.websocket("/api/matches/{m}/live")
async def live(ws: WebSocket, m: str):
    """One JSON message per tick. A slow client is skipped forward rather than allowed to fall behind."""
    try: c = lineup(m)
    except HTTPException: await ws.close(4404); return
    await ws.accept(); watching.inc(); r = app.state.r; at = (await last(f"play:{m}")) ; at = at[0][0] if at else b"0"
    try:
        while True:
            got = await r.xread({f"play:{m}": at}, count=50, block=1000)
            if not got: await ws.send_text('{"waiting":true}'); continue
            ms = got[0][1]; at = ms[-1][0]
            for i, f in ms[-5:]:
                p = unpack(f[b"d"])
                if p.get("end"): await ws.send_text('{"end":true}'); continue
                x = await r.xrange(f"state:{m}", min=p["src"], count=1)
                if not x: continue
                s = unpack(x[0][1][b"d"]); d = now() - s["arrived"]; o = to_state(s, c["lineup"], p); o.delay = round(d, 2); await ws.send_text(o.model_dump_json(exclude_none=False)); delay.observe(d); sent.inc()
    except (WebSocketDisconnect, RuntimeError): pass
    finally: watching.dec()
@app.websocket("/api/matches/{m}/picture")
async def picture(ws: WebSocket, m: str):
    """Preview pictures: 4 bytes of tick number, then a JPEG."""
    await ws.accept(); at = b"$"
    try:
        while True:
            got = await app.state.r.xread({f"preview:{m}": at}, count=20, block=1000)
            if not got: await ws.send_bytes(b""); continue
            at, f = got[0][1][-1]; p = unpack(f[b"d"]); await ws.send_bytes(int(p["tick"]).to_bytes(4, "big") + p["jpg"])
    except (WebSocketDisconnect, RuntimeError): pass
@app.get("/healthz")
async def health():
    try: await app.state.r.ping()
    except Exception: raise HTTPException(503, "Redis is not answering")
    return {"ok": True}
@app.get("/metrics")
def metrics(): return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
