"""Write states as Parquet: players, ball, options and events, one row per thing per tick. Column notes are stored in the files."""
from __future__ import annotations
import json
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from .predict import PLAYS
from .schema import State

WORDS = dict(simple="a pass sideways or back", forward="a pass forward", through="a through ball", long="a long ball", keep="keeping it or dribbling", finish="a shot or cross", lose="losing it")
S, F, I, B = pa.string(), pa.float32(), pa.int32(), pa.bool_()
COLS = {
 "players": [("tick", I, "Tenths of a second since the start of the video"), ("player", S, "Pseudonymous player id"), ("team", S, "home or away"), ("x", F, "Metres from the centre spot along the pitch"), ("y", F, "Metres from the centre spot, positive towards the camera"), ("position_status", S, "measured, estimated or unknown"), ("position_confidence", F, "Chance the position is within 1 m"), ("identity_confidence", F, "Chance the name is right"), ("speed", F, "Metres per second"), ("heading", F, "Direction of travel in degrees; empty below 0.7 m/s"), ("acceleration", F, "Metres per second squared along the direction of travel"), ("facing", F, "Body direction in degrees; empty if unknown"), ("facing_confidence", F, "Chance the direction is within 30 degrees"), ("pressure_by", S, "Opponent who would arrive first"), ("pressure_seconds", F, "Seconds until that opponent could arrive"), ("pressure_side", S, "front, left, right or behind; empty if body direction is unknown"), ("opponents_within_1_5s", I, "Opponents who could arrive within 1.5 seconds")] + [(f"next_{p}", F, f"Chance the next play would be: {WORDS[p]}") for p in PLAYS] + [("next_receiver", S, "Most likely receiver if the player passed"), ("next_receiver_chance", F, "Chance of that receiver")],
 "ball": [("tick", I, "Tenths of a second since the start of the video"), ("x", F, "Metres"), ("y", F, "Metres"), ("height", F, "Metres above the ground, estimated"), ("speed", F, "Metres per second"), ("in_air", F, "Chance it is off the ground"), ("status", S, "measured, estimated or unknown"), ("confidence", F, "Chance the position is right"), ("controlled_by", S, "Player in control, if any"), ("gap", B, "True if video was missing")],
 "options": [("tick", I, "Tenths of a second"), ("player", S, "Player on the ball"), ("to", S, "Teammate"), ("length", F, "Metres"), ("lane_open", F, "Chance a ground pass gets through"), ("space", F, "Metres from the teammate to the nearest opponent"), ("way", S, "forward, sideways or back"), ("in_view", B, "In front of the passer's body")],
 "events": [("tick", I, "Tenths of a second"), ("kind", S, "pass, dribble, shot, tackle, loss or ball out"), ("player", S, "Player"), ("team", S, "home or away"), ("x", F, "Metres"), ("y", F, "Metres"), ("confidence", F, "Chance the event is real"), ("to", S, "Receiver of a completed pass"), ("complete", B, "Reached a teammate"), ("long", B, "Over 30 m"), ("high", B, "Mostly off the ground"), ("header", B, "Played with the head"), ("one_touch", B, "Released within half a second"), ("way", S, "forward, sideways or back"), ("length", F, "Metres"), ("seconds", F, "Time in flight")]}
def schema(t, meta=None): return pa.schema([pa.field(n, k, metadata={"description": d}) for n, k, d in COLS[t]], metadata={k: str(v) for k, v in (meta or {}).items()})
class Writer:
    """Append states; files are complete Parquet after close()."""
    def __init__(self, folder, meta=None, chunk=600): self.d = Path(folder); self.d.mkdir(parents=True, exist_ok=True); self.w = {t: pq.ParquetWriter(self.d / f"{t}.parquet", schema(t, meta), compression="zstd") for t in COLS}; self.rows = {t: [] for t in COLS}; self.chunk, self.n = chunk, 0
    def add(self, s: State):
        t = s.tick
        for p in s.players: r = max(p.next_receiver.items(), key=lambda a: a[1]) if p.next_receiver else (None, None); q = p.pressure; self.rows["players"].append((t, p.id, p.team, p.x, p.y, p.position.status, p.position.confidence, p.identity.confidence, p.speed, p.heading, p.acceleration, p.facing, p.facing_known.confidence, q.by, q.seconds, q.side, q.opponents_within_1_5s, *((p.next_play or {}).get(k) for k in PLAYS), *r))
        b = s.ball; self.rows["ball"].append((t, b.x, b.y, b.height, b.speed, b.in_air, b.known.status, b.known.confidence, b.controlled_by, s.gap)); self.rows["options"] += [(t, b.controlled_by, o.to, o.length, o.lane_open, o.space, o.way, o.in_view) for o in s.options]; self.rows["events"] += [(e.tick, e.kind, e.player, e.team, e.x, e.y, e.confidence, e.to, e.complete, e.long, e.high, e.header, e.one_touch, e.way, e.length, e.seconds) for e in s.events]; self.n += 1
        if self.n % self.chunk == 0: self.flush()
    def flush(self):
        for t, r in self.rows.items():
            if r: c = list(zip(*r)); self.w[t].write_table(pa.table([pa.array(v, k) for v, (_, k, _) in zip(c, COLS[t])], schema=self.w[t].schema)); r.clear()
    def close(self): self.flush(); [w.close() for w in self.w.values()]
