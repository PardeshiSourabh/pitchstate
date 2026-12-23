"""The public record: one state per tick, 10 per second. Every value says how it was obtained and how sure it is."""
from __future__ import annotations
from typing import Literal
import numpy as np
from pydantic import BaseModel, Field
from .predict import PLAYS
from .state import CAL, ESTIMATED, MEASURED, SIDES, UNKNOWN, side

Status = Literal["measured", "estimated", "unknown"]
class How(BaseModel):
    status: Status = Field(description="measured: read from the picture at this moment. estimated: inferred. unknown: not claimed")
    confidence: float = Field(ge=0, le=1, description="Chance that the value is right, checked against labelled matches")
class Pressure(BaseModel):
    by: str | None = Field(description="Opponent who would arrive first")
    seconds: float | None = Field(description="Seconds until that opponent could reach him")
    side: Literal["front", "left", "right", "behind"] | None = Field(description="Side of the body it comes from; null if his body direction is unknown")
    opponents_within_1_5s: int
    side_known: How
class Player(BaseModel):
    id: str; team: Literal["home", "away"]; shirt: int | None; goalkeeper: bool
    x: float = Field(description="Metres from the centre spot, along the pitch"); y: float = Field(description="Metres from the centre spot, positive towards the camera")
    speed: float = Field(description="Metres per second"); heading: float | None = Field(description="Direction of travel in degrees, null below 0.7 m/s"); acceleration: float = Field(description="Metres per second squared, along the direction of travel")
    position: How; identity: How
    facing: float | None = Field(description="Body direction in degrees: 0 along +x, 90 towards the camera"); facing_known: How
    pressure: Pressure
    next_play: dict[str, float] | None = Field(None, description="If the player had the ball now: chance of each play"); next_receiver: dict[str, float] | None = Field(None, description="If the player passed now: chance of each teammate receiving"); quick: float | None = Field(None, description="Chance the player would release it within 0.8 s")
    box: list[float] | None = Field(None, description="Where the player is in the video, pixels: left, top, right, bottom")
class Ball(BaseModel):
    x: float | None; y: float | None; height: float | None = Field(description="Metres above the ground, estimated from the shape of its flight"); speed: float | None; in_air: float | None = Field(description="Chance that it is off the ground"); known: How; controlled_by: str | None; pixel: list[float] | None = None
class Option(BaseModel):
    to: str; length: float; lane_open: float = Field(description="Chance that a pass along the ground gets through"); space: float = Field(description="Metres from the receiver to the nearest opponent"); way: Literal["forward", "sideways", "back"]; in_view: bool = Field(description="In front of the passer's body")
class Event(BaseModel):
    kind: Literal["pass", "dribble", "shot", "tackle", "loss", "ball out"]; tick: int; player: str | None; team: Literal["home", "away"] | None; x: float; y: float; confidence: float
    to: str | None = None; complete: bool | None = None; long: bool | None = None; high: bool | None = None; header: bool | None = None; one_touch: bool | None = None; way: str | None = None; length: float | None = None; seconds: float | None = None
class State(BaseModel):
    tick: int = Field(description="Tenths of a second since the start of the video"); gap: bool = Field(description="True if video was missing here and everything is estimated"); ball: Ball; players: list[Player]; options: list[Option] = []; events: list[Event] = []; delay: float | None = Field(None, description="Seconds between the frame arriving and this record")

_r = lambda v, k=2: None if v is None or not np.isfinite(v) else round(float(v), k)
def table(name, v): t = np.array(CAL.get(name, [[0, 0], [1, 1]])); return float(np.interp(v, t[:, 0], t[:, 1]))
TEAM = ("home", "away")
def to_state(s, lineup, play=None) -> State:
    nm = lambda i: None if i is None or i < 0 else lineup[int(i)]["name"]; pl = {int(i): j for j, i in enumerate(play["ids"])} if play and "play" in play else {}; out = []; sd = side(np.asarray(s["press_rel"]))
    for j, i in enumerate(s["id"]):
        p = lineup[int(i)]; v = s["V"][j]; sp = float(np.hypot(*v)); miss = int(s["miss"][j]); st = MEASURED if s["seen"][j] else ESTIMATED if miss <= 30 else UNKNOWN; pc = table("position", float(s["std"][j])) if st == MEASURED else table("position_unseen", miss) if st == ESTIMATED else .1; fc = float(s["face_conf"][j]); fk = fc >= .5; k = pl.get(int(i)); by = int(s["press_id"][j])
        nxt = dict(next_play={n: _r(q, 3) for n, q in zip(PLAYS, play["play"][k])}, next_receiver={nm(play["ids"][a]): _r(play["to"][k][a], 3) for a in np.argsort(-play["to"][k])[:5] if play["to"][k][a] > .005}, quick=_r(play["quick"][k], 3)) if k is not None else {}
        out.append(Player(id=p["name"], team=TEAM[p["team"]], shirt=p.get("shirt"), goalkeeper=bool(p["gk"]), x=_r(s["P"][j][0]), y=_r(s["P"][j][1]), speed=_r(sp), heading=_r(np.degrees(np.arctan2(v[1], v[0])), 0) if sp > .7 else None, acceleration=_r(float(np.dot(s["A"][j], v) / sp) if sp > .3 else float(np.hypot(*s["A"][j]))), position=How(status=st, confidence=_r(pc)), identity=How(status=ESTIMATED, confidence=_r(table("identity", float(s["name_sure"][j])))),
            facing=_r(np.degrees(s["ang"][j]), 0) if fk else None, facing_known=How(status=MEASURED if fk else UNKNOWN, confidence=_r(fc)), pressure=Pressure(by=nm(by), seconds=_r(s["press_t"][j]) if by >= 0 else None, side=SIDES[int(sd[j])] if fk and by >= 0 else None, opponents_within_1_5s=int(s["press_n"][j]), side_known=How(status=ESTIMATED if fk else UNKNOWN, confidence=_r(fc * pc))), box=[_r(q, 0) for q in s["box"][j]] if s["seen"][j] else None, **nxt))
    b = s["ball"]; ok = b["status"] != UNKNOWN; bs = float(np.hypot(*b["v"])) if np.isfinite(np.asarray(b["v"])).all() else None
    ball = Ball(x=_r(b["xy"][0]) if ok else None, y=_r(b["xy"][1]) if ok else None, height=_r(b["z"]) if ok and b["z"] is not None else None, speed=_r(bs) if ok and bs is not None else None, in_air=_r(b["air"]) if ok and b["air"] is not None else None, known=How(status=b["status"], confidence=_r(table("ball_" + b["status"], b["conf"]) if ok else 0)), controlled_by=nm(s["has"]), pixel=[_r(q, 0) for q in b["uv"]] if b["status"] == MEASURED else None)
    ev = [Event(kind=e["kind"], tick=int(e["tick"]), player=nm(e.get("id")), team=TEAM[e["team"]] if e.get("team") is not None else None, x=_r(e["x"]), y=_r(e["y"]), confidence=_r(e["conf"]), to=nm(e.get("to")), length=_r(e.get("length", np.nan)), seconds=_r(e.get("seconds", np.nan)), **{q: e.get(q) for q in ("complete", "long", "high", "header", "one_touch", "way")}) for e in s["events"]]
    opt = [Option(to=nm(o["id"]), length=_r(o["length"], 1), lane_open=_r(o["open"]), space=_r(o["space"], 1), way=o["way"], in_view=o["in_view"]) for o in s.get("options", [])]
    return State(tick=int(s["tick"]), gap=bool(s.get("gap", False)), ball=ball, players=out, options=opt, events=ev, delay=_r(s["sent"] - s["arrived"]) if "sent" in s else None)
