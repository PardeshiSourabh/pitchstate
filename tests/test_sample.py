"""The recorded minute, and the services when a match is played again from its start."""
import json, re
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, pytest, torch
from conftest import observe
import services.predict, services.record, services.replay, services.state
from pitchstate.bus import pack, unpack
from pitchstate.calib import Calibration
from pitchstate.engine import Engine
from pitchstate.features import NAMES
from pitchstate.predict import PlayNet, load as networks, play_inputs, save as keep
from pitchstate.recorded import KEYS, load, save
SAMPLE = Path(__file__).parents[1] / "matches/sample"

class Crash(Exception): pass
class Memory:
    """Redis Streams in a dictionary, with as much of them as the services use. breaks: (stream, message number) at which sending fails once."""
    def __init__(s, breaks=None): s.streams, s.keys, s.r, s.idle, s.breaks = {}, {}, s, False, breaks
    def send(s, stream, msg, keep=0):
        q = s.streams.setdefault(stream, [])
        if s.breaks == (stream, len(q)): s.breaks = None; raise Crash
        q.append((b"%d-0" % (len(q) + 1), pack(msg)))
    def after(s, stream, i): return s.streams.get(stream, [])[int(i.split(b"-")[0]):]
    def read(s, stream, last, block=0, count=64): r = [(i, unpack(b)) for i, b in s.after(stream, last)[:count]]; s.idle = not r; return r
    def latest(s, stream): q = s.streams.get(stream); return (q[-1][0], unpack(q[-1][1])) if q else (b"0", None)
    def xrange(s, stream, min, count): return [(i, {b"d": b}) for i, b in s.streams[stream][int(min.split("-")[0]) - 1:][:count]]
    def get(s, k): return s.keys.get(k)
    def set(s, k, v): s.keys[k] = v
    def all(s, stream): return [unpack(b) for _, b in s.streams.get(stream, [])]
class Quiet:
    def __init__(s, *a, **k): pass
    def __getattr__(s, n): return lambda *a, **k: s
@pytest.fixture
def run(monkeypatch, tmp_path, cal, lineup):
    """Run one service until it has nothing left to read."""
    monkeypatch.setenv("OUT", str(tmp_path / "out")); monkeypatch.setenv("WEIGHTS", str(tmp_path)); torch.manual_seed(0); keep([PlayNet(range(len(NAMES)))], tmp_path / "play.pt")
    def go(service, bus):
        for n in ("Counter", "Gauge", "Histogram"): monkeypatch.setattr(service, n, Quiet, raising=False)
        monkeypatch.setattr(service, "metrics", lambda *_: None); monkeypatch.setattr(service, "Bus", lambda: bus); monkeypatch.setattr(service, "Stop", lambda: type("S", (), dict(now=property(lambda s: bus.idle)))()); bus.idle = False
        monkeypatch.setattr(service, "config", lambda: dict(dir=str(tmp_path), lineup=lineup, title="A match")); monkeypatch.setattr(service, "Calibration", type("C", (), dict(load=staticmethod(lambda p: cal))), raising=False); service.main()
    return go
def rounds(cal, lineup, n=40, times=2):
    P = np.array([[p["x"], p["y"]] for p in lineup]); team = np.array([p["team"] for p in lineup]); out = []
    for _ in range(times): r = np.random.default_rng(0); out += [dict(start=True)] + [dict(tick=t, arrived=.1 * t, seen=.1 * t, **observe(cal, P + .05 * t, team, ball=(.3 * t, 5.0), rng=r)) for t in range(n)] + [dict(end=True)]
    return out
OBS, STATE, PLAY = (f"{k}:{services.state.MATCH}" for k in ("obs", "state", "play"))
word = lambda m: "start" if m.get("start") else "end" if m.get("end") else m["tick"]

@pytest.mark.parametrize("breaks", [None, 20, 34, 36, 37, 38, 55])
def test_a_match_can_begin_anew(run, cal, lineup, tmp_path, breaks):
    """Every round says the same, every moment comes once, and it stays so when the state stage dies on the way. It saves itself every ten ticks and at each start."""
    bus = Memory(breaks and (STATE, breaks)); [bus.send(OBS, m) for m in rounds(cal, lineup)]
    try: run(services.state, bus)
    except Crash: run(services.state, bus)
    S = bus.all(STATE); once = ["start", *range(34), "end"]; assert [word(m) for m in S] == once * 2
    a, b = S[1:35], S[37:71]; assert all(np.array_equal(x["P"], y["P"]) and x["ball"]["conf"] == y["ball"]["conf"] for x, y in zip(a, b))
    run(services.predict, bus); assert [word(m) for m in bus.all(PLAY)] == [*range(34), "end"] * 2
    run(services.record, bus); run(services.record, bus); parts = list((tmp_path / "out").rglob("ball.parquet")); T = np.sort(np.concatenate([pq.read_table(p)["tick"].to_numpy() for p in parts])); assert np.array_equal(T, np.arange(34)); assert pq.read_schema(parts[0]).metadata[b"source"] == b"A match"
def test_replay_keeps_time(monkeypatch, tmp_path, cal, lineup):
    """The stand-in for the video stage sends ten moments a second, says when a round begins and ends, and then plays it again."""
    M = [m for m in rounds(cal, lineup, 20, 1) if "tick" in m]; save(tmp_path / "observations.npz", [m["tick"] + 5 for m in M], M, small=True); clock = [100.0]; bus = Memory(); sent = bus.send; at = []; R = services.replay
    monkeypatch.setattr(bus, "send", lambda s, m: (sent(s, m), at.append(clock[0]))); monkeypatch.setattr(R, "now", lambda: clock[0]); monkeypatch.setattr(R.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)); monkeypatch.setattr(R, "Counter", Quiet); monkeypatch.setattr(R, "metrics", lambda *_: None)
    monkeypatch.setattr(R, "Bus", lambda: bus); monkeypatch.setattr(R, "config", lambda: dict(dir=str(tmp_path))); monkeypatch.setattr(R, "Stop", lambda: type("S", (), dict(now=property(lambda s: len(at) >= 30)))()); R.main()
    assert [word(m) for m in bus.all(OBS)] == ["start", *range(5, 25), "end", "start", *range(5, 12)]; assert np.allclose(np.diff(at[1:21]), .1) and at[22] - at[21] == pytest.approx(R.PAUSE); assert all(np.allclose(M[3][k], bus.all(OBS)[4][k]) for k in KEYS)
def test_replay_says_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(services.replay, "Bus", Memory); monkeypatch.setattr(services.replay, "config", lambda: dict(dir=str(tmp_path)))
    with pytest.raises(SystemExit, match="observations.npz is missing"): services.replay.main()
def test_the_sample_runs_without_a_graphics_card():
    """The first ten seconds of the minute in the repository, through following and prediction, with the network that ships."""
    c = json.loads((SAMPLE / "match.json").read_text()); T, O = load(SAMPLE / "observations.npz"); nets = networks(SAMPLE.parents[1] / "weights/play.pt"); gk = np.array([p["gk"] for p in c["lineup"]]); E = Engine(Calibration.load(SAMPLE / "calibration.npz"), c["lineup"]); assert len(T) == 600 and np.all(np.diff(T) == 1)
    S = [s for t, o in zip(T[:100], O) for s in E.step(int(t), o)]; assert len(S) == 94 and all(len(s["id"]) == 22 for s in S); assert np.mean([s["seen"].mean() for s in S]) > .8 and np.mean([s["ball"]["status"] != "unknown" for s in S]) > .8
    s = S[60] | dict(attack=list(E.attack))
    with torch.inference_mode(): play, to = (torch.stack([n(*play_inputs(s, gk))[i].softmax(1) for n in nets]).mean(0) for i in (0, 1))
    assert torch.allclose(play.sum(1), torch.ones(22)) and to[:, :22][torch.tensor(s["team"][:, None] != s["team"][None])].max() < 1e-6
def test_the_sample_names_nobody():
    c = json.loads((SAMPLE / "match.json").read_text()); assert len(c["lineup"]) == 22 and all(re.fullmatch(r"(home|away)-\d+b?", p["name"]) and set(p) == {"name", "team", "gk", "shirt", "x", "y"} for p in c["lineup"]); assert "CC BY 4.0" in c["source"]
