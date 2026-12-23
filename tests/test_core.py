import json, pickle
import numpy as np, pytest
from conftest import observe
from pitchstate.bus import pack, unpack
from pitchstate.engine import Engine
from pitchstate.schema import State, to_state
from pitchstate.state import arrival, direction, lanes, pressure, side
from pitchstate.track import LAG

def play(cal, lineup, ticks, ball=None, skip=(), hide=lambda t: ()):
    E = Engine(cal, lineup); P0 = np.array([[p["x"], p["y"]] for p in lineup]); team = np.array([p["team"] for p in lineup]); V = np.where(team == 0, 1.0, -1.0)[:, None] * [[1.5, 0]]; rng = np.random.default_rng(1); S = []
    for t in range(ticks):
        if t in skip: continue
        S += E.step(t, observe(cal, P0 + V * t * .1, team, None if ball is None else ball(t), rng, hide(t)))
    return E, S, P0, V

def test_pixels_and_metres_agree(cal):
    p = np.array([[0, 0], [-30, 20], [40, -30.0]]); assert np.abs(cal.to_pitch(cal.to_pixel(p)) - p).max() < .15

def test_players_are_followed_with_speed(cal, lineup):
    E, S, P0, V = play(cal, lineup, 60); s = S[-1]; i = s["id"]; assert len(i) == 22
    assert np.median(np.linalg.norm(s["P"] - (P0 + V * s["tick"] * .1)[i], axis=1)) < .5 and np.abs(s["V"][:, 0] - V[i, 0]).max() < .8

def test_answers_come_a_fixed_delay_late(cal, lineup): assert [s["tick"] for s in play(cal, lineup, 20)[1]] == list(range(20 - LAG))

def test_missing_video_is_marked_and_survived(cal, lineup):
    E, S, P0, V = play(cal, lineup, 80, skip=range(30, 45)); assert E.gaps == [(30, 44)] and [s["tick"] for s in S] == list(range(80 - LAG)); mid = next(s for s in S if s["tick"] == 40); assert not mid["seen"].any()
    assert np.median(np.linalg.norm(S[-1]["P"] - (P0 + V * S[-1]["tick"] * .1)[S[-1]["id"]], axis=1)) < .5

def test_hidden_player_is_an_estimate_not_a_measurement(cal, lineup):
    _, S, _, _ = play(cal, lineup, 50, hide=lambda t: (3,) if 25 <= t < 40 else ()); s = next(s for s in S if s["tick"] == 32); p = next(p for p in to_state(s, lineup).players if p.id == "home-4"); assert p.position.status == "estimated" and p.box is None

def test_a_snapshot_continues_exactly(cal, lineup):
    P0 = np.array([[p["x"], p["y"]] for p in lineup]); team = np.array([p["team"] for p in lineup]); O = [observe(cal, P0, team, rng=np.random.default_rng(t)) for t in range(40)]; A = Engine(cal, lineup); [A.step(t, O[t]) for t in range(20)]; B = pickle.loads(pickle.dumps(A))
    for t in range(20, 40): a, b = A.step(t, O[t]), B.step(t, O[t])
    assert np.allclose(a[0]["P"], b[0]["P"])

def test_ball_measured_or_unknown_never_invented(cal, lineup):
    _, S, _, _ = play(cal, lineup, 40, ball=lambda t: (0.0, 5.0)); assert S[-1]["ball"]["status"] == "measured" and np.linalg.norm(S[-1]["ball"]["xy"] - [0, 5]) < .3
    assert play(cal, lineup, 40)[1][-1]["ball"]["status"] == "unknown"

def test_a_pass_is_found(cal, lineup):
    P0 = np.array([[p["x"], p["y"]] for p in lineup]); team = np.array([p["team"] for p in lineup]); a, b = P0[4] + [.4, 0], P0[6] + [.4, 0]; E = Engine(cal, lineup); ev = []; T = np.linalg.norm(b - a) / 12 * 10
    for t in range(90): f = np.clip((t - 30) / T, 0, 1); ev += [e for s in E.step(t, observe(cal, P0, team, a + (b - a) * f, np.random.default_rng(t))) for e in s["events"]]
    p = [e for e in ev if e["kind"] == "pass"]; assert len(p) == 1 and p[0]["id"] == 4 and p[0]["to"] == 6 and p[0]["complete"] and abs(p[0]["length"] - np.linalg.norm(b - a)) < 2.5

def test_pressure_side_follows_the_body():
    P = np.array([[0, 0], [0, 3.0]]); V = np.zeros((2, 2)); team = np.array([0, 1])           # opponent is towards the camera
    for ang, want in ((0, 2), (np.pi, 1), (np.pi / 2, 0), (-np.pi / 2, 3)): _, t, rel, _, _ = pressure(P, V, team, np.array([ang, 0])); assert side(rel)[0] == want
    assert 0 < t[0] < 1

def test_an_opponent_in_the_lane_closes_it():
    P = np.array([[0, 0], [20, 0], [0, 20], [10, .5]]); team = np.array([0, 0, 0, 1]); _, m, p, _ = lanes(P, np.zeros((4, 2)), team, 0); assert p[1] < p[2] - .1 and m[1] < 0 < m[2]

def test_direction_words(): assert list(direction(np.array([[5, 0], [0, 5], [-5, 0]]), 1)) == [0, 1, 2] and direction(np.array([5.0, 0]), -1) == 2
def test_running_towards_a_point_arrives_sooner(): t = arrival(np.zeros((2, 2)), np.array([[6.0, 0], [-6, 0]]), np.array([[12.0, 0]])); assert t[0, 0] < t[1, 0]
def test_messages_keep_arrays():
    d = unpack(pack(dict(a=np.arange(6, dtype=np.float16).reshape(2, 3), b=None, e=np.zeros((0, 4))))); assert d["a"].dtype == np.float16 and d["a"].shape == (2, 3) and d["e"].shape == (0, 4)
def test_public_record_is_valid_json(cal, lineup): s = to_state(play(cal, lineup, 30, ball=lambda t: (0.0, 5.0))[1][-1], lineup); assert State.model_validate_json(s.model_dump_json()) == s and "NaN" not in s.model_dump_json() and all(0 <= p.position.confidence <= 1 for p in s.players)
def test_nothing_live_uses_the_wall_clock():
    """The wall clock steps when time is synchronised; pacing and delays must not."""
    from pathlib import Path
    for f in [*Path("services").glob("*.py"), *Path("pitchstate").glob("*.py")]: assert "time.time(" not in f.read_text(), f
def test_ball_tracking_survives_nonsense(cal):
    """Jumps, false alarms and gaps must give 'not known', never a crash (a live run stopped on exactly this)."""
    from pitchstate.track import Ball
    r = np.random.default_rng(3); b = Ball(cal); n = 0
    for t in range(4000):
        k = r.integers(0, 4); p = np.c_[r.uniform(-50, 50, k), r.uniform(-33, 33, k)] * (.03 if t % 400 < 200 else 1) + ([np.sin(t / 9) * 20, 0] if t % 3 else 0); c = np.c_[cal.to_pixel(p), r.uniform(.2, 1, k), p] if k else np.zeros((0, 5)); o = b.step(c); n += o is not None and np.isnan(o["air"])
    assert n > 0
