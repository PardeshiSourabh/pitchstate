"""How the ball reached a player and what the first touch did, on invented play where the answers are known."""
import numpy as np, pytest
from pitchstate.bodies import FPS
from pitchstate.spells import ends, pressure, spells, teams
BLUE, WHITE, RED = (.1, .2, .7), (.9, .9, .9), (.8, .1, .1)
def man(at, face=0.0, v=(0, 0), colour=BLUE, first=0, last=250, side=0):
    """A track: where he is at frame 0, which way he faces, how fast he moves."""
    F = np.arange(first, last); n = len(F); return dict(frame=F, xy=np.array(at, float) + np.outer(F / FPS, v), v=np.tile(np.array(v, float), (n, 1)), ray=np.zeros(n), turn=np.full(n, float(face)), turn_sure=np.ones(n), colour=np.tile(np.tile(colour, 2), (n, 1)), side=side, side_known=1.0, keeper=False)
def touch(k, t, ball, before, after, T, chance=.95, part="foot", run=0): return dict(track=k, t=t, ball=np.r_[ball, .11] if len(ball) == 2 else np.array(ball, float), before=np.r_[before, 0.0], after=np.r_[after, 0.0], before_off=np.zeros(3), after_off=np.zeros(3), air=(False, False), chance=chance, part=part, side="right" if k is not None else "", side_sure=.9, row=int(np.abs(T[k]["frame"] - t * FPS).argmin()) if k is not None else 0, run=run)
def scene(**to):
    """a at the centre passes 12 m to b, who faces a, takes the ball to his right and passes on to c. An opponent closes in from behind b."""
    T = [man((0, 0)), man(**dict(dict(at=(12, 0), face=np.pi), **to)), man((12, -15)), man((18, 0), np.pi, (-1.5, 0), WHITE, side=1)]; b = lambda t: T[1]["xy"][int(round(t * FPS))]; p, q = b(2.2), b(3.0); u = p / np.linalg.norm(p); v = np.linalg.norm(p) / 1.2; return T, [touch(0, 1.0, (.3, 0), (0, 0), v * u, T), touch(1, 2.2, p, v * u, (0, -2), T), touch(1, 3.0, p + [0, -1.6], (0, -2), (0, -12), T), touch(2, 4.1, (12, -14.8), (0, -12), (0, 0), T)]
def test_what_a_reception_says():
    T, C = scene(); S = spells(C, T); assert [s["track"] for s in S] == [0, 1, 2]; s = S[1]; assert s["reception"] and s["came_from"] == 0 and s["followed"] and s["arrives"] and s["touches"] == 2 and s["next_by"] == "same player" and s["left_to"] == 2
    assert abs(s["in_side"]) < 5 and abs(s["out_side"] - 90) < 15          # it came from straight ahead, and he took it to his right-hand side
    assert abs(s["on_its_way"] - 1.2) < .01 and 11 < s["travelled"] < 12.5 and abs(s["held"] - .8) < .01 and s["received"] > .8
    assert s["rival"] == 3 and abs(abs(s["rival_side"]) - 180) < 5 and s["rival_closing"] > 1 and s["kept_0.5"] < 1.5
@pytest.mark.parametrize("run, hurry", [((0, 0), 0), ((3, 0), 0), ((-2, 0), 0)])
def test_a_pass_that_suits_the_run(run, hurry): T, C = scene(v=run); s = spells(C, T)[1]; assert abs(s["run_on"] - run[0]) < .01 and abs(s["hurry"] - hurry) < .05
def test_a_pass_that_makes_the_player_hurry():
    T, C = scene(); F = T[1]["frame"]; go = np.clip(F / FPS - 1, 0, 1.2); T[1]["xy"] = np.c_[8.4 + 3 * go, 0 * go]; T[1]["v"] = np.c_[np.where((F > 25) & (F < 55), 3.0, 0), 0 * go]; s = spells(C, T)[1]; assert abs(s["run_on"]) < .01 and abs(s["hurry"] - 3) < .1 and abs(s["aside"]) < .1
def test_a_ball_lost_on_its_way_was_not_followed():
    T, C = scene(); sure = spells(C, T)[1]["from_sure"]; odd = dict(touch(None, 1.6, (6, 0), (10, 0), (10, 0), T, part="nobody")); s = spells([C[0], odd] + C[1:], T)[1]; assert not s["followed"] and s["came_from"] == 0 and s["from_sure"] < sure; T, C = scene(); [c.update(run=1) for c in C[1:]]; assert not spells(C, T)[1]["followed"]
def test_a_ball_that_passes_somebody_closely_was_not_sent_by_them():
    """The opponent stands next to the ball's path. A doubtful touch there is skipped, a likely one is not."""
    for c, who in ((.5, 0), (.8, 3)): T, C = scene(); by = touch(3, 1.6, (6, 0), (10, 0), (9, 0), T, chance=c); S = spells([C[0], by] + C[1:], T); s = next(s for s in S if s["track"] == 1); assert s["came_from"] == who and s["reception"] and abs(s["travelled"] - (11.7 if who == 0 else 6)) < .1
def test_a_doubtful_sender_is_less_sure(): T, C = scene(); sure = spells(C, T)[1]["from_sure"]; C[0]["chance"] = .7; s = spells(C, T)[1]; assert s["came_from"] == 0 and .5 < s["from_sure"] < sure - .05
def test_a_long_dribble_is_not_a_new_reception():
    """More than two seconds between two touches of one player: the ball still came from their own feet, not from whoever had it before."""
    T, C = scene(); C[2] = touch(1, 4.6, (12, -1.6), (0, -.6), (0, -12), T); C[3]["t"] = 5.6; S = [s for s in spells(C, T) if s["track"] == 1]; assert len(S) == 2 and S[0]["reception"] and not S[1]["reception"] and S[1]["came_from"] == 1
def test_a_bounce_does_not_break_the_journey(): T, C = scene(); drop = touch(None, 1.9, (9, 0), (10, 0), (10, 0), T, part="ground"); s = spells([C[0], drop] + C[1:], T)[1]; assert s["followed"] and s["bounces"] == 1 and abs(s["since_bounce"] - .3) < .01
def test_a_ball_already_at_the_feet_does_not_arrive(): T, C = scene(); C[1]["before"] = np.r_[1.0, 0, 0]; C[0] = touch(0, 1.0, (10.5, 0), (0, 0), (1.0, 0), T); s = spells(C, T)[1]; assert not s["arrives"]
def test_an_impossible_journey_has_no_passer(): T, C = scene(); T[0]["xy"] -= [45, 0]; C[0]["ball"][0] -= 45; s = spells(C, T)[1]; assert not s["reception"] and s["came_from"] == -1 and s["received"] == 0
def test_a_hardly_possible_journey_is_doubted(): T, C = scene(); sure = spells(C, T)[1]["received"]; T[0]["xy"] -= [20, 0]; C[0]["ball"][0] -= 20; s = spells(C, T)[1]; assert s["reception"] and s["received"] < sure - .1
def test_the_next_touch_by_somebody_else_ends_a_spell(): T, C = scene(); C[2] = touch(3, 3.0, (13, -1), (0, -2), (0, 5), T); S = spells(C, T); assert [s["track"] for s in S] == [0, 1, 3, 2] and S[1]["next_by"] == "other team" and S[1]["touches"] == 1
def test_pressure_counts_only_opponents(): T, _ = scene(); T.append(man((12.5, 0))); near, at = pressure(T, 1, 50); assert near["rival"] == 3 and near["rivals_near"] == 1 and np.allclose(at, [15, 0], atol=.01)
def test_teams_and_goalkeepers():
    r = np.random.default_rng(0); T = [man((-30 + 6 * i, 4 * (i % 5) - 8), colour=np.array(BLUE) + r.normal(0, .02, 3)) for i in range(8)] + [man((-20 + 6 * i, 4 * (i % 4) - 6), colour=np.array(WHITE) - r.uniform(0, .03, 3)) for i in range(8)] + [man((-45, 0), colour=RED), man((45, 2), colour=(.9, .8, .1)), man((0, 10), colour=(0, 0, 0))]
    teams(T); assert [t["side"] for t in T] == [0] * 8 + [1] * 8 + [0, 1, -1] and [t["keeper"] for t in T] == [False] * 16 + [True, True, False] and ends(T) > 5
def test_an_unlikely_touch_starts_nothing(): T, C = scene(); C[1]["chance"] = C[2]["chance"] = .2; assert [s["track"] for s in spells(C, T)] == [0, 2]
