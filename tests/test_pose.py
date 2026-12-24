"""Of the skeletons the network offers, the right one must be kept, and a doubt about left and right must not be lost."""
import numpy as np
from pitchstate.pose import OTHER, POINTS, choose

def person(x, y=100.0, h=45.0):
    """A standing figure seen from behind: left points on the left. Feet at (x, y)."""
    up = dict(nose=.93, eye=.95, ear=.94, shoulder=.82, elbow=.62, wrist=.47, hip=.5, knee=.27, ankle=0.0); out = dict(nose=0, eye=.03, ear=.05, shoulder=.11, elbow=.14, wrist=.15, hip=.08, knee=.08, ankle=.08); k = [p.split("_") for p in POINTS]
    return np.array([[x + h * out[q[-1]] * (0 if len(q) == 1 else -1 if q[0] == "left" else 1), y - h * up[q[-1]]] for q in k], np.float32)
def box(x, y=100.0, h=45.0): return np.array([x - .16 * h, y - .96 * h, x + .16 * h, y + .01 * h], np.float32)

def test_belief_decides_and_the_swapped_one_is_remembered():
    a = person(50); x = np.stack([a[OTHER], a, a + [30, 0]]); pick, rival = choose(np.array([0, 0, 0]), x, np.array([.3, .7, .9], np.float32), box(50)[None])
    assert pick.tolist() == [1] and np.isclose(rival[0], .3)                          # the surest one is somebody else, outside the box
def test_no_rival_when_all_agree(): a = person(50); assert choose(np.array([0, 0]), np.stack([a, a + .5]), np.array([.7, .4], np.float32), box(50)[None])[1][0] == 0
def test_one_skeleton_is_not_given_to_two_people():
    a, b = person(50), person(58); pick, _ = choose(np.array([0, 1, 1]), np.stack([a, a, b]), np.array([.8, .6, .5], np.float32), np.stack([box(50), box(58)])); assert pick.tolist() == [0, 2]
def test_nothing_offered_nothing_given(): assert choose(np.zeros(0, int), np.zeros((0, 17, 2), np.float32), np.zeros(0, np.float32), np.stack([box(50), box(90)]))[0].tolist() == [-1, -1]; assert choose(np.array([0]), person(200)[None], np.array([.9], np.float32), box(50)[None])[0].tolist() == [-1]
