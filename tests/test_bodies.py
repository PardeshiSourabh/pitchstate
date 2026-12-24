"""One person must stay one track, two must stay two, and left and right must come out the right way round."""
import numpy as np, pytest
from conftest import body, frame
from pitchstate import bodies
from pitchstate.pose import OTHER
BLUE, WHITE = (.1, .2, .7), (.9, .9, .9)
def walk(t, a, b, v=1.5): d = np.subtract(b, a, dtype=float); return np.array(a, float) + d / np.linalg.norm(d) * v * t / 25
def test_a_ray_goes_through_what_is_seen(dome):
    P = np.array([[0, 0, 0], [-40, -30, 1.7], [30, 20, 6], [10, -10, 12.0]]); uv = dome.see(P); assert np.allclose(uv, dome.exact(P), atol=.1); d = P - np.r_[dome.cam, dome.height]; assert np.allclose(dome.ray(uv), d / np.linalg.norm(d, axis=1, keepdims=True), atol=1e-4); assert np.isnan(dome.see([[0, 80, 2]])).all()
def test_people_stand_where_their_feet_are(dome):
    P = np.array([[-35.0, -20], [0, 0], [38, 10]]); o = frame(dome, [(body(p, 0), 0, BLUE) for p in P], noise=0); assert np.abs(dome.stand(o["box"]) - P).max() < .25
def test_a_calibration_without_rays_says_so(cal):
    with pytest.raises(ValueError, match="fit_lines"): cal.ray([[0, 0]])
def test_opponents_who_cross_keep_their_tracks(dome):
    R = [(f, frame(dome, [(body(walk(f, (-3, 0), (3, .3), 2.5), 0), 0, BLUE), (body(walk(f, (3, .3), (-3, 0), 2.5), np.pi), np.pi, WHITE)])) for f in range(60)]; T = bodies.join(R); assert len(T) == 2 and all(len(set(t["j"].tolist())) == 1 and len(t["frame"]) == 60 for t in T)
def test_a_short_gap_is_bridged(dome):
    R = [(f, frame(dome, [(body(walk(f, (-3, 0), (3, 0)), 0), 0, BLUE)])) for f in range(80) if not 30 <= f < 42]; T = bodies.join(R); assert len(T) == 1 and len(T[0]["frame"]) == 68
def test_two_boxes_on_one_person_are_one_person(dome):
    R = []
    for f in range(80):                                     # the old box ends while a new one, a little to the side, has already begun
        o = frame(dome, [(body(walk(f, (-3, 0), (3, 0)), 0), 0, BLUE)]); two = {k: np.repeat(v, 2, 0) if k != "ball" else v for k, v in o.items()}; two["box"][1, [0, 2]] += 9; two["pose"][1, :, 0] += 5; two["conf"] = np.array([.9, .8], np.float32); keep = [0] if f < 40 else [0, 1] if f < 46 else [1]; R.append((f, {k: v[keep] if k != "ball" else v for k, v in two.items()}))
    T = bodies.join(R); assert len(T) == 1 and T[0]["frame"].tolist() == list(range(80))
def stroll(dome, face, swap, rng, n=120):
    """A player walking that way. swap (n,): in which frames the network has the sides the wrong way round."""
    R, truth = [], []; d = np.array([np.cos(face), np.sin(face)])
    for f in range(n):
        o = frame(dome, [(body(np.array([2.0, -5]) + d * 1.4 * f / 25, face, step=.6 * np.sin(f / 25 * 2 * np.pi)), face, BLUE)], rng=rng, noise=.8); truth.append(o["pose"][0].copy())
        if swap[f]: o["pose"] = o["pose"][:, OTHER]; o["belief"][:] = [.5, .4]
        R.append((f, o))
    T = [bodies.settle(t) for t in bodies.gather(R, bodies.join(R), dome.cam)]; assert len(T) == 1; return T[0], np.array(truth)
@pytest.mark.parametrize("face", [-np.pi / 2, np.pi / 2, -.9])
def test_swapped_legs_are_put_right(dome, face):
    rng = np.random.default_rng(1); t, truth = stroll(dome, face, rng.uniform(size=120) < .3, rng); right = np.linalg.norm(t["body"][:, 11:, :2] - truth[:, 11:, :2], axis=2).max(1) < .01; assert right.mean() > .95 and t["side_legs"][right].mean() > .9
def test_a_whole_track_the_wrong_way_round_is_turned(dome):
    t, truth = stroll(dome, -np.pi / 2, np.ones(120, bool), np.random.default_rng(2)); assert (np.linalg.norm(t["body"][:, 5:, :2] - truth[:, 5:, :2], axis=2).max(1) < .01).mean() > .95
def test_unsure_when_nothing_tells_the_sides_apart(dome):
    """Seen exactly from the side, with the sides swapped half of the time, no frame may be called certain."""
    rng = np.random.default_rng(3); t, _ = stroll(dome, 0.0, rng.uniform(size=120) < .5, rng); assert t["side_torso"].mean() < .97
