"""Where the live system puts the ball. The camera in these tests knows exactly where any point in space is seen."""
import numpy as np, pytest
from pitchstate.track import LAG, Ball
def follow(cal, path, ticks=26, wrong=False):
    """Feed the true path to the tracker. Returns what it says, and the truth at the same moment."""
    B, out = Ball(cal), None
    for k in range(ticks): p = np.asarray(path(k * .1), float); uv = cal.exact(p[None])[0]; out = B.step(np.r_[uv, .9, (99, -99) if wrong else cal.to_pitch(uv[None])[0]][None])
    return out, np.asarray(path((ticks - 1 - LAG) * .1), float)
@pytest.mark.parametrize("y, far", [(30, 20), (0, 50), (-30, 80)])
def test_a_rolling_ball_is_where_it_lies(dome, y, far):
    """Its middle is .11 m above the grass. Taken for a point on the ground, it would land .3 m too far away at 20 m and 1.2 m at 80 m."""
    r, true = follow(dome, lambda t: (-5 + 4 * t, y, .11)); assert r["z"] == 0 and np.linalg.norm(r["xy"] - true[:2]) < .12 and np.linalg.norm(r["v"] - [4, 0]) < .4
def test_a_ball_in_the_air_keeps_its_place_and_height(dome):
    """A flight was already followed in three dimensions, so the correction must not move it."""
    r, true = follow(dome, lambda t: (-15 + 18 * t, 5 - 2 * t, .11 + 7 * t - 4.905 * t * t), 15); assert r["air"] > .5 and np.linalg.norm(r["xy"] - true[:2]) < .35 and abs(r["z"] + .11 - true[2]) < .1
def test_the_place_comes_from_the_pixels(dome):
    """Older recordings hold a place on the pitch that was worked out without the ball's height. It must not matter."""
    a, b = (follow(dome, lambda t: (-5 + 4 * t, -20, .11), wrong=w)[0] for w in (False, True)); assert np.allclose(a["xy"], b["xy"]) and np.allclose(a["v"], b["v"])
