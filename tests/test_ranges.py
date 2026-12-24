import numpy as np
from eval.ranges import gain
def made_up(r, tau=.02, sizes=(49, 692, 615, 557, 670, 777, 74, 102)): m = np.repeat(np.arange(8), sizes); return .02 + r.normal(0, tau, 8)[m] + r.choice([-1.0, 0, 1], len(m), p=[.15, .7, .15]), m
def test_asking_twice_adds_nothing():
    """The questions before and at arrival share an answer. Counting an answer twice must not make the range narrower."""
    d, m = made_up(np.random.default_rng(0)); assert np.allclose(gain(d, m), gain(np.r_[d, d], np.r_[m, m]))
def test_the_range_holds_the_truth():
    r = np.random.default_rng(1); hit = [lo <= .02 <= hi for lo, hi in (gain(*made_up(r))[1:3] for _ in range(1500))]; assert .925 < np.mean(hit) < .99
def test_the_two_test_matches_are_never_read_by_accident():
    from training.train_play import TE, allowed
    f = [f"data/pd_labels_{m}_1.npz" for m in (117092, 118576, *TE)]; assert allowed(f) == f[:2] and allowed(f, tests=True) == f
