"""How sure is a difference? Questions about one spell on the ball share an answer, and everything in one match is related.
So whole matches are the unit, one is left out at a time, and the range is widened for having only a few of them (Student's t)."""
import numpy as np
from scipy.stats import t
def gain(d, match):
    """d: the gain on each question. Returns the average, both ends of its 95% range, and in how many matches the gain is above zero."""
    d = np.asarray(d, float); u, i = np.unique(match, return_inverse=True); s, n = np.bincount(i, d), np.bincount(i); one = (s.sum() - s) / (n.sum() - n); G = len(u); half = t.ppf(.975, G - 1) * np.sqrt((G - 1) / G * ((one - one.mean()) ** 2).sum()); m = s.sum() / n.sum(); return float(m), float(m - half), float(m + half), int((s > 0).sum())
