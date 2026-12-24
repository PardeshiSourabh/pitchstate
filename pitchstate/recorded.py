"""What the video stage saw, kept in one file. Everything after that stage can run from it, without the film and without a graphics card."""
import numpy as np
KEYS = ("box", "conf", "xy", "facing", "sure", "colour", "who", "ball")
def save(path, ticks, obs, small=False):
    """One entry per tick. small: takes longer to write and about half the space."""
    d = {"tick": np.array(ticks)}
    for k in KEYS: d[k] = np.concatenate([o[k] for o in obs]).astype(np.float16 if k == "who" else np.float32); d[k + "_n"] = np.array([len(o[k]) for o in obs])
    (np.savez_compressed if small else np.savez)(path, **d)
def load(path):
    z = np.load(path); c = {k: np.r_[0, np.cumsum(z[k + "_n"])] for k in KEYS}; D = {k: z[k] for k in KEYS}
    return z["tick"], [{k: D[k][c[k][i]:c[k][i + 1]] for k in KEYS} for i in range(len(z["tick"]))]
