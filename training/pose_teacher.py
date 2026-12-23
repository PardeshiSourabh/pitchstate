"""Body direction from a general pose model, as a teacher for poses that movement cannot label.

Run once over stored crops. From behind, a person's left shoulder is on the left of the picture; from the front
it is on the right. The nose or ears, relative to the shoulders, say which side he is turned to.
"""
import sys, warnings, numpy as np, torch, cv2; warnings.filterwarnings("ignore")
G, S = 3, 192
def direction(kp, cf):
    """kp (n, 17, 2), cf (n, 17), COCO order. Returns angle (0 away, + right) and how clear it is."""
    ls, rs, lh, rh = (kp[:, i] for i in (5, 6, 11, 12)); sm, hm = (ls + rs) / 2, (lh + rh) / 2; T = np.maximum(np.linalg.norm(sm - hm, axis=1), 8); up = (sm - hm) / T[:, None]; right = np.stack([-up[:, 1], up[:, 0]], 1)
    across = ((rs - ls) * right).sum(1) / T / .72 * .65 + ((rh - lh) * right).sum(1) / T / .45 * .35                      # + when seen from behind
    hc = cf[:, :5]; hw = hc * np.array([1.5, 1, 1, .8, .8]); head = (kp[:, :5] * hw[..., None]).sum(1) / np.maximum(hw.sum(1), 1e-6)[:, None]; turn = ((head - sm) * right).sum(1) / T / .22 * np.clip(hw.sum(1), 0, 1); c = np.minimum.reduce([cf[:, 5], cf[:, 6], np.maximum(cf[:, 11], cf[:, 12])])
    return np.arctan2(turn, across), np.hypot(turn, across) * c
def run(X, net, batch=8):
    n = len(X); K, C = np.zeros((n, 17, 2), np.float32), np.zeros((n, 17), np.float32); pages = range(0, n, G * G); buf, at = [], []
    def flush():
        r = net.predict(buf, threshold=.25, include_source_image=False); r = r if isinstance(r, list) else [r]
        for s, o in zip(at, r):
            xy, cf = np.asarray(o.xy), np.asarray(o.keypoint_confidence if hasattr(o, "keypoint_confidence") else o.confidence); 
            if not len(xy): continue
            box = np.asarray(o.data["xyxy"]); cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2; cell = (cy // S).astype(int) * G + (cx // S).astype(int); off = np.hypot(cx % S - S / 2, cy % S - S / 2); hgt = box[:, 3] - box[:, 1]
            for q in np.unique(cell):
                if s + q >= n or q >= G * G: continue
                j = np.flatnonzero((cell == q) & (off < 35) & (hgt > 100))
                if len(j): i = j[np.argmin(off[j])]; K[s + q], C[s + q] = xy[i] - [q % G * S, q // G * S], cf[i]
        buf.clear(); at.clear()
    for s in pages:
        t = [cv2.resize(x, (S, S), interpolation=cv2.INTER_CUBIC) for x in X[s:s + G * G]]; t += [np.zeros((S, S, 3), np.uint8)] * (G * G - len(t)); buf.append(np.ascontiguousarray(np.vstack([np.hstack(t[r * G:r * G + G]) for r in range(G)])[..., ::-1])); at.append(s)
        if len(buf) == batch: flush()
    if buf: flush()
    return direction(K, C)
if __name__ == "__main__":
    import rfdetr, time
    net = rfdetr.RFDETRKeypointPreview(); wrap = lambda a: np.angle(np.exp(1j * a))
    for m in sys.argv[2:]:
        z = np.load(f"data/crops_{m}.npz"); X, M = z["X"], z["M"]; sp = np.hypot(M[:, 5], M[:, 6]); rng = np.random.default_rng(0)
        if sys.argv[1] == "test": k = rng.choice(np.flatnonzero((sp > 3) & (M[:, 8] < .2)), 900, replace=False)
        else: k = np.sort(np.r_[rng.permutation(np.flatnonzero((M[:, 8] < .35) & (sp < 3)))[:7000], rng.permutation(np.flatnonzero((M[:, 8] < .35) & (sp >= 3)))[:1500]])
        t = time.time(); a, c = run(X[k], net)
        if sys.argv[1] == "test":
            tr = wrap(np.arctan2(M[k, 6], M[k, 5]) - M[k, 7]); e = np.degrees(np.abs(wrap(a - tr))); print(m, f"{len(k) / (time.time() - t):.0f} a second | found {np.mean(c > 0):.0%}")
            for q in (0.01, .2, .4, .6, .8): j = c > q; print(f"   clearness over {q}: {j.mean():.0%} of players, within 30 {np.mean(e[j] < 30):.0%}, within 45 {np.mean(e[j] < 45):.0%}, over 90 {np.mean(e[j] > 90):.0%}; signed {np.median(np.degrees(wrap(a - tr))[j]):.0f}")
        else: np.savez(f"data/pose_{m}.npz", k=k, a=a, c=c); print(m, len(k), f"clear {np.mean(c > .4):.0%}, {time.time() - t:.0f} s", flush=True)
