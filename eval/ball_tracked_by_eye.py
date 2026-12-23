"""Contact sheet of the tracked ball at random live moments of an unseen match. Yellow ring: claimed seen. Blue: estimated. Text: score."""
import sys, numpy as np, cv2
from eval.tracking import *
m, what, out, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 3; cal = Calibration.load(f"data/cams/{m}.npz"); G = truth(m, what); tick, O = load(f"data/obs_{m}_{what}.npz"); B = Ball(cal); R = {}
for t, o in zip(tick, O):
    b = B.step(o["ball"])
    if b: R[int(t) - LAG] = b
K = [k for k in R if k > 20 and int(round(k * 2.5)) < len(G["live"]) and G["live"][int(round(k * 2.5))]]; K = np.sort(np.random.default_rng(seed).choice(K, n, replace=False)); cap = cv2.VideoCapture(f"data/st2/mot/clips/{m}.mp4"); f = -1; cells = []
for i, k in enumerate(K):
    b = R[k]; want = int(round(k * 2.5))
    while f < want: cap.grab(); f += 1
    uv = b["uv"] if b["seen"] else cal.to_pixel(b["xy"][None])[0] if np.isfinite(b["xy"]).all() else None
    if uv is None or not np.isfinite(uv).all(): c = np.full((150, 150, 3), 60, np.uint8); cv2.putText(c, f"{i} unknown", (3, 13), 0, .42, (255, 255, 255), 1); cells.append(c); continue
    im = cv2.copyMakeBorder(cap.retrieve()[1], 60, 60, 60, 60, cv2.BORDER_CONSTANT); u, v = int(uv[0]) + 60, int(uv[1]) + 60; c = cv2.resize(im[max(0, v - 30):v + 30, max(0, u - 30):u + 30], (150, 150), interpolation=cv2.INTER_CUBIC); cv2.circle(c, (75, 75), 20, (0, 230, 255) if b["sure"] else (255, 140, 0), 1); cv2.putText(c, f"{i} {b['score']:.2f} a{b['air']:.1f}", (3, 13), 0, .42, (255, 255, 255), 1); cells.append(c)
r = 12; cells += [np.zeros((150, 150, 3), np.uint8)] * (-len(cells) % r); cv2.imwrite(out, np.vstack([np.hstack(cells[i:i + r]) for i in range(0, len(cells), r)])); print("called measured", sum(R[k]["sure"] for k in K), "of", n)
