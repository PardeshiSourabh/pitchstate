"""Contact sheets for judging the ball finder by eye: its best guess at random moments of play."""
import sys, json, numpy as np, cv2, torch
from pitchstate.calib import Calibration
from pitchstate.nets import BallNet, ball_peaks
from training.align_clips import quad
m, w, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); J = json.load(open(f"data/labels/{m}_clip.json")); cal = Calibration.load(f"data/cams/{m}.npz"); live = np.load(f"data/labels/{m}_{J['half']}.npz")["live"][J["start"]:J["start"] + J["frames"]]
from pitchstate.perceive import region
x0, y0, x1, y1 = region(cal); U, V = np.meshgrid(np.arange(0, x1, 2) + 1, np.arange(y0, y1, 2) + 1); on = np.isfinite(cal.g[..., 0]) & (np.abs(cal.g[..., 0]) < 54.5) & (np.abs(cal.g[..., 1]) < 36)
mask = torch.tensor(cv2.remap(on.astype(np.float32), (U / 8).astype(np.float32), (V / 8).astype(np.float32), 1) > .5).cuda().float()[None, None]
net = BallNet().cuda().eval(); net.load_state_dict(torch.load(w)); net.half(); K = np.flatnonzero(live[: J["frames"] - 3]); K = np.sort(np.random.default_rng(7).choice(K[K > 5], n, replace=False)); cap = cv2.VideoCapture(f"data/st2/mot/clips/{m}.mp4"); b = {}; cells = []
want = {k + d for k in K for d in (-1, 0, 1)}
for k in range(K[-1] + 2):
    cap.grab()
    if k not in want: continue
    b[k] = cap.retrieve()[1]
    if k - 1 in K:
        x = torch.cat([torch.from_numpy(b[j][y0:y1, :x1].copy()).cuda() for j in (k - 2, k - 1, k)], -1).permute(2, 0, 1)[None].half() / 255; q = ball_peaks(net(x), 3, mask)[0].cpu().numpy(); im = cv2.copyMakeBorder(b[k - 1], 60, 60, 60, 60, cv2.BORDER_CONSTANT); u, v = int(q[0, 0]) + 60, int(q[0, 1] + y0) + 60
        c = cv2.resize(im[v - 28:v + 28, u - 28:u + 28], (150, 150), interpolation=cv2.INTER_CUBIC); cv2.putText(c, f"{len(cells)} {q[0, 2]:.2f}", (3, 13), 0, .42, (255, 255, 255), 1); cells.append(c); b = {a: f for a, f in b.items() if a >= k - 1}
r = 12; cells += [np.zeros((150, 150, 3), np.uint8)] * (-len(cells) % r); cv2.imwrite(out, np.vstack([np.hstack(cells[i:i + r]) for i in range(0, len(cells), r)]))
