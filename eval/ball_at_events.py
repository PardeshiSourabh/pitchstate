"""Unseen match. At each labelled touch the ball must be near that player: how often do we find it there?

Events are logged a few frames off the true contact, so every offset in a short window is scored. A control
shifts the player by a random amount, to show how often a hit would happen by chance.
"""
import sys, json, warnings, numpy as np, cv2, torch; warnings.filterwarnings("ignore")
from pitchstate.calib import Calibration
from pitchstate.nets import BallNet, ball_peaks
from training.align_clips import quad
m, w = sys.argv[1], sys.argv[2]; J = json.load(open(f"data/labels/{m}_clip.json")); cal = Calibration.load(f"data/cams/{m}.npz"); h, st = J["half"], J["start"]
z = np.load(f"data/labels/{m}_{h}.npz"); ids = list(z["ids"]); XY = z["xy"]; ev = []; OFF = range(-14, 9, 2); fixp = lambda p: p + np.clip(quad(p) @ np.array(J["warp"]), -8, 8)
for e in json.load(open(f"data/labels/{m}_{h}.json"))["bas"]:
    k = e["frame"] - st
    if 20 < k < J["frames"] - 20 and e["player"] in ids and e["label"] in ("PASS", "DRIVE", "HIGH PASS", "CROSS", "SHOT", "FREE KICK"): ev.append((k, ids.index(e["player"]), e["label"]))
need = {k + o for k, _, _ in ev for o in OFF}; grab = {k + d for k in need for d in (-1, 0, 1)}
g = np.stack(np.meshgrid(np.linspace(-52.5, 52.5, 60), np.linspace(-34, 34, 40)), -1).reshape(-1, 2); px = cal.to_pixel(g); px = px[np.isfinite(px).all(1)]
cap = cv2.VideoCapture(f"data/st2/mot/clips/{m}.mp4"); W, H = int(cap.get(3)), int(cap.get(4))
y0 = max(0, int(px[:, 1].min()) - 90); y1 = min(H, int(px[:, 1].max()) + 10); y1 = y0 + (y1 - y0) // 32 * 32; x1 = W // 32 * 32
U, V = np.meshgrid(np.arange(0, x1, 2) + 1, np.arange(y0, y1, 2) + 1); on = np.isfinite(cal.g[..., 0]) & (np.abs(cal.g[..., 0]) < 54) & (np.abs(cal.g[..., 1]) < 35.5)
mask = torch.tensor(cv2.remap(on.astype(np.float32), (U / 8).astype(np.float32), (V / 8).astype(np.float32), 1) > .5).cuda().float()[None, None]
net = BallNet().cuda().eval().to(memory_format=torch.channels_last); net.load_state_dict(torch.load(w)); net.half(); buf = {}; Q = {}
for k in range(J["frames"]):
    cap.grab()
    if k not in grab: continue
    buf[k] = torch.from_numpy(cap.retrieve()[1][y0:y1, :x1]).cuda()
    if k - 1 in need:
        x = torch.cat([buf[k - 2], buf[k - 1], buf[k]], -1).permute(2, 0, 1)[None].half() / 255; q = ball_peaks(net(x.to(memory_format=torch.channels_last)), 5, mask)[0].cpu().numpy(); Q[k - 1] = (cal.to_pitch(q[:, :2] + [0, y0]), q[:, 2])
    buf = {a: b for a, b in buf.items() if a >= k - 1}
rng = np.random.default_rng(0); D = np.full((len(ev), len(OFF), 5), 99.); C = D.copy(); S = np.zeros(D.shape)
for i, (k, j, _) in enumerate(ev):
    s = rng.permutation([-1, 1])[0] * np.array([rng.uniform(8, 20), 0])
    for o, a in enumerate(OFF): p = fixp(XY[st + k + a, j]); D[i, o] = np.nan_to_num(np.linalg.norm(Q[k + a][0] - p, axis=1), nan=99); C[i, o] = np.nan_to_num(np.linalg.norm(Q[k + a][0] - p - s, axis=1), nan=99); S[i, o] = Q[k + a][1]
hit = D[..., 0] < 2.5; print(m, w, "touches", len(ev), "| best guess within 2.5 m, by frames from the logged touch:", {a: f"{x:.0%}" for a, x in zip(OFF, hit.mean(0))})
b = int(hit.mean(0).argmax()); sl = slice(max(0, b - 1), b + 2); sure = S[:, b, 0] > .5
print(f"   within 2 frames of offset {list(OFF)[b]}: best guess {hit[:, sl].any(1).mean():.0%}, any of 5 {(D[:, sl] < 2.5).any((1, 2)).mean():.0%}, chance level {(C[:, sl, 0] < 2.5).any(1).mean():.0%} | score > 0.5 on {sure.mean():.0%} of touches, right {hit[sure, b].mean():.0%}")
