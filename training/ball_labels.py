"""Make ball training examples without hand labels.

Round 1 (no weights): a general detector looks near the rough ball path supplied with the dataset.
Round 2 (weights given): the ball network from round 1 also searches the whole pitch.
Either way, the most consistent chain of sightings through time becomes the label. Moments with no believable
sighting are left out rather than guessed. Confident sightings that are not on the chain become counter-examples.

Usage: ball_labels.py MATCH OUT [WEIGHTS] [EVERY]
"""
import sys, json, warnings, numpy as np, cv2, torch; warnings.filterwarnings("ignore")
from pitchstate.calib import Calibration
from pitchstate.nets import BallNet, ball_peaks
from training.align_clips import quad
import rfdetr
m, name = sys.argv[1], sys.argv[2]; weights = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None; every = int(sys.argv[4]) if len(sys.argv) > 4 else 5
J = json.load(open(f"data/labels/{m}_clip.json")); cal = Calibration.load(f"data/cams/{m}.npz"); h, start = J["half"], J["start"]
z = np.load(f"data/labels/{m}_{h}.npz"); ball = z["ball"].copy(); ball = ball + np.clip(quad(ball) @ np.array(J["warp"]), -8, 8)
path = f"data/st2/mot/clips/{m}.mp4"; cap = cv2.VideoCapture(path); N, W, H = int(cap.get(7)), int(cap.get(3)), int(cap.get(4)); N = min(N, len(ball) - start)
prior = cal.to_pixel(np.nan_to_num(ball[start:start + N], nan=999)); S = 448; rng = np.random.default_rng(0)
K = np.array([k for k in range(2, N - 2) if k % every == 0 and np.isfinite(prior[k]).all()]); n = len(K); at = {k: i for i, k in enumerate(K)}
g = np.stack(np.meshgrid(np.linspace(-52.5, 52.5, 60), np.linspace(-34, 34, 40)), -1).reshape(-1, 2); px = cal.to_pixel(g); px = px[np.isfinite(px).all(1)]
y0 = max(0, int(px[:, 1].min()) - 90); y1 = min(H, int(px[:, 1].max()) + 10); y1 = y0 + (y1 - y0) // 32 * 32; x1 = W // 32 * 32
det = rfdetr.RFDETRMedium(); net = None
if weights:
    net = BallNet().cuda().eval().to(memory_format=torch.channels_last); net.load_state_dict(torch.load(weights)); net.half()
    U, V = np.meshgrid(np.arange(0, x1, 2) + 1, np.arange(y0, y1, 2) + 1); on = np.isfinite(cal.g[..., 0]) & (np.abs(cal.g[..., 0]) < 54) & (np.abs(cal.g[..., 1]) < 35.5)
    mask = torch.tensor(cv2.remap(on.astype(np.float32), (U / 8).astype(np.float32), (V / 8).astype(np.float32), 1) > .5).cuda().float()[None, None]
# pass 1: sightings
cand = [[(np.nan, np.nan, 0, 0)] for _ in K]; buf, tag, ims = [], [], {}
def flush():
    r = det.predict(buf, threshold=.15, include_source_image=False); r = r if isinstance(r, list) else [r]
    for (i, o), q in zip(tag, r):
        for b, s in zip(q.xyxy[q.class_id == 37], q.confidence[q.class_id == 37]): cand[i].append((o[0] + (b[0] + b[2]) / 2, o[1] + (b[1] + b[3]) / 2, b[2] - b[0], min(1, s + .2)))
    buf.clear(); tag.clear()
for k in range(N):
    cap.grab()
    if not ({k - 1, k, k + 1} & at.keys()): continue
    im = cap.retrieve()[1]
    if k in at:
        o = np.clip(prior[k] - S / 2, 0, [W - S, H - S]).astype(int); buf.append(np.ascontiguousarray(im[o[1]:o[1] + S, o[0]:o[0] + S, ::-1])); tag.append((at[k], o))
        if len(buf) == 16: flush()
    if net is not None:
        ims[k] = torch.from_numpy(im[y0:y1, :x1]).cuda()
        if k - 1 in at:
            x = torch.cat([ims[k - 2], ims[k - 1], ims[k]], -1).permute(2, 0, 1)[None].half() / 255
            for a, b, s in ball_peaks(net(x.to(memory_format=torch.channels_last)), 8, mask)[0].cpu().numpy():
                if s > .15: cand[at[k - 1]].append((a, b + y0, 0, s))
        ims = {a: b for a, b in ims.items() if a >= k - 1}
if buf: flush()
cand = [np.array(c, float) for c in cand]; ppm = np.maximum(cal.scale(ball[start + K]), 8)
# places that "see a ball" for most of the clip are markings, not balls
cell = {}
for i, c in enumerate(cand):
    for q in {(int(a // 12), int(b // 12)) for a, b in c[1:, :2]}: cell[q] = cell.get(q, 0) + 1
static = lambda a, b: sum(cell.get((int(a // 12) + i, int(b // 12) + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1)) > .15 * n
# best chain through time: strong sightings, near the rough path, no impossible jumps; "not seen" is always allowed
score, back = [None] * n, [None] * n
for i, L in enumerate(cand):
    d = np.hypot(L[:, 0] - prior[K[i]][0], L[:, 1] - prior[K[i]][1]) / ppm[i]; st = np.array([False] + [static(a, b) for a, b in L[1:, :2]])
    u = np.where(np.isnan(L[:, 0]), 0.0, 1.2 * L[:, 3] + .2 - np.minimum(.06 * d, .9) - 2 * st)
    if i == 0: score[i], back[i] = u, np.zeros(len(u), int); continue
    P = cand[i - 1]; dt = (K[i] - K[i - 1]) / 25; j = np.hypot(L[:, None, 0] - P[None, :, 0], L[:, None, 1] - P[None, :, 1]) / ppm[i] / dt
    a = score[i - 1][None] + np.where(np.isnan(j), -.15, np.where(j < 3, .3, np.where(j < 40, .3 - .02 * (j - 3), -3))); back[i] = a.argmax(1); score[i] = u + a.max(1)
pick = np.zeros(n, int); pick[-1] = score[-1].argmax()
for i in range(n - 1, 0, -1): pick[i - 1] = back[i][pick[i]]
lab = np.array([cand[i][pick[i]] for i in range(n)]); seen = np.isfinite(lab[:, 0])
near = np.array([np.nanmin(np.r_[99999, [np.hypot(*(lab[i, :2] - lab[j, :2])) for j in (i - 1, i + 1) if 0 <= j < n and seen[j] and seen[i]]]) for i in range(n)]); seen &= near < 40 * ppm * every / 25   # must have a neighbour that agrees
# pass 2: crops
rows = []                                                     # frame, origin x y, label x y (nan = no ball), kind 0 ball 1 empty 2 false alarm
for i, k in enumerate(K):
    if seen[i]: rows.append((k, *np.clip(lab[i, :2] + rng.uniform(-100, 100, 2) - S / 2, 0, [W - S, H - S]).astype(int), *lab[i, :2], 0))
    if not seen[i]: continue
    if i % 3 == 0:
        o = np.clip(cal.to_pixel(np.c_[rng.uniform(-50, 50), rng.uniform(-32, 32)])[0] - S / 2, 0, [W - S, H - S]).astype(int); rows.append((k, *o, *lab[i, :2], 1))
    bad = [c for c in cand[i][1:] if c[3] > .3 and np.hypot(*(c[:2] - lab[i, :2])) > 150]
    if bad and rng.random() < .5: c = bad[rng.integers(len(bad))]; rows.append((k, *np.clip(c[:2] + rng.uniform(-60, 60, 2) - S / 2, 0, [W - S, H - S]).astype(int), *lab[i, :2], 2))
R = np.array(rows, float); ins = ((R[:, 3:5] - R[:, 1:3] > 4) & (R[:, 3:5] - R[:, 1:3] < S - 4)).all(1); R[~ins, 3:5] = np.nan
X = np.lib.format.open_memmap(f"data/ball_{m}_{name}.npy", "w+", np.uint8, (len(R), 3, S, S, 3)); want = {}
for r, q in enumerate(R):
    for d in (-1, 0, 1): want.setdefault(int(q[0]) + d, []).append((r, d + 1))
cap = cv2.VideoCapture(path)
for k in range(N):
    cap.grab()
    if k in want:
        im = cap.retrieve()[1]
        for r, d in want[k]: a, b = R[r, 1:3].astype(int); X[r, d] = im[b:b + S, a:a + S]
np.savez(f"data/ball_{m}_{name}.npz", org=R[:, 1:3], label=R[:, 3:5], frame=R[:, 0], kind=R[:, 5])
q = np.hypot(*(lab[:, :2] - prior[K]).T)[seen] / ppm[seen]; far = ball[start + K, 1] < -10
print(m, name, f"{n} moments, labelled {seen.mean():.0%} (far side {seen[far].mean():.0%}), distance from rough path m median {np.median(q):.1f} p90 {np.percentile(q, 90):.1f} | rows: ball {int((R[:, 5] == 0).sum())}, empty {int((R[:, 5] == 1).sum())}, false alarms {int((R[:, 5] == 2).sum())}", flush=True)
