"""The skeleton of every player: 17 points each, left and right told apart, from one frame.

Players are about 45 pixels tall here, so each is cut out and enlarged, nine to a picture. The network offers several
skeletons for each player, often with left and right swapped. The one it believes most is kept, as long as it fits the
player's box; how strongly it believed the swapped one is kept too, because that says when to doubt the sides.
Order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles; left before right in each pair.
"""
import numpy as np, torch
from torchvision.ops import roi_align
POINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
OTHER = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])       # the same point on the other side of the body
CELL, GRID, REACH = 192, 3, .68                        # pixels per player, players per side, half-width of the cut against the longer side of the box, so that a diving player fits too
FIT, SHARED = .35, .12                                 # least overlap with the player's box; two skeletons closer than this (in player heights) are one person

def choose(owner, xy, belief, box):
    """Give each player one of the skeletons offered to them. owner (m,): player; xy (m, 17, 2); belief (m,); box (n, 4).
    Returns the row picked for each player (-1: none) and the belief in the best skeleton with the sides the other way round."""
    n = len(box); pick, rival = np.full(n, -1), np.zeros(n, np.float32)
    if not len(owner): return pick, rival
    b = box[owner]; lo, hi = xy.min(1), xy.max(1); cut = np.clip(np.minimum(hi, b[:, 2:]) - np.maximum(lo, b[:, :2]), 0, None).prod(1); fit = cut / np.maximum((hi - lo).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - cut, 1e-6)
    score = np.where(fit > FIT, belief * fit, 0); best = np.zeros(n); np.maximum.at(best, owner, score); mid = (xy[:, 5::2] + xy[:, 6::2]) / 2; h = b[:, 3] - b[:, 1]; taken, spare = [], np.full(n, -1)
    for g in np.argsort(-score, kind="stable"):
        i = owner[g]
        if score[g] <= 0: break
        if pick[i] >= 0: continue
        if spare[i] < 0: spare[i] = g
        # one skeleton cannot be two people: whoever it fits less takes the next one offered, unless that is far worse
        if any(np.linalg.norm(mid[g] - mid[q], axis=1).mean() < SHARED * min(h[g], h[q]) for q in taken) or score[g] < .4 * best[i]: continue
        pick[i] = g; taken.append(g)
    pick = np.where(pick < 0, spare, pick)
    for i in np.flatnonzero(pick >= 0):
        c = np.flatnonzero((owner == i) & (fit > FIT)); p = xy[pick[i], 5:]; same, swapped = (np.linalg.norm(q - p, axis=2).sum(1) for q in (xy[c, 5:], xy[c][:, OTHER[5:]])); rival[i] = belief[c[swapped < same]].max(initial=0)
    return pick, rival

class Pose:
    def __init__(self):
        import rfdetr
        self.net = rfdetr.RFDETRKeypointPreview(num_classes=1).inference(compile=False, dtype=torch.float16)      # half precision: twice as fast, points move 0.04 px

    @torch.inference_mode()
    def __call__(self, image, box):
        """image (1, 3, H, W) in [0, 1] on the card; box (n, 4) in its pixels. Returns, NaN where unknown:
        points (n, 17, 3): x, y and confidence; spread (n, 17): how far off each point may be, in pixels, as the network sees it;
        belief (n, 2): in this skeleton, and in the best one with the sides the other way round."""
        n = len(box); points, spread, belief = np.full((n, 17, 3), np.nan, np.float32), np.full((n, 17), np.nan, np.float32), np.zeros((n, 2), np.float32)
        if not n: return points, spread, belief
        h = (box[:, 2:] - box[:, :2]).max(1).values * REACH; c = torch.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1); a = torch.cat([c - h[:, None], c + h[:, None]], 1); k = GRID * GRID
        cut = roi_align(image.float(), torch.cat([torch.zeros_like(h)[:, None], a], 1), CELL, sampling_ratio=2, aligned=True).clamp(0, 1); m = -(-n // k); cut = torch.cat([cut, cut.new_zeros(m * k - n, 3, CELL, CELL)])
        sheet = cut.view(m, GRID, GRID, 3, CELL, CELL).permute(0, 3, 1, 4, 2, 5).reshape(m, 3, GRID * CELL, GRID * CELL); R = self.net.predict([s for s in sheet], threshold=.1, include_source_image=False); R = R if isinstance(R, list) else [R]
        s = (CELL / (2 * h)).cpu().numpy(); a0 = a.cpu().numpy(); O, X, C, B, S = [], [], [], [], []
        for j, r in enumerate(R):
            if not len(r): continue
            xy = np.asarray(r.xy, np.float32); mid = np.median(xy, 1); col, row = (np.clip(mid[:, d] // CELL, 0, GRID - 1).astype(int) for d in (0, 1)); i = j * k + row * GRID + col; w = i < n; i = i[w]
            e = r.data["xyxy"]; area = (e[:, 2] - e[:, 0]) * (e[:, 3] - e[:, 1]) / (GRID * CELL) ** 2; v = r.data["covariance"]
            O.append(i); X.append((xy[w] - np.stack([col, row], 1)[w][:, None] * CELL) / s[i, None, None] + a0[i, None, :2]); C.append(np.asarray(r.keypoint_confidence)[w]); B.append(np.asarray(r.detection_confidence)[w]); S.append(np.sqrt(np.maximum((v[..., 0, 0] + v[..., 1, 1]) / 2 * area[:, None], 0))[w] / s[i, None])
        if not O: return points, spread, belief
        O, X, C, B, S = map(np.concatenate, (O, X, C, B, S)); pick, rival = choose(O, X, B, box.cpu().numpy()); g = np.flatnonzero(pick >= 0); p = pick[g]
        points[g, :, :2], points[g, :, 2], spread[g], belief[g, 0], belief[g, 1] = X[p], C[p], S[p], B[p], rival[g]; return points, spread, belief
