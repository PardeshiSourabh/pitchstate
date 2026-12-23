"""The skeleton of every player: 17 points each, left and right told apart, from one frame.

Players are about 45 pixels tall here, so each is cut out and enlarged, nine to a picture. A skeleton belongs to the
player whose box it matches; if none matches, his points are left unknown.
Order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles; left before right in each pair.
"""
import numpy as np, torch
from torchvision.ops import box_iou, roi_align
POINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
CELL, GRID, REACH = 192, 3, .68                        # pixels per player, players per side, half-width of the cut in player heights

class Pose:
    def __init__(self):
        import rfdetr
        self.net = rfdetr.RFDETRKeypointPreview(num_classes=1)

    @torch.inference_mode()
    def __call__(self, image, box):
        """image (1, 3, H, W) in [0, 1] on the card; box (n, 4) in its pixels. Returns points (n, 17, 3): x, y and confidence, NaN where unknown."""
        n = len(box); out = np.full((n, 17, 3), np.nan, np.float32)
        if not n: return out
        h = (box[:, 3] - box[:, 1]) * REACH; c = torch.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1); a = torch.cat([c - h[:, None], c + h[:, None]], 1); k = GRID * GRID
        cut = roi_align(image.float(), torch.cat([torch.zeros_like(h)[:, None], a], 1), CELL, sampling_ratio=2, aligned=True).clamp(0, 1); m = -(-n // k); cut = torch.cat([cut, cut.new_zeros(m * k - n, 3, CELL, CELL)])
        sheet = cut.view(m, GRID, GRID, 3, CELL, CELL).permute(0, 3, 1, 4, 2, 5).reshape(m, 3, GRID * CELL, GRID * CELL); R = self.net.predict([s for s in sheet], threshold=.1, include_source_image=False); R = R if isinstance(R, list) else [R]
        s = (CELL / (2 * h)).cpu().numpy(); a0 = a.cpu().numpy(); b = box.cpu().numpy()
        for j, r in enumerate(R):
            if not len(r): continue
            xy = np.asarray(r.xy, np.float32); kc = np.asarray(r.keypoint_confidence, np.float32); mid = np.median(xy, 1); cell = (np.clip(mid[:, 1] // CELL, 0, GRID - 1) * GRID + np.clip(mid[:, 0] // CELL, 0, GRID - 1)).astype(int)
            for q in range(k):
                i = j * k + q
                if i >= n: break
                w = np.flatnonzero(cell == q)
                if not len(w): continue
                p = (xy[w] - [q % GRID * CELL, q // GRID * CELL]) / s[i] + a0[i, :2]; t = np.concatenate([p.min(1), p.max(1)], 1); iou = box_iou(torch.from_numpy(t).float(), torch.from_numpy(b[i:i + 1]).float())[:, 0].numpy(); g = int(iou.argmax())
                if iou[g] > .35: out[i, :, :2], out[i, :, 2] = p[g], kc[w[g]]
        return out
