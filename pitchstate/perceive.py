"""Everything that needs the graphics card: people, ball candidates, body direction, shirt colour."""
from __future__ import annotations
import warnings
import numpy as np, torch, torch.nn.functional as F
from torchvision.ops import batched_nms, nms, roi_align
from .calib import Calibration
from .nets import BallNet, DirectionNet, IdentityNet, ball_peaks

TILE = 576

def region(cal: Calibration):
    """The strip of the picture that holds the pitch, with headroom for tall players and high balls."""
    g = np.stack(np.meshgrid(np.linspace(-53, 53, 107), np.linspace(-34.5, 34.5, 70)), -1).reshape(-1, 2); p = cal.to_pixel(g); p = p[np.isfinite(p).all(1)]
    w, h = cal.size; y0 = max(0, int(p[:, 1].min()) - 90) // 2 * 2; y1 = min(h, int(p[:, 1].max()) + 14); y1 = y0 + int(np.ceil((y1 - y0) / 32)) * 32
    while y1 > h: y1 -= 32
    return 0, y0, w // 32 * 32, y1

class Perceiver:
    def __init__(self, cal: Calibration, ball_weights, direction_weights, identity_weights=None, device="cuda", person_threshold=0.3, balls=6, ball_threshold=.08, pose=None, wide=False):
        """wide: look for the ball above and beyond the pitch as well, where a high ball is seen. A recording needs that; the live system does not."""
        warnings.filterwarnings("ignore"); import rfdetr
        self.cal, self.dev, self.th = cal, device, person_threshold; self.balls, self.bth, self.pose = balls, ball_threshold, pose; x0, y0, x1, y1 = region(cal); W, H = x1 - x0, y1 - y0; self.W, self.H = W, H; self.up = y0 // 32 * 32 if wide else 0; self.roi = x0, y0 - self.up, x1, y1
        self.det = rfdetr.RFDETRMedium().model.model.to(device).eval()
        self.ball = BallNet().to(device).eval().to(memory_format=torch.channels_last); self.ball.load_state_dict(torch.load(ball_weights, map_location=device)); self.ball.half()
        self.dir = DirectionNet().to(device).eval().to(memory_format=torch.channels_last); self.dir.load_state_dict(torch.load(direction_weights, map_location=device)); self.dir.half(); self.idn = None
        if identity_weights: self.idn = IdentityNet().to(device).eval().to(memory_format=torch.channels_last); self.idn.load_state_dict(torch.load(identity_weights, map_location=device)); self.idn.half()
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1); self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
        # people are looked for on tiles covering the pitch, at native detail when the strip is low enough
        g = np.stack(np.meshgrid(np.linspace(-53, 53, 107), np.linspace(-34.5, 34.5, 70)), -1).reshape(-1, 2); p = cal.to_pixel(g) - [x0, y0]; p = p[np.isfinite(p).all(1)]
        lo, hi = max(0, p[:, 0].min() - 30), min(W, p[:, 0].max() + 30); S = max(TILE, H); n = int(np.ceil((hi - lo - 90) / (S - 90))); self.S = S
        self.tiles = [(int(np.clip(x, 0, W - S)), 0) for x in np.linspace(lo, max(lo, hi - S), n)]
        U, V = np.meshgrid(np.arange(1, W, 2) + x0, np.arange(1, H, 2) + y0); xy = cal.to_pitch(np.c_[U.ravel(), V.ravel()]).reshape(U.shape + (2,))
        self.on = torch.tensor((np.abs(xy[..., 0]) < 54.5) & (np.abs(xy[..., 1]) < 36), device=device, dtype=torch.half)[None, None] if not wide else None

    def rgb(self, planes):
        """Camera colour format to RGB in [0, 1], on the card."""
        y = torch.from_numpy(np.stack([p[0] for p in planes])).to(self.dev, non_blocking=True)[:, None].half(); uv = torch.from_numpy(np.stack([p[1] for p in planes])).to(self.dev, non_blocking=True).half() - 128
        uv = F.interpolate(uv, scale_factor=2, mode="nearest"); y = (y - 16) * 1.164; u, v = uv[:, :1], uv[:, 1:]
        return (torch.cat([y + 1.596 * v, y - .392 * u - .813 * v, y + 2.017 * u], 1) / 255).clamp_(0, 1)

    @torch.inference_mode()
    def __call__(self, planes):
        im = self.rgb(planes); mid = im[1:2, :, self.up :]; x0, top = self.roi[:2]; y0 = top + self.up
        # ball
        b = self.ball(im.flip(1).reshape(1, 9, self.H + self.up, self.W).contiguous(memory_format=torch.channels_last)); pk = ball_peaks(b, self.balls, self.on)[0]
        # people
        S = self.S; t = torch.cat([F.pad(mid[:, :, y:y + S, x:x + S], (0, 0, 0, max(0, S - self.H))) for x, y in self.tiles]).float()
        if S != TILE: t = F.interpolate(t, size=TILE, mode="bilinear", antialias=True)
        with torch.autocast("cuda", torch.float16): o = self.det((t - self.mean) / self.std)
        s = o["pred_logits"].float()[..., 1].sigmoid(); bx = o["pred_boxes"].float() * S; i, j = (s > self.th).nonzero(as_tuple=True)
        c, sc = bx[i, j], s[i, j]; off = torch.tensor(self.tiles, device=self.dev, dtype=torch.float32)[i]; box = torch.cat([c[:, :2] - c[:, 2:] / 2 + off, c[:, :2] + c[:, 2:] / 2 + off], 1)
        k = nms(box, sc, .6); box, sc = box[k], sc[k]; bn = box.cpu().numpy(); foot = self.cal.to_pitch(np.c_[(bn[:, 0] + bn[:, 2]) / 2 + x0, bn[:, 3] + y0])
        ok = np.isfinite(foot).all(1) & (np.abs(foot[:, 0]) < 56) & (np.abs(foot[:, 1]) < 37.5); q = torch.from_numpy(np.flatnonzero(ok)).to(self.dev); box, sc, bn, foot = box[q], sc[q], bn[ok], foot[ok]
        n = len(bn); pts = self.pose(mid, box) if self.pose else None; out = dict(box=(bn + [x0, y0, x0, y0]).astype(np.float32), conf=sc.cpu().numpy().astype(np.float32), xy=foot.astype(np.float32))
        if pts is not None: out["pose"], out["spread"], out["belief"] = pts[0] + np.float32([x0, y0, 0]), pts[1], pts[2]
        if n:
            h = box[:, 3] - box[:, 1]; cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2; r = torch.stack([torch.zeros_like(cx), cx - .6 * h, cy - .6 * h, cx + .6 * h, cy + .6 * h], 1)
            cr = roi_align(mid.float(), r, 96, sampling_ratio=2, aligned=True); d = self.dir(cr.flip(1).half().contiguous(memory_format=torch.channels_last)).float()
            tor = cr[:, :, 26:48, 38:58]; g = tor[:, 1] - torch.maximum(tor[:, 0], tor[:, 2]); w = (g < .06).float() + 1e-3; col = (tor * w[:, None]).sum((2, 3)) / w.sum((1, 2))[:, None]
            leg = cr[:, :, 52:64, 38:58]; g = leg[:, 1] - torch.maximum(leg[:, 0], leg[:, 2]); w = (g < .06).float() + 1e-3; col2 = (leg * w[:, None]).sum((2, 3)) / w.sum((1, 2))[:, None]
            if self.idn is not None: nu, em = self.idn(IdentityNet.cut(cr.flip(1)).half().contiguous(memory_format=torch.channels_last)); out["who"] = torch.cat([nu.float()[:, :11].log_softmax(1), nu.float()[:, 11:].log_softmax(1), em.float()], 1).half().cpu().numpy()
            d = d.cpu().numpy(); ray = foot - self.cal.cam; ang = np.arctan2(d[:, 1], d[:, 0]) + np.arctan2(ray[:, 1], ray[:, 0])
            out |= dict(facing=np.angle(np.exp(1j * ang)).astype(np.float32), sure=np.hypot(*d.T).astype(np.float32), colour=torch.cat([col, col2], 1).cpu().numpy().astype(np.float32))
        else: out |= dict(facing=np.zeros(0, np.float32), sure=np.zeros(0, np.float32), colour=np.zeros((0, 6), np.float32), who=np.zeros((0, 149), np.float16))
        p = pk.cpu().numpy(); p = p[p[:, 2] > self.bth]; uv = p[:, :2] + [x0, top]; out["ball"] = np.c_[uv, p[:, 2], self.cal.to_pitch(uv).reshape(-1, 2)].astype(np.float32); return out
