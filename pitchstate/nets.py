"""The two small networks this project trains: one finds the ball, one reads body direction."""
import torch, torch.nn as nn, torch.nn.functional as F

def cbr(i, o, s=1, g=1, k=3): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class Res(nn.Module):
    def __init__(s, c): super().__init__(); s.f = nn.Sequential(cbr(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return F.relu(x + s.f(x), inplace=True)

class BallNet(nn.Module):
    """Three consecutive frames in, a map of ball likelihood out at half resolution, plus a sub-cell offset."""
    stride = 2
    def __init__(s, w=(24, 48, 80, 128)):
        super().__init__(); a, b, c, d = w
        s.e1 = nn.Sequential(cbr(9, a, 2, k=5), cbr(a, a)); s.e2 = nn.Sequential(cbr(a, b, 2), Res(b)); s.e3 = nn.Sequential(cbr(b, c, 2), Res(c), Res(c)); s.e4 = nn.Sequential(cbr(c, d, 2), Res(d), Res(d))
        s.u3 = cbr(d + c, c); s.u2 = cbr(c + b, b); s.u1 = cbr(b + a, a); s.out = nn.Conv2d(a, 3, 1)
        nn.init.constant_(s.out.bias[:1], -6.0)
    def forward(s, x):
        a = s.e1(x); b = s.e2(a); c = s.e3(b); d = s.e4(c); up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode="nearest")
        c = s.u3(torch.cat([up(d, c), c], 1)); b = s.u2(torch.cat([up(c, b), b], 1)); a = s.u1(torch.cat([up(b, a), a], 1)); return s.out(a)

@torch.inference_mode()
def ball_peaks(out, k=8, mask=None):
    """Top k separate peaks as (x, y, score) in input pixels."""
    h = out[:, :1].float().sigmoid()
    if mask is not None: h = h * mask
    p = h * (F.max_pool2d(h, 9, 1, 4) == h); s, i = p.flatten(1).topk(k); W = h.shape[-1]; y, x = i // W, i % W
    o = out[:, 1:].float().flatten(2).gather(2, i[:, None].expand(-1, 2, -1))
    return torch.stack([(x + .5 + o[:, 0]) * 2, (y + .5 + o[:, 1]) * 2, s], -1)

class DirectionNet(nn.Module):
    """Player crop in, body direction out: a 2-vector whose angle is the direction relative to the line of sight
    (0 = facing away from the camera, positive = turned to the right) and whose length is how sure it is."""
    size = 96
    def __init__(s, pretrained=False):
        super().__init__(); import torchvision
        s.b = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None); s.b.fc = nn.Linear(512, 2)
        s.register_buffer("m", torch.tensor([.406, .456, .485]).view(1, 3, 1, 1)); s.register_buffer("d", torch.tensor([.225, .224, .229]).view(1, 3, 1, 1))
    def forward(s, bgr01): return s.b((bgr01 - s.m) / s.d)

class IdentityNet(nn.Module):
    """Upper-body crop in; shirt number (tens and units digits) and a look-alike signature out."""
    def __init__(s, pretrained=False, dim=128):
        super().__init__(); import torchvision
        s.b = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None); s.b.fc = nn.Identity(); s.num = nn.Linear(512, 21); s.emb = nn.Linear(512, dim)
        s.register_buffer("m", torch.tensor([.406, .456, .485]).view(1, 3, 1, 1)); s.register_buffer("d", torch.tensor([.225, .224, .229]).view(1, 3, 1, 1))
    @staticmethod
    def cut(x96):
        """From the 96 px player crop, keep the upper body, enlarged."""
        return F.interpolate(x96[:, :, 12:64, 22:74], size=112, mode="bilinear", align_corners=False)
    def forward(s, x):
        f = s.b((x - s.m) / s.d); return s.num(f), F.normalize(s.emb(f).float(), dim=1)

def number_logp(out, numbers):
    """Log chance of each roster number. Digits: tens 0-10 (10 = single digit), units 0-9."""
    t, u = out[:, :11].float().log_softmax(1), out[:, 11:].float().log_softmax(1); n = torch.as_tensor(numbers, device=out.device); lt = t[:, torch.where(n < 10, 10, (n // 10) % 10)]; return torch.where(n > 99, t.max(1, keepdim=True).values - 1.5, lt) + u[:, n % 10]
