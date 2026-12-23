"""Learn body direction without hand labels.

Two teachers. Movement: people on the move mostly face where they go, runners almost always, walkers sometimes
backwards, and the loss allows for that. Pose: a general pose model gives a rough direction for slow and standing
players. A readable shirt number overrules a pose that says he faces the camera. Tested on matches not trained on.
Usage: train_direction.py TRAIN TEST OUT EPOCHS
"""
import sys, time, numpy as np, torch, torch.nn.functional as F
from pitchstate.nets import DirectionNet
torch.manual_seed(0); wrap = lambda a: np.angle(np.exp(1j * a))
def load(m): z = np.load(f"data/crops_{m}.npz"); M = z["M"]; sp = np.hypot(M[:, 5], M[:, 6]); return z["X"], M, sp, wrap(np.arctan2(M[:, 6], M[:, 5]) - M[:, 7])
u = lambda *s, lo=0., hi=1.: torch.empty(*s, device="cuda").uniform_(lo, hi)
def like(o, y): k = o.norm(dim=1) + 1e-4; return o[:, 0] * y.cos() + o[:, 1] * y.sin() - torch.log(torch.special.i0e(k)) - k - 1.8379
def fit(X, I, A, back, odd, weight, epochs, bs=128):
    """X holds every picture once and I says which to use, so memory stays flat. back: chance he faces the other way; odd: chance the direction says nothing."""
    n = len(I); net = DirectionNet(True).cuda().to(memory_format=torch.channels_last); steps = epochs * (n // bs); opt = torch.optim.AdamW(net.parameters(), 8e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-4, total_steps=steps); net.train()
    for e in range(epochs):
        for b in torch.randperm(n)[: n // bs * bs].split(bs):
            x = X[I[b]].cuda().permute(0, 3, 1, 2).float() / 255; y = A[b].cuda(); pb, po, w = back[b].cuda(), odd[b].cuda(), weight[b].cuda(); f = torch.where(u(bs) < .5, -1., 1.); y = y * f; s = u(bs, lo=.8, hi=1.2); r = u(bs, lo=-.15, hi=.15); th = torch.stack([torch.stack([f * s * r.cos(), -r.sin() * s, u(bs, lo=-.1, hi=.1)], 1), torch.stack([f * s * r.sin(), r.cos() * s, u(bs, lo=-.1, hi=.1)], 1)], 1)
            x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
            if torch.rand(1) < .4: q = int(torch.randint(24, 60, (1,))); x = F.interpolate(F.interpolate(x, size=q, mode="area"), size=96, mode="bilinear")
            if torch.rand(1) < .5: x = x[:, torch.randperm(3)]
            x = (x * u(bs, 3, 1, 1, lo=.7, hi=1.35) + u(bs, 1, 1, 1, lo=-.1, hi=.1)).clamp(0, 1)
            with torch.autocast("cuda", torch.bfloat16): o = net(x.to(memory_format=torch.channels_last))
            o = o.float(); l = torch.logsumexp(torch.stack([like(o, y) + torch.log(1 - pb - po), like(o, y + np.pi) + torch.log(pb + 1e-6), torch.log(po) - 1.8379]), 0); loss = -(l * w).sum() / w.sum(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()
@torch.inference_mode()
def run(net, X):
    with torch.autocast("cuda", torch.float16): return torch.cat([net(torch.from_numpy(X[i:i + 512]).cuda().permute(0, 3, 1, 2).float() / 255) for i in range(0, len(X), 512)]).float().cpu().numpy()
def readable(m, X, M):
    """Is this player's own number clearly read? Then we are looking at his back."""
    import json; from pitchstate.nets import IdentityNet
    J = json.load(open(f"data/labels/{m}_clip.json")); sh = np.load(f"data/labels/{m}_{J['half']}.npz")["shirt"].astype(int)[np.array(J["label_index"])[M[:, 1].astype(int)]]; net = IdentityNet().cuda().eval(); net.load_state_dict(torch.load("data/id_v1.pt")); o = []
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for i in range(0, len(X), 512): o.append(net(IdentityNet.cut(torch.from_numpy(X[i:i + 512]).cuda().permute(0, 3, 1, 2).float() / 255))[0].float().cpu())
    o = torch.cat(o); t, u_ = o[:, :11].softmax(1).numpy(), o[:, 11:].softmax(1).numpy(); r = np.arange(len(X)); return (t[r, np.where(sh < 10, 10, (sh // 10) % 10)] > .7) & (u_[r, sh % 10] > .7) & (M[:, 2] > 42) & (sh < 100)
def test(net, ms, name):
    for m in ms:
        X, M, sp, a = load(m); r = []
        for lo, hi in ((3, 10), (1.5, 3)): k = np.flatnonzero((sp > lo) & (sp < hi) & (M[:, 8] < .35)); o = run(net, X[k]); er = np.degrees(np.abs(wrap(np.arctan2(o[:, 1], o[:, 0]) - a[k]))); c = np.hypot(*o.T); r.append(f"{lo}-{hi} m/s: within 30 {np.mean(er < 30):.0%}, over 90 {np.mean(er > 90):.0%}, surest three quarters {np.mean(er[c > np.quantile(c, .25)] < 30):.0%}")
        k = np.flatnonzero((sp < 1) & (M[:, 8] < .2)); k = k[readable(m, X[k], M[k])]; o = run(net, X[k]); r.append(f"standing with number showing ({len(k)}): facing away {np.mean(np.degrees(np.abs(np.arctan2(o[:, 1], o[:, 0]))) < 60):.0%}")
        q = np.load(f"data/pose_{m}.npz"); j = (sp[q["k"]] < 1) & (q["c"] > .6); o = run(net, X[q["k"][j]]); er = np.degrees(np.abs(wrap(np.arctan2(o[:, 1], o[:, 0]) - q["a"][j]))); r.append(f"standing, agrees with the pose model within 45: {np.mean(er < 45):.0%}")
        print(name, "unseen", m, *r, sep=" | ", flush=True)
if __name__ == "__main__":
    tr, te, out, E = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3], int(sys.argv[4]); t0 = time.time(); rng = np.random.default_rng(0); parts = []; n = [int(np.load(f"data/crops_{m}.npz")["M"].shape[0]) for m in tr]; X = torch.empty((sum(n), 96, 96, 3), dtype=torch.uint8); at = 0
    for m, c in zip(tr, n):
        x, M, sp, a = load(m); X[at:at + c] = torch.from_numpy(x); ok = M[:, 8] < .35; k = np.flatnonzero(ok & (sp > 1.3) & (sp < 10)); r = sp[k] > 3; parts.append((k + at, a[k], np.where(r, .02, .10), np.where(r, .02, .10), np.where(r, 1.0, .6)))
        if "--movement-only" not in sys.argv:
            q = np.load(f"data/pose_{m}.npz"); num = np.zeros(c, bool); s = np.flatnonzero((sp < 3) & ok)
            for j in np.array_split(s, 8): num[j] = readable(m, x[j], M[j])
            k, pa = q["k"], q["a"]; good = (sp[k] < 3) & (q["c"] > .4) & ~(num[k] & (np.abs(pa) > 1.2)); k, pa = k[good], pa[good]; parts.append((k + at, pa, np.full(len(k), .06), np.full(len(k), .15), np.full(len(k), .6)))
            k = rng.permutation(np.flatnonzero(num & (M[:, 8] < .2)))[:2500]; parts.append((k + at, rng.normal(0, .4, len(k)), np.full(len(k), .001), np.full(len(k), .05), np.full(len(k), .4)))   # somewhere around "away"
        at += c; del x
    cat = [torch.from_numpy(np.concatenate([p[i] for p in parts]).astype(np.int64 if i == 0 else np.float32)) for i in range(5)]
    net = fit(X, *cat, epochs=E); print(f"{len(cat[0])} examples, {time.time() - t0:.0f} s", flush=True); del X; test(net, te, "result"); torch.save(net.state_dict(), out)
