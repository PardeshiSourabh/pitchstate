import os, sys, time, glob, numpy as np, torch, torch.nn.functional as F
from pitchstate.nets import BallNet
torch.manual_seed(0); names, epochs, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3]; cap = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
X, Y = [], []; rng = np.random.default_rng(0); share = {0: cap, 1: cap // 6, 2: int(cap * float(os.environ.get("FALSE_SHARE", .34)))}   # ball, empty pitch, false alarm
for n in names:
    z = np.load(f"data/ball_{n}.npz"); a = np.load(f"data/ball_{n}.npy", mmap_mode="r"); L, kind = z["label"], z["kind"]
    i = np.sort(np.concatenate([rng.permutation(np.flatnonzero(kind == k))[:c] for k, c in share.items()])); has = np.isfinite(L[i, 0])
    X.append(torch.from_numpy(np.ascontiguousarray(a[i])).cuda()); Y.append(torch.tensor(np.c_[np.nan_to_num(L[i, :2] - z["org"][i]), has], dtype=torch.float32).cuda())
X, Y = torch.cat(X), torch.cat(Y); print("examples", len(X), "with ball", int(Y[:, 2].sum()), "GPU GB %.1f" % (X.numel() / 1e9), flush=True)
net = BallNet().cuda().to(memory_format=torch.channels_last); init = os.environ.get('INIT'); LR = float(os.environ.get('LR', 2e-3)); init and net.load_state_dict(torch.load(init)); bs, S = 24, 352; steps = epochs * (len(X) // bs)
opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps); t0 = time.time(); g = torch.arange(S // 2, device="cuda") + .5
for e in range(epochs):
    tot = 0
    for b in torch.randperm(len(X), device="cuda")[: len(X) // bs * bs].split(bs):
        x = X[b].permute(0, 1, 4, 2, 3).flatten(1, 2).float() / 255; y = Y[b].clone(); n = len(b)
        s = torch.empty(n, device="cuda").uniform_(.75, 1.3); fl = torch.where(torch.rand(n, device="cuda") < .5, -1., 1.); H = 224.
        c = torch.where(y[:, 2:] > 0, y[:, :2], torch.full_like(y[:, :2], H)) + torch.empty(n, 2, device="cuda").uniform_(-120, 120); half = S / 2 / s[:, None]
        c = torch.minimum(torch.maximum(c, half), 448 - half)
        th = torch.zeros(n, 2, 3, device="cuda"); th[:, 0, 0] = fl * half[:, 0] / H; th[:, 1, 1] = half[:, 0] / H; th[:, :, 2] = c / H - 1
        x = F.grid_sample(x, F.affine_grid(th, (n, 9, S, S), align_corners=False), align_corners=False)
        p = (y[:, :2] - c) * s[:, None]; p[:, 0] *= fl; p = p + S / 2
        x = x * torch.empty(n, 1, 1, 1, device="cuda").uniform_(.7, 1.35) + torch.empty(n, 3, 1, 1, device="cuda").uniform_(-.08, .08).repeat(1, 3, 1, 1)
        if torch.rand(1) < .5: x = torch.cat([x[:, 6:9], x[:, 3:6], x[:, :3]], 1)
        x = x + .02 * torch.randn_like(x); q = p / 2; vis = (y[:, 2] > 0) & (p > 4).all(1) & (p < S - 4).all(1)
        G = torch.exp(-((g[None, None] - q[:, 0, None, None]) ** 2 + (g[None, :, None] - q[:, 1, None, None]) ** 2) / (2 * 1.3**2)) * vis[:, None, None]
        with torch.autocast("cuda", torch.bfloat16): o = net(x.to(memory_format=torch.channels_last))
        o = o.float(); lp = F.logsigmoid(o[:, 0]); ln = F.logsigmoid(-o[:, 0]); pr = o[:, 0].sigmoid()
        pk = (G >= G.flatten(1).amax(1)[:, None, None] - 1e-6) & (G > .5)
        hl = -(pk * (1 - pr) ** 2 * lp + ~pk * (1 - G) ** 4 * pr**2 * ln).sum() / max(vis.sum(), 1)
        near = G > .3; dx, dy = q[:, 0, None, None] - g[None, None], q[:, 1, None, None] - g[None, :, None]
        ol = ((o[:, 1] - dx).abs() + (o[:, 2] - dy).abs())[near].mean() if near.any() else 0
        loss = hl + .3 * ol; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step(); tot += loss.item()
    if e % max(1, epochs // 5) == 0 or e == epochs - 1: print("epoch", e, "loss %.3f" % (tot / (len(X) // bs)), "%.0f s" % (time.time() - t0), flush=True)
torch.save(net.state_dict(), out)
