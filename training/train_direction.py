"""Learn body direction from players on the move, who face where they run. Test on matches not trained on."""
import sys, time, numpy as np, torch, torch.nn.functional as F
from pitchstate.nets import DirectionNet
torch.manual_seed(0); tr, te, out, E = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3], int(sys.argv[4])
wrap = lambda a: np.angle(np.exp(1j * a))
def load(m):
    z = np.load(f"data/crops_{m}.npz"); M = z["M"]; sp = np.hypot(M[:, 5], M[:, 6]); return z["X"], M, sp, wrap(np.arctan2(M[:, 6], M[:, 5]) - M[:, 7])
def pick(M, sp, lo): return np.flatnonzero((sp > lo) & (sp < 10) & (M[:, 8] < .35))
Xs, As = [], []
for m in tr: X, M, sp, a = load(m); k = pick(M, sp, 3.0); Xs.append(torch.from_numpy(X[k])); As.append(torch.tensor(a[k], dtype=torch.float32))
X, A = torch.cat(Xs).cuda(), torch.cat(As).cuda(); n = len(X); bs = 128; net = DirectionNet(True).cuda().to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(net.parameters(), 8e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-4, total_steps=E * (n // bs)); t0 = time.time(); u = lambda *s, lo=0., hi=1.: torch.empty(*s, device="cuda").uniform_(lo, hi)
for e in range(E):
    net.train()
    for b in torch.randperm(n, device="cuda")[: n // bs * bs].split(bs):
        x = X[b].permute(0, 3, 1, 2).float() / 255; y = A[b].clone(); f = torch.where(u(bs) < .5, -1., 1.); y = y * f
        s = u(bs, lo=.8, hi=1.2); r = u(bs, lo=-.15, hi=.15); th = torch.stack([torch.stack([f * s * r.cos(), -r.sin() * s, u(bs, lo=-.1, hi=.1)], 1), torch.stack([f * s * r.sin(), r.cos() * s, u(bs, lo=-.1, hi=.1)], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
        if torch.rand(1) < .4: q = int(torch.randint(24, 60, (1,))); x = F.interpolate(F.interpolate(x, size=q, mode="area"), size=96, mode="bilinear")
        if torch.rand(1) < .5: x = x[:, torch.randperm(3)]            # other kit colours
        x = (x * u(bs, 3, 1, 1, lo=.7, hi=1.35) + u(bs, 1, 1, 1, lo=-.1, hi=.1)).clamp(0, 1)
        with torch.autocast("cuda", torch.bfloat16): o = net(x.to(memory_format=torch.channels_last))
        o = o.float(); k = o.norm(dim=1) + 1e-4; like = o[:, 0] * y.cos() + o[:, 1] * y.sin() - torch.log(torch.special.i0e(k)) - k - 1.8379
        loss = -torch.logaddexp(like + np.log(.97), torch.tensor(np.log(.03) - 1.8379, device="cuda")).mean()   # 3% may run backwards
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
torch.save(net.state_dict(), out); print(f"trained on {n} crops from {tr} in {time.time()-t0:.0f} s"); net.eval()
for m in te:
    Xt, M, sp, a = load(m); k = pick(M, sp, 3.0)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16): o = torch.cat([net(torch.from_numpy(Xt[k[i:i + 512]]).cuda().permute(0, 3, 1, 2).float() / 255) for i in range(0, len(k), 512)]).float().cpu().numpy()
    er = np.degrees(np.abs(wrap(np.arctan2(o[:, 1], o[:, 0]) - a[k]))); c = np.hypot(*o.T); h = M[k, 2]
    print(f"  unseen {m}: n {len(k)} median {np.median(er):.0f} deg, within 30 {np.mean(er < 30):.0%}, over 90 {np.mean(er > 90):.1%} | by height", {f"{lo}-{hi}": f"{np.mean(er[(h >= lo) & (h < hi)] < 30):.0%}" for lo, hi in ((0, 40), (40, 50), (50, 65), (65, 200))})
    q = np.quantile(c, [0, .25, .5, .75, 1]); print("   sureness quarter, low to high: within 30", [f"{np.mean(er[(c >= q[i]) & (c <= q[i + 1])] < 30):.0%}" for i in range(4)], "length", q.round(1))
