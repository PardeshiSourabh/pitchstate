import sys, json, time, numpy as np, torch, torch.nn.functional as F
from pitchstate.nets import DirectionNet, IdentityNet, number_logp
from PIL import Image, ImageDraw, ImageFont
torch.manual_seed(0); tr, te, out, E = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3], int(sys.argv[4])
def load(m):
    z = np.load(f"data/crops_{m}.npz"); M = z["M"]; J = json.load(open(f"data/labels/{m}_clip.json")); q = np.load(f"data/labels/{m}_{J['half']}.npz"); li = np.array(J["label_index"]); j = li[M[:, 1].astype(int)]
    k = np.flatnonzero(M[:, 8] < .2); return z["X"][k], M[k], j[k], q["shirt"].astype(int), q["team"].astype(int)
Xs, N, I, T, base = [], [], [], [], 0
for a, m in enumerate(tr): X, M, j, sh, tm = load(m); Xs.append(torch.from_numpy(X)); N.append(sh[j]); I.append(j + base); T.append(tm[j] + 2 * a); base += len(sh)
X = torch.cat(Xs).cuda(); N, I, T = (torch.tensor(np.concatenate(v)).cuda() for v in (N, I, T)); ids = [torch.nonzero(I == i)[:, 0] for i in range(base)]; ids = [i for i in ids if len(i) > 50]; team_of = torch.tensor([int(T[i[0]]) for i in ids]); print("crops", len(X), "players", len(ids), flush=True)
nteam = int(T.max()) + 1; net = IdentityNet(True).cuda().to(memory_format=torch.channels_last); opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=E); t0 = time.time(); u = lambda *s, lo=0., hi=1.: torch.empty(*s, device="cuda").uniform_(lo, hi)
def backs(X, limit=40):
    """Which crops show a player from behind, where the number is."""
    d = DirectionNet().cuda().eval(); d.load_state_dict(torch.load("data/dir_v2.pt"))
    with torch.inference_mode(), torch.autocast("cuda", torch.float16): o = torch.cat([d(X[i:i + 1024].cuda().permute(0, 3, 1, 2).float() / 255) for i in range(0, len(X), 1024)]).float()
    return (torch.rad2deg(torch.atan2(o[:, 1], o[:, 0]).abs()) < limit) & (o.norm(dim=1) > 7), torch.atan2(o[:, 1], o[:, 0])
def atlas():
    """0-99 in many bold styles, as 40 px masks."""
    D = "/usr/share/fonts/truetype/"; out = []; fs = [("dejavu/DejaVuSans-Bold.ttf", None), ("dejavu/DejaVuSansCondensed-Bold.ttf", None), ("dejavu/DejaVuSansMono-Bold.ttf", None), ("ubuntu/Ubuntu[wdth,wght].ttf", [100, 800]), ("ubuntu/Ubuntu[wdth,wght].ttf", [75, 700]), ("ubuntu/UbuntuSans[wdth,wght].ttf", [100, 800]), ("ubuntu/UbuntuSans[wdth,wght].ttf", [75, 800]), ("dejavu/DejaVuSerif-Bold.ttf", None)]
    for f, ax in fs:
        for st in (0, 2):
            ft = ImageFont.truetype(D + f, 34)
            if ax:
                try: ft.set_variation_by_axes(ax)
                except Exception: ft.set_variation_by_axes(ax[::-1])
            for n in range(100):
                im = Image.new("L", (64, 40)); dr = ImageDraw.Draw(im); b = dr.textbbox((0, 0), str(n), font=ft, stroke_width=st); dr.text((32 - (b[0] + b[2]) / 2, 20 - (b[1] + b[3]) / 2), str(n), font=ft, fill=255, stroke_width=st, stroke_fill=255); a = np.array(im); r = np.flatnonzero(a.max(1)); c = np.flatnonzero(a.max(0)); a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; pad = np.zeros((48, 72), np.uint8); im = np.array(Image.fromarray(a).resize((max(1, int(a.shape[1] * 40 / a.shape[0])), 40))); w = min(im.shape[1], 68); pad[4:44, 36 - w // 2:36 - w // 2 + w] = im[:, :w]; out.append(pad)
    return torch.from_numpy(np.stack(out)).cuda().float().div(255).view(-1, 100, 1, 48, 72)
def draw(x, ang, n, A):
    """Paint number n over the shirt number that is there."""
    k = len(x); h = u(k, lo=10, hi=16); cx = 48 + 9 * torch.sin(ang) + u(k, lo=-2.5, hi=2.5); cy = u(k, lo=26, hi=34); wd = u(k, lo=.7, hi=1.15) * torch.cos(ang).clamp(min=.6); g = torch.arange(96, device="cuda").float() + .5; G = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1)[None].expand(k, -1, -1, -1); r = u(k, lo=-.15, hi=.15); dx, dy = G[..., 0] - cx[:, None, None], G[..., 1] - cy[:, None, None]; c, s = r.cos()[:, None, None], r.sin()[:, None, None]; X_, Y_ = c * dx + s * dy, -s * dx + c * dy
    q = torch.stack([X_ / (h * 36 / 40 * wd)[:, None, None], Y_ / (h * 24 / 40)[:, None, None]], -1); a = F.grid_sample(A[torch.randint(len(A), (k,)), n.cpu()], q, align_corners=False); patch = torch.exp(-((X_ / 11) ** 4 + (Y_ / 10) ** 4))[:, None]
    box = (torch.abs(X_) < 9) & (torch.abs(Y_) < 10); base = torch.stack([(x[:, i] * box).flatten(1).sum(1) / box.flatten(1).sum(1) for i in range(3)], 1)[:, :, None, None]; soft = F.avg_pool2d(x, 9, 1, 4); fill = .5 * base + .5 * soft; pal = torch.tensor([[1, 1, 1], [.95, .95, .9], [.08, .08, .1], [.35, .12, .1], [.1, .1, .5], [.1, .8, .95], [.5, .3, .2]], device="cuda"); lum = base.mean(1).view(-1); col = pal[torch.randint(len(pal), (k,))]
    flip = (col.mean(1) - lum).abs() < .25; col = torch.where(flip[:, None], torch.where(lum[:, None] > .5, torch.full_like(col, .1), torch.full_like(col, .97)), col); y = x * (1 - patch) + fill * patch; al = a * u(k, 1, 1, 1, lo=.65, hi=1); return y * (1 - al) + col[:, :, None, None] * al
def aug(x):
    n = len(x); s = u(n, lo=.85, hi=1.15); r = u(n, lo=-.12, hi=.12); th = torch.stack([torch.stack([s * r.cos(), -r.sin() * s, u(n, lo=-.08, hi=.08)], 1), torch.stack([s * r.sin(), r.cos() * s, u(n, lo=-.08, hi=.08)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False); x = IdentityNet.cut(x)
    if torch.rand(1) < .3: x = F.interpolate(F.interpolate(x, size=int(torch.randint(36, 80, (1,))), mode="area"), size=112, mode="bilinear")
    return (x * u(n, 3, 1, 1, lo=.75, hi=1.3) + u(n, 1, 1, 1, lo=-.1, hi=.1)).clamp(0, 1)
B_, ANG = backs(X); A = atlas(); bk = torch.nonzero(B_)[:, 0]; print('seen from behind', len(bk), flush=True)
for step in range(E):
    net.train(); g = torch.randperm(nteam)[:3]; pick = [i for t in g for i in torch.nonzero(team_of == t)[:, 0].tolist()][:33]; b = torch.cat([ids[i][torch.randint(len(ids[i]), (6,), device="cuda")] for i in pick])
    r1, r2 = bk[torch.randint(len(bk), (64,), device="cuda")], bk[torch.randint(len(bk), (128,), device="cuda")]; nb = len(b); fake = torch.randint(0, 100, (128,), device="cuda"); fake = torch.where(torch.rand(128, device="cuda") < .2, fake % 10, fake)
    x = torch.cat([X[b], X[r1], X[r2]]).permute(0, 3, 1, 2).float() / 255; x[nb + 64:] = draw(x[nb + 64:], ANG[r2], fake, A); x = aug(x)
    if torch.rand(1) < .4: x = x[:, torch.randperm(3)]
    with torch.autocast("cuda", torch.bfloat16): o, e = net(x.to(memory_format=torch.channels_last))
    o = o.float()[nb:]; e = e[:nb]; n = torch.cat([N[r1], fake]); ln = F.cross_entropy(o[:, :11], torch.where(n < 10, 10, torch.where(n > 99, -100, n // 10)), label_smoothing=.05) + F.cross_entropy(o[:, 11:], n % 10, label_smoothing=.05)
    s = e @ e.T / .1; same = I[b][:, None] == I[b][None]; team = T[b][:, None] == T[b][None]; eye = torch.eye(len(b), dtype=bool, device="cuda"); s = s.masked_fill(eye | ~team, -1e4); lp = s.log_softmax(1); lc = -(lp * (same & ~eye)).sum(1) / (same & ~eye).sum(1).clamp(min=1); loss = ln + lc.mean()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if step % 500 == 0 or step == E - 1: print(step, f"number {ln.item():.2f} looks {lc.mean().item():.2f} {time.time()-t0:.0f} s", flush=True)
torch.save(net.state_dict(), out); net.eval()
for m in te:
    X1, M, j, sh, tm = load(m); bb, _ = backs(torch.from_numpy(X1)); bb = bb.cpu().numpy()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        o = [net(IdentityNet.cut(torch.from_numpy(X1[i:i + 512]).cuda().permute(0, 3, 1, 2).float() / 255)) for i in range(0, len(X1), 512)]; lp = torch.cat([number_logp(a, sh) for a, _ in o]).float().cpu().numpy(); e = torch.cat([b for _, b in o]).float().cpu().numpy()
    f = M[:, 0]; mate = tm[j][:, None] == tm[None]; norm = lambda a: a - np.log(np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)) - a.max(1, keepdims=True); lp = norm(np.where(mate, lp, -1e4)); h = M[:, 2]; ok = lp.argmax(1) == j
    r = {"one view from behind": f"{ok[bb].mean():.0%}", "by height": {f"{a}-{b}": f"{ok[bb & (h >= a) & (h < b)].mean():.0%}" for a, b in ((0, 40), (40, 50), (50, 65), (65, 200))}, "10 views in a row": f"{np.mean([lp[k[i:i + 10]].sum(0).argmax() == q for q in np.unique(j) for k in [np.flatnonzero(bb & (j == q))] for i in range(0, max(len(k) - 9, 0), 10)]):.0%}"}
    gal = f < 750; C = np.stack([np.stack([e[gal & (j == i) & (bb == v)].mean(0) if (gal & (j == i) & (bb == v)).sum() > 5 else np.zeros(e.shape[1]) for v in (False, True)]) for i in range(len(sh))]); sim = np.einsum("nd,ned->ne", e, C[:, bb.astype(int)].transpose(1, 0, 2)) / .1; has = np.abs(C).sum(2)[:, bb.astype(int)].T > 0; sim = np.where(mate & has, sim, -1e4); t = ~gal; r["looks"] = f"{np.mean(sim[t].argmax(1) == j[t]):.0%}"
    print(m, "right among teammates:", r, flush=True)
