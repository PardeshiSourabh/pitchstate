import sys, glob, json, time, numpy as np, torch, torch.nn.functional as F
from pitchstate.predict import PLAYS, PlayNet
from pitchstate.features import BASE, SPACE, BODY, NAMES, mirror
TR, VA, TE = (118575, 118576, 118577, 118578, 128058, 117092), (117093, 132877), (128057, 132831)          # learn from, tune on, and the two test matches
SETS = {"positions": BASE, "positions+pressure+options": BASE + SPACE, "everything": BASE + SPACE + BODY}
def allowed(files, tests=False):
    """Leaves out the two test matches unless they are asked for."""
    return [f for f in files if tests or not any(str(m) in f.split("/")[-1] for m in TE)]
def load(files, tests=False):
    Z = [np.load(f) for f in allowed(files, tests)]; X, G, who, q, mh = (np.concatenate([z[k] for z in Z]) for k in ("X", "G", "who", "q", "mh")); rec = np.array([np.flatnonzero(w == r)[0] if r >= 0 and (w == r).any() else -1 for w, r in zip(who, q[:, 3])])
    return dict(X=torch.tensor(X, dtype=torch.float32).cuda(), g=torch.tensor(G).cuda(), y=torch.tensor(q[:, 2]).long().cuda(), to=torch.tensor(rec).long().cuda(), quick=torch.tensor(q[:, 4]).float().cuda(), has=torch.tensor(q[:, 5] > 0).float().cuda(), kind=q[:, 5], m=mh[:, 0], h=mh[:, 1], spell=q[:, 6], frame=q[:, 0], q=q)
def sub(D, i): i = np.flatnonzero(i) if i.dtype == bool else i; t = torch.as_tensor(i).cuda(); return {k: v[t] if torch.is_tensor(v) else v[i] for k, v in D.items()}
def train(D, feats, epochs=14, seed=0, net=None, lr=1.2e-3, bs=256):
    torch.manual_seed(seed); net = net or PlayNet([NAMES.index(f) for f in feats]).cuda(); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05); n = len(D["y"]); S = epochs * (n // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=S + 1); w = torch.ones(len(PLAYS), device="cuda"); net.train()
    for _ in range(epochs):
        for b in torch.randperm(n, device="cuda")[: n // bs * bs].split(bs):
            X, g = D["X"][b], D["g"][b]
            if torch.rand(1) < .5: X, g = mirror(X, g)
            a, to, qk = net(X, g, D["has"][b]); t = D["to"][b]; ok = t >= 0; ps = D["y"][b] < 4; loss = F.cross_entropy(a, D["y"][b], w, label_smoothing=.03) + (F.cross_entropy(to[ok], t[ok]) * .7 if ok.any() else 0) + .3 * F.binary_cross_entropy_with_logits(qk[ps], D["quick"][b][ps])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    return net.eval()
@torch.inference_mode()
def predict(nets, D):
    P, T = 0, 0
    for net in nets:
        o = [net(D["X"][i:i + 2048], D["g"][i:i + 2048], D["has"][i:i + 2048]) for i in range(0, len(D["y"]), 2048)]; P = P + torch.cat([a.softmax(1) for a, _, _ in o]); T = T + torch.cat([t.softmax(1) for _, t, _ in o])
    return P / len(nets), T / len(nets)
def baselines(D):
    """Nearest teammate with an open lane, and the most common play for each part of the pitch."""
    X = D["X"]; o, d, mt = X[..., NAMES.index("open")], X[..., NAMES.index("dist")], (X[..., 9] > .5) & (X[..., 11] < .5); c = torch.where(mt & (o > .5), d, torch.where(mt, d + 5, torch.full_like(d, 99.0))); return (-c).softmax(1)
def report(name, D, P, T, kinds=(0, 1, 2)):
    y, t = D["y"], D["to"]; ll = -torch.log(P[torch.arange(len(y)), y] + 1e-6); ok = t >= 0; k = torch.as_tensor(np.isin(D["kind"], kinds)).cuda(); top = P.argmax(1) == y; r1 = (T.argmax(1) == t)[ok & k].float().mean(); r3 = (T.topk(3, 1).indices == t[:, None]).any(1)[ok & k].float().mean(); print(f"  {name}: play right {top[k].float().mean():.1%}, log loss {ll[k].mean():.3f} | receiver right {r1:.1%}, in top three {r3:.1%}", flush=True); return ll
if __name__ == "__main__":
    D = load(sorted(glob.glob("data/pd_labels_*.npz"))); tr, va = sub(D, np.isin(D["m"], TR)), sub(D, np.isin(D["m"], VA)); print("train", len(tr["y"]), "tune", len(va["y"])); t0 = time.time()
    f = torch.bincount(tr["y"], minlength=7).float(); f /= f.sum(); P0 = f[None].expand(len(va["y"]), -1); b = baselines(va); T0 = b; report("always the most common play, nearest open teammate", va, P0, T0)
    for s, fe in SETS.items():
        if s == "everything": continue
        nets = [train(tr, fe, seed=i) for i in range(2)]; P, T = predict(nets, va); report(s, va, P, T); [report(f"    {n}", va, P, T, (k,)) for k, n in enumerate(("1 s before he gets it", "as it arrives", "while he keeps it"))]
    print(round(time.time() - t0), "s")
