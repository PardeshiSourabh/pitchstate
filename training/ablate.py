"""Do the new fields improve the next-play prediction? Every match is predicted by models that never saw it.

Four versions, the same network and the same training questions, differing only in what they are told:
  labelled positions | video positions and speed | + pressure and options | + body direction
Training: all labelled questions from the other matches (body direction unknown there), then the video questions from
the other matches. Differences are tested on the same questions, resampling whole minutes of play.
Usage: ablate.py run | final      (final trains the shipped model on everything except the two test matches)
"""
import os, sys, glob, json, time, copy
import numpy as np, torch
from pitchstate.features import BASE, BODY, NAMES, SPACE
from pitchstate.predict import PLAYS, save
from training.train_play import TE, VA, baselines, load, predict, sub, train
S2 = BASE + SPACE; S3 = S2 + BODY; SEEDS = int(os.environ.get('SEEDS', 3)); ONLY = [int(x) for x in os.environ.get('ONLY', '').split(',') if x]
def files(kind): return sorted(glob.glob(f"data/pd_{kind}_*.npz"))
def uniq(D):
    """A clip and a recorded half can hold the same question; keep one."""
    k = np.c_[D["m"], D["h"], D["frame"], D["q"][:, 1], D["kind"]]; _, i = np.unique(k, axis=0, return_index=True); return sub(D, np.sort(i))
def cat(a, b): return {k: torch.cat([a[k], b[k]]) if torch.is_tensor(a[k]) else np.concatenate([a[k], b[k]]) for k in a}
def score(D, P, T):
    y, t = D["y"], D["to"]; ok = (t >= 0) & torch.as_tensor(D["kind"] < 3).cuda(); n = torch.arange(len(y)); nan = torch.full((len(y),), float("nan"), device="cuda"); f = lambda v: torch.where(ok, v.float(), nan)
    return {k: v.float().cpu().numpy() for k, v in dict(play=(P.argmax(1) == y), logloss=-torch.log(P[n, y] + 1e-6), receiver=f(T.argmax(1) == t), top3=f((T.topk(3, 1).indices == t[:, None]).any(1)), recv_logloss=f(-torch.log(T[n, t.clamp(min=0)] + 1e-6))).items()}
def diff(a, b, D, key, rng):
    """Mean of b minus a with a 95% range, resampling minutes."""
    d = b[key] - a[key]; ok = np.isfinite(d); g = D["m"].astype(np.int64) * 1000 + D["h"] * 100 + D["frame"] // 1500; u, gi = np.unique(g[ok], return_inverse=True); s, n = np.bincount(gi, d[ok]), np.bincount(gi); r = rng.integers(0, len(u), (4000, len(u))); b = s[r].sum(1) / n[r].sum(1); return float(d[ok].mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
if __name__ == "__main__":
    t0 = time.time(); L = load(files("labels")); V = uniq(load(files("video"))); F = uniq(load(files("labelsface"))); print("questions: labelled", len(L["y"]), "| video", len(V["y"]), {int(m): int((V["m"] == m).sum()) for m in np.unique(V["m"])})
    if sys.argv[1] == "final":
        no = lambda D: ~np.isin(D["m"], TE); use = BASE; nets = []               # the comparison found no gain from the other fields, so the simplest model ships
        for s in range(4): n = train(sub(L, no(L)), use, seed=s); nets.append(train(cat(sub(V, no(V)), sub(F, no(F))), use, epochs=5, seed=s, net=n, lr=3e-4))
        save(nets, "weights/play.pt"); te = ~no(V); D = sub(V, te); r = score(D, *predict(nets, D)); print("shipped model, two unseen matches:", {k: round(float(np.nanmean(v)), 3) for k, v in r.items()}); sys.exit()
    R = {k: [] for k in ("nearest open teammate", "video: positions and speed", "video: + pressure and options", "video: + body direction", "labels: positions and speed", "labels: + pressure and options", "labels: + body direction")}; order = []
    for m in ONLY or np.unique(V["m"]):
        tr, iv, jf = sub(L, L["m"] != m), V["m"] == m, F["m"] == m; te, tf = sub(V, iv), sub(F, jf); order.append(np.flatnonzero(iv)); X = {k: [] for k in R}
        for s in range(SEEDS):
            for fe, nm in ((BASE, "positions and speed"), (S2, "+ pressure and options"), (S3, "+ body direction")):
                base = train(tr, fe, epochs=10, seed=s); n = train(cat(sub(V, ~iv), sub(F, ~jf)), fe, epochs=5, seed=s, net=copy.deepcopy(base), lr=3e-4); X["video: " + nm].append(n); X["labels: " + nm].append(n)
        for k in R:
            D = tf if k.startswith("labels") else te
            if k == "nearest open teammate": f = torch.bincount(tr["y"], minlength=len(PLAYS)).float(); P, T = (f / f.sum())[None].expand(len(D["y"]), -1), baselines(D)
            else: P, T = predict(X[k], D)
            R[k].append(score(D, P, T))
        print(int(m), "done", round(time.time() - t0), "s", flush=True)
    R = {k: {q: np.concatenate([r[q] for r in v]) for q in v[0]} for k, v in R.items()}; D = sub(V, np.concatenate(order)); rng = np.random.default_rng(0); out = dict(questions=len(D["y"]), scores={}, tests={})
    for part, w in (("all matches", np.ones(len(D["y"]), bool)), ("two test matches", np.isin(D["m"], TE))):
        print(part, int(w.sum()))
        for k, r in R.items():
            if k.startswith("labels") and len(r["play"]) != len(w): continue
            v = {q: float(np.nanmean(x[w])) for q, x in r.items()}; out["scores"][f"{part} | {k}"] = v; print(f"   {k}: play right {v['play']:.1%}, log loss {v['logloss']:.3f}, receiver right {v['receiver']:.1%}, in top three {v['top3']:.1%}")
    for a, b in (("nearest open teammate", "video: positions and speed"), ("video: positions and speed", "video: + pressure and options"), ("video: + pressure and options", "video: + body direction"), ("video: positions and speed", "video: + body direction"), ("video: + body direction", "labels: + body direction")):
        for q in ("play", "logloss", "receiver", "recv_logloss"):
            if len(R[a][q]) != len(R[b][q]): continue
            d = diff(R[a], R[b], D, q, rng); out["tests"][f"{a} -> {b} | {q}"] = d; sign = "" if d[1] <= 0 <= d[2] else "  <- clear"; print(f"   {a} -> {b}, {q}: {d[0]:+.4f} (95% range {d[1]:+.4f} to {d[2]:+.4f}){sign}")
    ONLY or json.dump(out, open("data/ablation.json", "w"), indent=1); print(round(time.time() - t0), "s")
