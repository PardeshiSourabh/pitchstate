"""Do the new fields improve the next-play prediction? Every match is predicted by models that never saw it.

Four versions, the same network and the same training questions, differing only in what they are told:
  labelled positions | video positions and speed | + pressure and options | + body direction
Training: all labelled questions from the other matches (body direction unknown there), then the video questions from
the other matches. Differences are tested on the same questions; whole matches are the unit, see eval/ranges.py.
One number decides, `whole`: the surprise at the play and the receiver together. Among several, one often looks clear by chance.
The two test matches are never read, neither to learn from nor to judge, unless `final test` asks for them.
Usage: ablate.py run | final | final test      (SEEDS: networks averaged for each match, AT_ONCE: matches worked on at the same time)
"""
import os, sys, glob, json, time
from functools import cache
from multiprocessing import get_context
import numpy as np, torch
from pitchstate.features import BASE, BODY, NAMES, SPACE
from pitchstate.predict import PLAYS, save
from training.train_play import TE, baselines, load, predict, sub, train
from eval.ranges import gain
S2 = BASE + SPACE; S3 = S2 + BODY; SEEDS = int(os.environ.get('SEEDS', 3)); ONLY = [int(x) for x in os.environ.get('ONLY', '').split(',') if x]
def files(kind): return sorted(glob.glob(f"data/pd_{kind}_*.npz"))
def uniq(D):
    """A clip and a recorded half can hold the same question; keep one."""
    k = np.c_[D["m"], D["h"], D["frame"], D["q"][:, 1], D["kind"]]; _, i = np.unique(k, axis=0, return_index=True); return sub(D, np.sort(i))
def cat(a, b): return {k: torch.cat([a[k], b[k]]) if torch.is_tensor(a[k]) else np.concatenate([a[k], b[k]]) for k in a}
def teach(labelled, film, feats, seed):
    """The one recipe, for the networks that ship and for every one they are measured by: ten rounds on labelled questions, then five on film."""
    return train(film, feats, epochs=5, seed=seed, net=train(labelled, feats, epochs=10, seed=seed), lr=3e-4)
def score(D, P, T, seen):
    """seen: the questions whose receiver counts, the same ones for every row, or labels would be asked about people the video could not place."""
    y, t = D["y"], D["to"]; ok = (t >= 0) & torch.as_tensor(D["kind"] < 3).cuda() & seen; n = torch.arange(len(y)); nan = torch.full((len(y),), float("nan"), device="cuda"); f = lambda v: torch.where(ok, v.float(), nan)
    return {k: v.float().cpu().numpy() for k, v in dict(play=(P.argmax(1) == y), logloss=-torch.log(P[n, y] + 1e-6), receiver=f(T.argmax(1) == t), top3=f((T.topk(3, 1).indices == t[:, None]).any(1)), recv_logloss=f(-torch.log(T[n, t.clamp(min=0)] + 1e-6)), whole=-torch.log(P[n, y] + 1e-6) + torch.where(ok, -torch.log(T[n, t.clamp(min=0)] + 1e-6), 0.0)).items()}
def diff(a, b, D, key):
    """Mean of b minus a, its 95% range, and in how many matches it is above zero."""
    d = b[key] - a[key]; ok = np.isfinite(d); return gain(d[ok], D["m"][ok])
@cache
def data(): return load(files("labels")), uniq(load(files("video"))), uniq(load(files("labelsface")))
def one(a):
    """The n-th match, judged by networks that never saw it. Every match has random starts of its own, or one lucky start would count in all of them."""
    n, m = a; t0 = time.time(); L, V, F = data(); tr, iv, jf = sub(L, L["m"] != m), V["m"] == m, F["m"] == m; te, tf, film = sub(V, iv), sub(F, jf), cat(sub(V, ~iv), sub(F, ~jf)); f = torch.bincount(tr["y"], minlength=len(PLAYS)).float(); assert np.array_equal(te["q"], tf["q"]); seen = (te["to"] >= 0) & (tf["to"] >= 0); R = {"nearest open teammate": score(te, (f / f.sum())[None].expand(len(te["y"]), -1), baselines(te), seen)}
    for fe, nm in ((BASE, "positions and speed"), (S2, "+ pressure and options"), (S3, "+ body direction")):
        nets = [teach(tr, film, fe, s) for s in range(10 * n, 10 * n + SEEDS)]
        for on, D in (("video", te), ("labels", tf)): R[f"{on}: {nm}"] = score(D, *predict(nets, D), seen)
    print(int(m), "done", round(time.time() - t0), "s", flush=True); return R
if __name__ == "__main__":
    t0 = time.time(); L, V, F = data(); print("questions: labelled", len(L["y"]), "| video", len(V["y"]), {int(m): int((V["m"] == m).sum()) for m in np.unique(V["m"])})
    if sys.argv[1] == "final":
        nets = [teach(L, cat(V, F), BASE, s) for s in range(4)]; save(nets, "weights/play.pt")               # the comparison found no gain from the other fields, so the simplest model ships
        if sys.argv[2:] == ["test"]: D = uniq(load(files("video"), tests=True)); D = sub(D, np.isin(D["m"], TE)); r = score(D, *predict(nets, D), D["to"] >= 0); print("shipped model, the two test matches:", {k: round(float(np.nanmean(v)), 3) for k, v in r.items()})
        sys.exit()
    todo = [(n, m) for n, m in enumerate(np.unique(V["m"]), 1) if not ONLY or m in ONLY]
    with get_context("spawn").Pool(min(len(todo), int(os.environ.get("AT_ONCE", 4)))) as p: R = p.map(one, todo, chunksize=1)              # 1.3 GB of memory each
    R = {k: {q: np.concatenate([r[k][q] for r in R]) for q in R[0][k]} for k in R[0]}; D = sub(V, np.concatenate([np.flatnonzero(V["m"] == m) for _, m in todo])); out = dict(questions=len(D["y"]), receivers=int(np.isfinite(R["video: positions and speed"]["receiver"]).sum()), scores={}, tests={})
    for part, w in (("all matches", np.ones(len(D["y"]), bool)),):
        print(part, int(w.sum()), "questions,", out["receivers"], "of them with a receiver whom video and labels both place")
        for k, r in R.items():
            if k.startswith("labels") and len(r["play"]) != len(w): continue
            v = {q: float(np.nanmean(x[w])) for q, x in r.items()}; out["scores"][f"{part} | {k}"] = v; print(f"   {k}: play right {v['play']:.1%}, log loss {v['logloss']:.3f}, receiver right {v['receiver']:.1%}, in top three {v['top3']:.1%}")
    for a, b in (("nearest open teammate", "video: positions and speed"), ("video: positions and speed", "video: + pressure and options"), ("video: + pressure and options", "video: + body direction"), ("video: positions and speed", "video: + body direction"), ("video: + body direction", "labels: + body direction")):
        for q in ("play", "logloss", "receiver", "recv_logloss", "whole"):
            if len(R[a][q]) != len(R[b][q]): continue
            d = diff(R[a], R[b], D, q); out["tests"][f"{a} -> {b} | {q}"] = d; sign = "" if d[1] <= 0 <= d[2] else "  <- clear"; print(f"   {a} -> {b}, {q}: {d[0]:+.4f} (95% range {d[1]:+.4f} to {d[2]:+.4f}, above zero in {d[3]} matches){sign}")
    ONLY or json.dump(out, open("data/ablation.json", "w"), indent=1); print(round(time.time() - t0), "s")
