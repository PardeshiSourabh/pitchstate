"""Make every confidence mean what it says. Fitted on the two tuning matches (events: on the training matches),
then checked on the two test matches with `check`. Writes pitchstate/calibration.json."""
import sys, json, glob, numpy as np
from multiprocessing import Pool
from pathlib import Path
OUT = Path("pitchstate/calibration.json")
def isotonic(x, y, bins=12):
    """Monotone table of chance against x, from equal-sized groups."""
    o = np.argsort(x); g = np.array_split(o, bins); X = [float(np.mean(x[i])) for i in g]; Y = [[float(np.sum(y[i])), len(i)] for i in g]; st = []
    for a, b in zip(X, Y):
        st.append([[a], *b])
        while len(st) > 1 and st[-2][1] / st[-2][2] > st[-1][1] / st[-1][2]: q = st.pop(); st[-1] = [st[-1][0] + q[0], st[-1][1] + q[1], st[-1][2] + q[2]]
    return [[round(a, 4), round((s + .5) / (n + 1), 4)] for xs, s, n in st for a in ([xs[0], xs[-1]] if len(xs) > 1 else xs)]
def sample(a):
    """One match through the engine: (confidence input, was it right) pairs for each kind of value."""
    m, what = a; from eval.events import KINDS, match, play; from eval.tracking import truth
    G, L, E, S = play(m, what); J = np.array([p["j"] for p in L]); T = G["boxes"] if G["boxes"] is not None else G["fix"]; r = {k: [] for k in ("position", "position_unseen", "identity", "facing", "facing_walk", "ball_measured", "ball_estimated")}
    for s in S[::2]:
        f = int(round(s["tick"] * 2.5))
        if f >= len(T): break
        t = T[f]; d = np.linalg.norm(s["P"][:, None] - t[None], axis=2); d = np.where(np.isfinite(d), d, 99); near = d.min(1); own = d[np.arange(len(J[s["id"]])), J[s["id"]]]
        for i in range(len(near)):
            if s["seen"][i]: r["position"].append((s["std"][i], near[i] < 1))
            elif s["miss"][i] <= 30: r["position_unseen"].append((s["miss"][i], near[i] < 1))
            if near[i] < 1.5: r["identity"].append((s["name_sure"][i], own[i] < 1.5))
            v = np.hypot(*s["V"][i])
            if v > 1.8 and s["seen"][i]: e = np.abs(np.angle(np.exp(1j * (s["ang"][i] - np.arctan2(s["V"][i][1], s["V"][i][0]))))) < np.pi / 6; r["facing" if v > 3 else "facing_walk"].append((s["face_raw"][i], e))
    by = {s["tick"]: s for s in S}
    for e in G["bas"]:                       # the ball at labelled touches: is it with that player at some moment close by?
        if e["label"] not in ("PASS", "DRIVE", "HIGH PASS", "CROSS", "SHOT") or e["player"] not in G["ids"]: continue
        k0 = int(e["frame"] / 2.5); c = [(np.linalg.norm(by[k]["ball"]["xy"] - G["fix"][int(k * 2.5), G["ids"].index(e["player"])]), by[k]["ball"]) for k in range(k0 - 6, k0 + 4) if k in by and int(k * 2.5) < len(G["fix"])]
        c = [(d, b) for d, b in c if np.isfinite(d)]
        if c: d, b = min(c, key=lambda q: q[0]); r["ball_" + (b["status"] if b["status"] != "unknown" else "estimated")].append((b["conf"], d < 2.5))
    ev = [e for s in S for e in s["events"] if e["kind"] == "pass"]; th = [(e["frame"] / 2.5, G["ids"].index(e["player"]) if e["player"] in G["ids"] else -1) for e in G["bas"] if e["label"] in KINDS["pass"]]; hit = {i for i, _ in match([(e["tick"], J[e["id"]]) for e in ev], th)}
    from pitchstate.state import event_features
    J2 = json.load(open(f"data/labels/{m}_clip.json")); h, st = (J2["half"], J2["start"]) if what == "clip" else (1, 0); lost = [((e["frame"] - st) / 2.5, 0) for e in json.load(open(f"data/labels/{m}_{h}.json"))["nodes"] if {"passFailed", "intercept"} & set(e["types"]) or any("ackle" in t for t in e["types"])]; lost = [q for q in lost if 0 <= q[0] <= S[-1]["tick"]]
    al = [e for s in S for e in s["events"]]; r["rate"] = {}
    for k, lab in (("dribble", ("DRIVE",)), ("shot", ("SHOT", "GOAL")), ("tackle", ("PLAYER SUCCESSFUL TACKLE",)), ("ball out", ("OUT",)), ("loss", None)):
        me = [(e["tick"], 0) for e in al if e["kind"] == k]; tr = lost if lab is None else [(e["frame"] / 2.5, 0) for e in G["bas"] if e["label"] in lab]; r["rate"][k] = (len(match(me, tr, 20)), len(me), len(tr))
    return m, {k: v if k == "rate" else np.array(v, float) for k, v in r.items()}, np.array([event_features(e) for e in ev]), np.array([i in hit for i in range(len(ev))]), len(th)
def lanes_fit():
    """Lane chance from 8,000 labelled short and medium passes: did passes with this much margin get through?"""
    from pitchstate.state import lanes; from training.play_inputs import match_data; X, Y = [], []
    for m in (118575, 118576, 118577, 118578, 128058, 117092):
        for h in (1, 2):
            D = match_data(m, h); N = json.load(open(f"data/labels/{m}_{h}.json"))["nodes"]; ids = list(np.load(f"data/labels/{m}_{h}.npz")["ids"])
            for e in N:
                t = set(e["types"]); good = "passSucceeded" in t
                if not good and "passFailed" not in t or any(x.startswith("long") for x in t) or e["player"] not in ids: continue
                f, i = e["frame"], ids.index(e["player"]); ok = np.isfinite(D["P"][f, :, 0])
                if not ok[i]: continue
                k = np.flatnonzero(ok); q = int(np.flatnonzero(k == i)[0]); L, g, _, _ = lanes(D["P"][f, k], np.nan_to_num(D["V"][f, k]), D["team"][k], q)
                if good and e["rel"] in ids and ok[ids.index(e["rel"])]: j = int(np.flatnonzero(k == ids.index(e["rel"]))[0])
                elif not good:                # the target of a failed pass is not labelled: take the teammate nearest the line of the ball
                    b1 = D["ball"][min(f + 12, len(D["ball"]) - 1)] - D["P"][f, i]; d = D["P"][f, k] - D["P"][f, i]; c = (d @ b1) / np.maximum(np.linalg.norm(d, axis=1) * np.linalg.norm(b1), 1e-6); c[(D["team"][k] != D["team"][i]) | (np.arange(len(k)) == q)] = -2; j = int(np.argmax(c))
                    if c[j] < .9: continue
                else: continue
                X.append(np.clip(g[j], -2, 2)); Y.append(good)
    from sklearn.linear_model import LogisticRegression
    X, Y = np.array(X)[:, None], np.array(Y); c = LogisticRegression(C=100).fit(X, Y); print(f"lanes: {len(Y)} passes, {Y.mean():.0%} got through | blocked-looking (margin under -0.3 s) {Y[X[:, 0] < -.3].mean():.0%}, open-looking (over 0.5 s) {Y[X[:, 0] > .5].mean():.0%}"); return [round(float(c.intercept_[0]), 3), round(float(c.coef_[0, 0]), 3)]
def reliability(p, y, name):
    e = [0, .5, .7, .8, .9, 1.001]; print(f"   {name}:", "; ".join(f"said {p[(p >= a) & (p < b)].mean():.0%}, right {y[(p >= a) & (p < b)].mean():.0%} (n {((p >= a) & (p < b)).sum()})" for a, b in zip(e, e[1:]) if ((p >= a) & (p < b)).sum() > 20), flush=True)
if __name__ == "__main__":
    names = ("position", "position_unseen", "identity", "facing", "ball_measured", "ball_estimated")
    if sys.argv[1] == "fit":
        jobs = [(a.split(":")[0], a.split(":")[1]) for a in sys.argv[2:]]
        with Pool(3) as p: R = p.map(sample, jobs)
        TU = [r for r in R if r[0] in ("117093", "132877")]; TR = [r for r in R if r not in TU]; C = json.loads(OUT.read_text()) if OUT.exists() else {}
        for k in names: d = np.concatenate([r[1][k] for r in TU] + ([r[1]["facing_walk"] for r in TU] if k == "facing" else [])); x = -d[:, 0] if k in ("position", "position_unseen") else d[:, 0]; t = isotonic(x, d[:, 1], 12 if len(d) > 600 else 4); C[k] = sorted([[-a, b] for a, b in t]) if k in ("position", "position_unseen") else t
        from sklearn.linear_model import LogisticRegression
        X, y = np.concatenate([r[2] for r in TR]), np.concatenate([r[3] for r in TR]); c = LogisticRegression(C=1.0, fit_intercept=False, max_iter=500).fit(X, y); C["pass_real"] = [round(float(v), 4) for v in c.coef_[0]]
        for r in TU: q = c.predict_proba(r[2])[:, 1]; reliability(q, r[3], f"passes, tuning match {r[0]}"); [print(f"      keep over {t}: found {r[3][q > t].sum() / r[4]:.0%}, real {r[3][q > t].mean():.0%}") for t in (0, .3, .5)]
        C["event_rate"] = {}
        for k in TR[0][1]["rate"]: a, b, c0 = np.sum([r[1]["rate"][k] for r in TR], 0); C["event_rate"][k] = round(float((a + 1) / (b + 2)), 3); print(f"   {k}: we reported {b}, right {a / max(b, 1):.0%}; labelled {c0}, found {a / max(c0, 1):.0%}")
        C["lane"] = lanes_fit(); OUT.write_text(json.dumps(C, indent=1)); print({k: v if len(v) < 3 else len(v) for k, v in C.items()})
    else:
        jobs = [(a.split(":")[0], a.split(":")[1]) for a in sys.argv[2:]]; C = json.loads(OUT.read_text())
        with Pool(2) as p:
            for m, r, X, y, n in p.imap(sample, jobs):
                print("test match", m)
                for k in names + ("facing_walk",): d = r[k]; t = np.array(C["facing" if k == "facing_walk" else k]); len(d) and reliability(np.interp(d[:, 0], t[:, 0], t[:, 1]), d[:, 1], k)
                print("   other events (right, reported, labelled):", r["rate"]); q = 1 / (1 + np.exp(-X @ np.array(C["pass_real"]))); reliability(q, y, "passes"); [print(f"      keep over {t}: found {y[q > t].sum() / n:.0%}, real {y[q > t].mean():.0%}") for t in (0, .3, .5)]
