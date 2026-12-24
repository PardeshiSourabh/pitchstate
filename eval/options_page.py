"""What could they play? The film stops 0.6 seconds before a pass, with every teammate Pitchstate can place beside it, to judge by eye on a local page. Nothing leaves this computer.
options_page.py make [--force]   draws 12 passes in open play and 12 that did not arrive, and cuts their films. Does nothing if there are films or answers already; with --force the old ones are moved aside, not deleted
options_page.py serve            opens on http://127.0.0.1:8798
options_page.py results          counts the answers
Each match is asked of networks and chances that never saw it, and the two test matches are refused. What it is for: docs/ideas/score-every-option.md"""
import json, os, shutil, sys, tempfile, time
from multiprocessing import get_context
from pathlib import Path
import av, cv2, numpy as np, torch
from scipy.stats import hypergeom
from eval.moments_page import serve
from pitchstate.calib import Calibration
from pitchstate.features import BASE, SHIFT, tokens
from pitchstate.predict import load, save
from pitchstate.state import arrival, lanes
from training.arrive import MATCHES, Arrive, Half, headed, logit, sig, sure
from training.history import FPS, Match
OUT, NETS, PORT = Path("data/options"), Path("data/options_nets"), 8798
HALVES, CLIPS = (118575, 118576, 118577, 118578, 128058), (117093, 132877)       # for each part two films from each half and one from each clip. The networks that find people and the ball never saw the clips
RUN = ON = 4 * FPS                     # film before and after the stop, in pictures
WIDE, HIGH, READ = 1680, 700, .4       # size of a film; seconds after the pass at which the ball's path is read
ASK, RARE = .05, .02                   # score from which a teammate is asked about, and below which no pass has tested the chances
SKETCH = (128058, 23765)               # the moment in the first sketch of the page

def frame(Z, i):
    """The film picture behind the i-th moment, counted as pitchstate/source.py does."""
    return int(round(int(Z["tick"][i]) * 2.5))
def pictures(path, a, b):
    """Film pictures a to b. Some films begin late on their own clock, so they are counted from their first picture, as pitchstate/source.py does."""
    c = av.open(str(path)); s = c.streams.video[0]; s.codec_context.thread_type = "AUTO"; t0 = s.start_time or 0
    if a > 500: c.seek(int(t0 + (a - 60) / FPS / s.time_base), stream=s)
    for f in c.decode(s):
        k = int(round(float((f.pts - t0) * s.time_base) * FPS))
        if k > b: break
        if k >= a: yield k, f.to_ndarray(format="bgr24")
    c.close()

def networks(m):
    """Four networks taught like the ones that ship, but without this match: the ones behind the README's table. Taught once and kept."""
    p = NETS / f"{m}.pt"
    if not p.exists():
        from training.ablate import cat, data, sub, teach
        L, V, F = data(); n = 1 + sorted(MATCHES).index(m); new = p.with_suffix(".new"); NETS.mkdir(parents=True, exist_ok=True); save([teach(sub(L, L["m"] != m), cat(sub(V, V["m"] != m), sub(F, F["m"] != m)), BASE, s) for s in range(10 * n, 10 * n + 4)], new); new.rename(p); print(m, "networks taught", flush=True)
    return load(p)
@torch.inference_mode()
def scores(nets, H, Z, i, j):
    """What the network says about player j at the i-th moment: who gets the ball if a teammate does, for everybody on the pitch, and the chance of each kind of play."""
    X, g, k = tokens(Z["P"][i], Z["V"][i], H.team, H.gk, Z["ball"][i], Z["bv"][i], j, H.attack); r = [n(torch.from_numpy(X)[None], torch.from_numpy(g)[None]) for n in nets]; s = np.zeros(len(H.ids)); s[k] = torch.stack([t.softmax(1) for _, t, _ in r]).mean(0)[0].numpy(); return s, torch.stack([p.softmax(1) for p, _, _ in r]).mean(0)[0].numpy()

def moments(H, Z, q):
    """The passes in open play for which the live system had placed the passer, the ball and at least 8 of each team 0.6 s before, with room for a whole film around them. q: the labelled questions of this half, which say when each player got the ball."""
    at = {int(t): i for i, t in enumerate(Z["tick"])}; out = []
    for d in H.passes():
        i = at.get((d["f"] - SHIFT - int(Z["start"])) * 2 // 5); o = None if i is None or not np.isfinite(Z["ball"][i]).all() else H.options(d, Z["P"][i].astype(float), Z["V"][i].astype(float))
        if o and frame(Z, i) >= RUN and i + ON * 2 // 5 < len(Z["tick"]): a = q[(q[:, 5] == 1) & (q[:, 1] == H.ids.index(d["who"])) & (q[:, 0] <= d["f"] + 3), 0]; out.append(dict(d, i=i, at=o, stop=frame(Z, i), coming=bool(d["f"] - a.max() < SHIFT) if len(a) else None))
    return out
def name(H, k): return f"{('Home', 'Away')[H.team[k]]} {int(H.shirt[k])}"
def options(H, Z, d, nets, A):
    """Everything the list says about one moment. All of it was known when the film stops."""
    i, j = d["i"], H.ids.index(d["who"]); P, V = Z["P"][i].astype(float), np.nan_to_num(Z["V"][i].astype(float)); on = np.flatnonzero(np.isfinite(P[:, 0])); o = on[H.team[on] != H.team[j]]; spare = dict(zip(on, lanes(P[on], V[on], H.team[on], int(np.flatnonzero(on == j)[0]))[1])); s, p = scores(nets, H, Z, i, j); more, n = A.record(d, H.when); pa = sure(A.ask([d["at"]], [H.m])[2][0]); u = np.linspace(.12, 1, 9); rows = []
    for a, who in enumerate(d["at"]["who"]):
        k = H.ids.index(who); D = P[k] - P[j]; L = float(np.linalg.norm(D)); late = arrival(P[o], V[o], P[j] + u[:, None] * D) - u * (L / np.clip(9 + .3 * L, 10, 20)); f, w = np.unravel_index(late.argmin(), late.shape)          # as in lanes(), which does not say who is first or where
        rows.append(dict(k=k, name=name(H, k), far=L, spare=float(spare[k]), first=int(o[f]), rival=name(H, o[f]), where=float(u[w]), score=float(s[k]), average=float(pa[a]), own=float(sig(logit(pa[a]) + more))))
    gone = np.flatnonzero(np.isfinite(H.xy[d["f"] - SHIFT, :, 0]) & ~np.isfinite(P[:, 0])); return dict(rows=sorted(rows, key=lambda r: -r["score"]), keep=float(p[4]), before=n, gone=[name(H, k) for k in sorted(gone, key=lambda k: (H.team[k] != H.team[j], H.shirt[k]))], mine=name(H, j).split()[0])

def share(p): return "under 2%" if p < RARE else f"{min(p, .99):.0%}"
def tenths(s): return f"{max(abs(s), .1):.1f}"
def listing(x): return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]
def way(r):
    """The pass to one teammate, in words."""
    a = f"{r['name']} is {r['far']:.0f} m away. Along the ground, {r['rival']} would "; w = ", soon after it is played" if r["where"] < .35 else ", about halfway" if r["where"] < .7 else f", close to {r['name']}"
    return a + (f"get there {tenths(r['spare'])} seconds too late{w}." if r["spare"] >= .05 else f"get to the ball {tenths(r['spare'])} seconds before it passes{w}." if r["spare"] <= -.05 else f"get there together with the ball{w}.")
def claim(r): return f"{r['name']} is open along the ground. {r['rival']} would be {tenths(r['spare'])} seconds too late." if r["spare"] > 0 else f"{r['name']} is closed along the ground. {r['rival']} would get to the ball {tenths(r['spare'])} seconds before it passes."
def missing(gone, mine):
    """Who cannot be placed, and what that means for the list."""
    if not gone: return "Pitchstate can place everybody at this moment."
    own = [g.startswith(mine) for g in gone]; return f"Pitchstate cannot place {listing(gone)} at this moment" + (", so nobody counts them as being in the way." if not any(own) else ", so they are missing from the list." if all(own) else ". Teammates among them are missing from the list, and nobody counts the opponents as being in the way.")

def draw(M, valid, seed=1):
    """Films for both parts, no two of which show the same piece of a match. M: every moment, by match. valid(part, moment, r): what the page needs to know about it, or None if nothing can be asked about it."""
    r = np.random.default_rng(seed); got = []
    for part in ("spare", "meant"):
        for m in (*HALVES, *HALVES, *CLIPS):
            for d in (M[m][k] for k in r.permutation(len(M[m]))):
                if (d["m"], d["stop"]) != SKETCH and all(e["m"] != m or abs(e["stop"] - d["stop"]) > RUN + ON for e in got) and (x := valid(part, d, r)) is not None: got.append(dict(d, part=part, **x)); break
            else: raise SystemExit(f"not enough films in {m}")
    return got
def window(u, tall, size):
    """The piece of the picture that holds everybody in it: left, top and width. u: feet in the picture, tall: their height there."""
    lo, hi = np.array([u[:, 0].min() - 70, (u[:, 1] - tall).min() - 25]), np.array([u[:, 0].max() + 70, u[:, 1].max() + 45]); w = float(np.clip(max(hi[0] - lo[0], WIDE / HIGH * (hi[1] - lo[1])), 1000, 2600)); return *(np.clip((lo + hi) / 2 - [w / 2, w * HIGH / WIDE / 2], 0, np.maximum([size[0] - w, size[1] - w * HIGH / WIDE], 0))).tolist(), w
def item(n, H, Z, d, cal):
    """One film for the page, with every sentence it can show, and what to cut for it."""
    i, j, x = d["i"], H.ids.index(d["who"]), d["list"]; P = Z["P"][i].astype(float); on = np.flatnonzero(np.isfinite(P[:, 0])); near = [j] + [k for r in x["rows"] if r["score"] >= ASK for k in (r["k"], r["first"])]; see = P[near]; me = name(H, j)
    if d["part"] == "meant": b = Z["ball"][i : i + 31].astype(float); now = Z["P"][i + 10, d["path"]].astype(float); now = now if np.isfinite(now).all() else Z["P"][i + 6, d["path"]].astype(float); see = np.r_[see, b[np.isfinite(b[:, 0])], [now]]          # the ball until 2.4 s after the pass, so that everybody can see where it went
    u = cal.to_pixel(see); good = np.isfinite(u).all(1); x0, y0, w = window(u[good], 2 * cal.scale(see[good]), cal.size); q = WIDE / w; spot = lambda p: [round(float(v), 1) for v in (cal.to_pixel(np.clip(p, [-59, -41], [59, 41]))[0] - [x0, y0]) * q]; size = lambda p: round(float(cal.scale(np.reshape(p, (1, 2)))[0]) * .55 * q, 1); people = {int(k): dict(x=spot(P[k])[0], y=spot(P[k])[1], r=size(P[k]), n=int(H.shirt[k])) for k in on if np.isfinite(cal.to_pixel(P[k])).all()}
    row = lambda r: dict(name=r["name"], cells=[share(r["score"]), "none" if abs(r["spare"]) < .05 else tenths(r["spare"]) + (" s" if r["spare"] > 0 else " s short"), share(r["average"]), share(r["own"])], rare=r["score"] < RARE, way=way(r), to=r["k"], first=r["first"])
    out = dict(id=f"{H.m}-{H.h}-{d['f']}", clip=n, part=d["part"], line=f"Film {n} of 24. {me}, {d['stop'] // 1500}:{d['stop'] // FPS % 60:02d} into {'the first-half video' if H.m in HALVES else 'a four-minute clip'}." + {True: " The ball is still on its way to them.", False: " The ball is at their feet.", None: ""}[d["coming"]], coming=d["coming"], me=j, people=people, rows=[row(r) for r in x["rows"]], gone=missing(x["gone"], x["mine"]), keep=f"The network also gives {share(x['keep'])} to keeping the ball. The film only stops before passes, so that is never what happened here.", rests=f"It rests on {x['before']} earlier pass{'es' if x['before'] != 1 else ''} by {me}." if x["before"] else f"{me} has not passed before in these matches, so both chances are the same.")
    if d["part"] == "spare": to = name(H, H.ids.index(d["to"])) if d["to"] in H.ids else ""; out.update(ask=[[k, claim(x["rows"][d[k]]), d[k]] for k in ("open", "closed")], did=f"{me} played it{' to ' + to if to else ''}, and it arrived." if d["ok"] else f"{me} played it, and it did not reach a teammate.")
    else: a = Z["P"][i + 6, j].astype(float); b = Z["ball"][i + 10].astype(float); out.update(mates=sorted((r["name"] for r in x["rows"]), key=lambda s: int(s.split()[1])), named=name(H, d["path"]), did=f"Read {READ} seconds after the pass, the ball's path heads for {name(H, d['path'])}. It is drawn on the grass, so a high ball is further up in the picture.", path=dict(a=spot(a), b=spot(b), c=spot(a + (b - a) / np.linalg.norm(b - a) * np.linalg.norm(now - a)), to=[*spot(now), size(now)], me=[*spot(a), size(a)]))
    return out, (n, d["stop"], (x0, y0, q), frame(Z, i + 10) if d["part"] == "meant" else None)

def cut(a):
    """The film before the stop, the film after it, and the very picture it stops on. For a pass that did not arrive also the picture at which its path is read."""
    path, out, n, stop, (x0, y0, q), read = a; more = 1 if q >= 1 else 10 / 7; size = round(WIDE * more), round(HIGH * more); q *= more; M = np.float32([[q, 0, -x0 * q], [0, q, -y0 * q]]); seen = 0          # a wide piece of the pitch gets a larger film, or its players would be a blur
    def film(name): c = av.open(str(Path(out) / name), "w"); s = c.add_stream("libx264", rate=FPS); e = s.codec_context; e.width, e.height, e.pix_fmt, e.options = *size, "yuv420p", {"crf": "20", "preset": "fast"}; return c, s
    F = [film(f"{n}a.mp4"), film(f"{n}b.mp4")]
    for k, im in pictures(path, stop - RUN, stop + ON):
        g = cv2.warpAffine(im, M, size, flags=cv2.INTER_CUBIC); c, s = F[k > stop]; seen += 1; [c.mux(p) for p in s.encode(av.VideoFrame.from_ndarray(g, format="bgr24"))]
        for at, tail in ((stop, ""), (read, "c")):
            if k == at: cv2.imwrite(str(Path(out) / f"{n}{tail}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
    for c, s in F: [c.mux(p) for p in s.encode()]; c.close()
    assert seen == RUN + ON + 1, (path, stop, seen)

def there(out=None):
    """The films and answers that would be lost if new films were written over them."""
    out = out or OUT; return [p for p in sorted(out.glob("*")) if p.suffix in (".mp4", ".jpg", ".json")] if out.exists() else []
def guard(force):
    if (old := there()) and not force: raise SystemExit(f"{OUT} already holds {sum(p.name.endswith('a.mp4') for p in old)} films" + (" and your answers" if (OUT / "answers.json").exists() else "") + ". Nothing was changed. To draw new films, add --force: the old folder is then moved aside, not deleted.")
def swap(new, force):
    """Puts the finished folder in its place. What was there before is kept under another name."""
    guard(force); kept = None
    if OUT.exists(): kept = OUT.with_name(f"{OUT.name}_before_{time.strftime('%Y-%m-%d_%H%M%S')}"); OUT.rename(kept)
    Path(new).rename(OUT); return kept

def make(force=False, seed=1):
    guard(force); H, Z, M, nets = {}, {}, {}, {}; A = Arrive([H.setdefault((m, h), Half(X, h)) for m in MATCHES for X in [Match(str(m))] for h in (1, 2)])
    for m in (*HALVES, *CLIPS): z = np.load(f"data/state_{m}_{'half' if m in HALVES else 'clip'}.npz"); Z[m] = {k: z[k] for k in z.files}; h = int(z["half"]); M[m] = moments(H[m, h], Z[m], np.load(f"data/plays_{m}_{h}.npz")["q"])
    half = lambda m: H[m, int(Z[m]["half"])]; path = lambda d: headed(Z[d["m"]], d["i"], half(d["m"]).ids.index(d["who"]), [half(d["m"]).ids.index(w) for w in d["at"]["who"]], READ); failed = [d for m in M for d in M[m] if not d["ok"]]; read = {id(d): p for d in failed if (p := path(d)) is not None}
    def valid(part, d, r):
        m = d["m"]
        if part == "meant" and id(d) not in read: return None
        nets[m] = nets.get(m) or networks(m); x = options(half(m), Z[m], d, nets[m], A)
        if part == "meant": return dict(list=x, path=read[id(d)])
        asked = [[k for k, q in enumerate(x["rows"]) if q["score"] >= ASK and q["spare"] * s >= .05] for s in (1, -1)]; return dict(list=x, open=int(r.choice(asked[0])), closed=int(r.choice(asked[1]))) if all(asked) else None
    got = draw(M, valid, seed); OUT.parent.mkdir(parents=True, exist_ok=True); new = tempfile.mkdtemp(prefix=f"{OUT.name}_new_", dir=OUT.parent)
    try:
        I, C = zip(*(item(n, half(d["m"]), Z[d["m"]], d, Calibration.load(f"data/cams/{d['m']}.npz")) for n, d in enumerate(got, 1))); film = lambda m: f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4" if m in HALVES else f"data/st2/mot/clips/{m}.mp4"
        with get_context("spawn").Pool(6) as p: p.map(cut, [(film(d["m"]), new, *c) for d, c in zip(got, C)], chunksize=1)
        os.chmod(new, 0o755); (Path(new) / "items.json").write_text(json.dumps(I, indent=1, allow_nan=False)); (Path(new) / "about.json").write_text(json.dumps(dict(made=time.strftime("%Y-%m-%d"), seed=seed, moments=sum(map(len, M.values())), failed=len(failed), read=len(read)))); kept = swap(new, force)
    finally: shutil.rmtree(new, ignore_errors=True)
    print(f"{len(I)} films in {OUT}, drawn from {sum(map(len, M.values()))} passes. {len(failed)} of those did not arrive. The live ball's path can be read for {len(read)} of them, and the second twelve films come from these." + (f" The old films are in {kept}." if kept else ""))

def verdict(right, judged, good, bad): return "nothing judged yet" if not judged else f"{right} of {judged} ({right / judged:.0%}), " + ("good" if right / judged >= good else "this counts against it" if right / judged < bad else "in between")
def split(rows, what):
    """Do the misses gather where the ball is still on its way to the passer? rows: (ball on its way, missed)."""
    rows = [(c, m) for c, m in rows if c is not None]; a, b = ([m for c, m in rows if c is w] for w in (True, False)); n, k = len(rows), sum(m for _, m in rows); out = [f"   ball still on its way: {sum(a)} of {len(a)} {what} missed | ball at their feet: {sum(b)} of {len(b)} missed"]
    if k and a and b: luck = float(hypergeom.sf(sum(a) - 1, n, k, len(a))); out.append(f"   {sum(a)} of the {k} misses came while the ball was on its way; if that made no difference it would be about {k * len(a) / n:.1f}, and {sum(a)} or more would come up by luck in {luck:.0%} of cases" + (". They gather there" if luck < .05 else ". Too few to say that they gather there" if sum(a) / len(a) > sum(b) / len(b) else ". They do not gather there"))
    return out
def results():
    I = json.loads((OUT / "items.json").read_text()); A = json.loads((OUT / "answers.json").read_text()) if (OUT / "answers.json").exists() else {}; about = json.loads((OUT / "about.json").read_text()); S = [(i, k, A.get(i["id"], {}).get(k)) for i in I if i["part"] == "spare" for k in ("open", "closed")]; F = [(i, A.get(i["id"], {}).get("who")) for i in I if i["part"] == "meant"]; count = lambda x, v: sum(q[-1] == v for q in x)
    T = [(i, k, v) for i, k, v in S if v in ("right", "wrong")]; print(f"Time to Spare, {len(S)} statements\n   right in {verdict(count(T, 'right'), len(T), .8, .6)}. Good is at least 8 of 10, under 6 of 10 counts against it"); print("   " + " | ".join(f"said to be {k}: right in {sum(v == 'right' for _, q, v in T if q == k)} of {sum(q == k for _, q, _ in T)}" for k in ("open", "closed")) + f" | could not tell {count(S, 'unsure')}, not answered {count(S, None)}"); [print(x) for x in split([(i["coming"], v == "wrong") for i, _, v in T], "statements")]
    J = [(i, w) for i, w in F if w not in (None, "unsure")]; P = [(i, w) for i, w in J if w not in ("missing", "nobody")]; hit = sum(w == i["named"] for i, w in J); print(f"\nWho a Failed Pass Was Meant For, {len(F)} passes\n   the ball's path names the same teammate in {verdict(hit, len(J), .6, .5)}. Good is at least 6 of 10, under half counts against it")
    print(f"   you named a teammate on the list {len(P)} times, and the path agrees in {hit} | a missing player {count(F, 'missing')} | no intended teammate {count(F, 'nobody')} | could not tell {count(F, 'unsure')}, not answered {count(F, None)}\n   a missing player and no intended teammate count as misses, because the path always names somebody on the list"); [print(x) for x in split([(i["coming"], w != i["named"]) for i, w in J], "passes")]; print(f"   films were drawn from the {about['read']} of {about['failed']} failed passes whose path can be read")
    for i in I:
        a = A.get(i["id"], {}); wrong = [f"{q[1]}" for q in i.get("ask", []) if a.get(q[0]) == "wrong"]; other = {"missing": "a missing player", "nobody": "no intended teammate"}.get(a.get("who"), a.get("who")) if i["part"] == "meant" and a.get("who") not in (None, "unsure", i["named"]) else ""
        if wrong or other or a.get("text"): print(f"\n{i['line']}" + "".join(f"\n   wrong: {w}" for w in wrong) + (f"\n   the path says {i['named']}, you say {other}" if other else "") + (f"\n   {a['text']}" if a.get("text") else ""))

PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>What Could They Play</title><style>
body{margin:0;background:#fbfaf7;color:#1c1b19;font:16px/1.5 system-ui,sans-serif}main{max-width:1480px;margin:0 auto;padding:24px 28px 60px}h1,h2{font-weight:450;font-family:Georgia,serif;margin:0}h1{font-size:30px}h2{font-size:20px;margin-top:20px}p{margin:6px 0}.soft{color:#5d594f}
.one{display:grid}.one>*{grid-area:1/1}.one>:not(.on){visibility:hidden}
.two{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(500px,1fr);grid-template-rows:auto 1fr;gap:0 36px;margin-top:12px}.two>*{min-width:0}#left{grid-area:2/1}#right{grid-area:1/2/3}.big{max-width:2000px}.big .film{grid-area:1/1/2/3;width:min(100%,calc(80vh*2.4));justify-self:center}.big #right{grid-area:2/2;margin-top:12px}
.film{grid-area:1/1;align-self:start;position:relative;aspect-ratio:2.4;border-radius:4px;overflow:hidden;background:#111}.film>*{position:absolute;inset:0;width:100%;height:100%}
table{border-collapse:collapse;width:100%;table-layout:fixed;font-variant-numeric:tabular-nums}th:nth-child(1){width:18%}th:nth-child(2){width:17.6%}th:nth-child(3){width:19%}th:nth-child(4){width:26%}th:nth-child(5){width:19.4%}th{font-weight:400;color:#5d594f;text-align:right;vertical-align:bottom;padding:0 0 6px 8px;line-height:1.25}td{text-align:right;border-top:1px solid #ddd8ca;padding:6px 0 6px 8px;white-space:nowrap}th:first-child,td:first-child{text-align:left;padding-left:0}tbody tr{cursor:pointer}tbody tr:hover td,tr.on td{color:#430107;border-top-color:#430107}td.rare{color:#8b8678}td button{font:inherit;color:inherit;background:none;border:0;padding:0;margin:0;cursor:pointer}td button:focus-visible{outline:none;text-decoration:underline}tr.on td:first-child{font-weight:600}tr.none,.wait tbody{visibility:hidden}tr.none td,.wait tr+tr td{border-color:transparent}#wait{align-self:center;max-width:44ch}
.ask{border-top:1px solid #ddd8ca;padding:9px 0;display:grid;grid-template-columns:1fr auto;gap:0 24px}.ask p{margin:0}.pick,.rest{display:flex;flex-wrap:wrap;gap:0 16px}.mates{display:grid;grid-template-columns:repeat(5,1fr);gap:0 16px;border-top:1px solid #ddd8ca;padding-top:9px;margin-top:6px}label{cursor:pointer;white-space:nowrap}label:hover{color:#430107}input[type=radio]{accent-color:#430107;margin:0 6px 0 0}input:disabled+span{color:#8b8678}input:disabled:checked+span{color:#430107}
.keys button,.go{font:inherit;background:none;border:1px solid #cfc9b9;border-radius:4px;padding:7px 14px;margin:12px 10px 0 0;cursor:pointer;color:inherit;display:inline-grid}.keys button>span{grid-area:1/1}.keys button>span+span,.keys button.on>span{visibility:hidden}.keys button.on>span+span{visibility:visible}.keys button:hover:enabled,.keys button:focus-visible,.go:hover:enabled,.go:focus-visible{border-color:#430107;color:#430107;outline:none}.keys button:disabled,.go:disabled{color:#8b8678;cursor:default}
textarea{width:100%;box-sizing:border-box;height:84px;font:inherit;padding:10px;border:1px solid #cfc9b9;border-radius:4px;background:#fff;margin-top:8px}
@media(max-width:1100px){.two{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.two>.film,.two>#left,.two>#right{grid-area:auto}}@media(max-width:620px){main{padding:18px 20px 48px}.ask{grid-template-columns:1fr}.mates{grid-template-columns:repeat(3,1fr)}table{font-size:13px}th,td{padding-left:4px}th:nth-child(1){width:20.8%}th:nth-child(2){width:20.6%}th:nth-child(3){width:23.6%}th:nth-child(4){width:18%}th:nth-child(5){width:17%}}</style>
<main><h1>What Could They Play?</h1><p>The film stops 0.6 seconds before a pass is played. The list shows every teammate Pitchstate can place, and what it makes of the pass to each of them. Point at a row to see that pass in the picture, with a white ring around the teammate and a red one around the first opponent to the ball.</p><div class="one soft" id=line></div>
<div class=two><div class=film><video id=v muted playsinline></video><img id=i alt="The film, stopped"><svg id=o viewBox="0 0 1680 700" font-family="system-ui,sans-serif" aria-hidden=true></svg></div><section id=left><div class=one id=way></div><div class="one soft" id=gone></div>
<div class=one id=judge><form id=spare><h2>Is the Time to Spare Right?</h2><p class=soft>Suppose the ball is played along the ground when the film stops. Right means you agree that they are open, or closed. The tenths need not be exact. Answer both, then see what happened.</p><div class=ask role=radiogroup aria-labelledby=open><div class=one id=open></div><div class=pick></div></div><div class=ask role=radiogroup aria-labelledby=closed><div class=one id=closed></div><div class=pick></div></div></form>
<form id=meant><h2>Who Was It Meant For?</h2><p class=soft>This pass did not reach a teammate. See what happened, as often as you like, then choose.</p><div role=radiogroup aria-label="Who was it meant for"><div class=mates></div><div class=rest></div></div><button type=button class=go id=tell>Show the Ball's Path</button></form></div>
<div class=keys><button id=start><span>Watch From the Start</span></button><button id=next><span>See What Happened</span></button><button id=big><span>Larger Picture</span><span>Smaller Picture</span></button><button id=halt><span>Back to the Stop</span></button><button id=slow><span>Slow Motion</span><span>Normal Speed</span></button></div><div class=one id=did aria-live=polite></div>
<h2>What Does the List Miss?</h2><textarea id=t aria-label="What the list misses"></textarea><p id=s class=soft>&nbsp;</p><div class=keys><button id=b><span>Previous</span></button><button id=x><span>Next</span></button></div><p id=end class=soft style="visibility:hidden">That was the last one. Your answers are saved.</p></section>
<section id=right><div class=one><table class=on id=list><thead><tr><th>Teammate<th>Network's<br>Score<th>Seconds<br>to Spare<th>Arrives,<br>Average Player<th>Arrives,<br>This Player</thead><tbody></tbody></table><p id=wait class=soft>The list comes up once you have said who the pass was meant for, so that it cannot sway you.</p></div>
<p class=soft>The score says who gets the ball, if a teammate does. The seconds to spare say how much too late the first opponent is for a pass along the ground.</p><div class="one soft" id=keep></div><h2>Hard Passes Look Better Than They Are</h2><p>The chances of arriving are learned from passes that somebody dared to play. An option nobody tries is never seen failing. Grey numbers belong to teammates who hardly ever get the ball from here, so nothing has tested them.</p>
<h2>Oracle IDs</h2><p>Names, teams and goalkeepers come from the match record, not from the film. "This Player" needs them. On film, names do not hold for a whole half yet, and there a player's own record is not shown to make the chance any better.</p><div class=one id=rests></div><p class=soft>The film is from SoccerTrack v2, CC BY 4.0. It stays on this computer.</p></section></div></main><script>
let A=[],W={},k=0,mode='run',sel=0,slow=false,watched=false,timer,say={},alone='';const $=i=>document.getElementById(i),v=$('v'),film=()=>A[k],mine=()=>W[film().id]||(W[film().id]={}),make=(t,x,c)=>{const e=document.createElement(t);if(x!==undefined)e.textContent=x;if(c)e.className=c;return e},shown=()=>film().part=='spare'||!!mine().seen;
/* every sentence a place can hold lies there at once and one of them shows, so nothing moves when it changes */
function pile(id,texts){const m=new Map();let on;for(const t of new Set(texts)){const p=make('p',t);$(id).append(p);m.set(t,p)}return t=>{if(on)on.classList.remove('on');on=m.get(t);if(on)on.classList.add('on')}}
const same=f=>[f.did+' You said the same.',f.did+' You said something else.',f.did],told=()=>{const f=film(),w=mine();return !w.seen?'':f.part=='spare'?f.did:same(f)[!w.who||w.who=='unsure'?2:w.who==f.named?0:1]};
const shape=(t,o)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',t);for(const q in o)e.setAttribute(q,o[q]);$('o').append(e);return e},ring=(x,y,r,c,w)=>shape('ellipse',{cx:x,cy:y,rx:r,ry:r*.4,fill:'none',stroke:c,'stroke-width':w}),line=(a,b,o)=>shape('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:'#fff','stroke-width':3,...o});
function paint(){const f=film(),P=f.people,me=P[f.me];$('o').replaceChildren();$('o').style.visibility=mode=='stop'||mode=='path'?'visible':'hidden';const r=shown()&&mode!='path'?f.rows[sel]:null;say.way(r?r.way:'');[...$('list').tBodies[0].rows].forEach((e,n)=>e.classList.toggle('on',!!r&&n==sel));
if(mode=='path'){const p=f.path;line(p.a,p.b);line(p.b,p.c,{'stroke-dasharray':'10 10'});ring(...p.me,'#ffdc28',5);ring(...p.to,'#fff',4);return}
const to=r?P[r.to]:P[f.rows.find(q=>q.name==alone)?.to];if(r&&me&&to)line([me.x,me.y],[to.x,to.y]);if(me)ring(me.x,me.y,me.r,'#ffdc28',5);if(to)ring(to.x,to.y,to.r,'#fff',3);if(r&&P[r.first]){const q=P[r.first];ring(q.x,q.y,q.r,'#ff8a70',4)}
for(const q of Object.values(P))if(q.x>0&&q.x<1680&&q.y>0&&q.y<700)shape('text',{x:q.x+q.r+4,y:q.y+7,fill:'#fff',stroke:'#000','stroke-opacity':.55,'stroke-width':4,'paint-order':'stroke','font-size':22}).textContent=q.n}
function still(tail){$('i').src=`/clip/${film().clip}${tail}.jpg`;$('i').style.visibility='visible'}
function halt(){mode='stop';v.pause();still('');paint()}
function play(part){mode=part;paint();v.src=`/clip/${film().clip}${part=='run'?'a':'b'}.mp4`;v.defaultPlaybackRate=v.playbackRate=slow?.35:1;v.play().catch(e=>{if(e.name!='AbortError'&&mode==part)halt()})}
v.onplaying=()=>{if(mode=='run'||mode=='on')$('i').style.visibility='hidden'};v.onended=()=>{if(mode=='run')halt()};
function ready(){const f=film(),w=mine(),s=f.part=='spare';$('next').disabled=s&&!(w.open&&w.closed);$('tell').disabled=!w.seen&&!(watched&&w.who);document.querySelectorAll('#judge input').forEach(i=>i.disabled=!!w.seen);$('list').classList.toggle('wait',!shown());$('wait').classList.toggle('on',!shown());say.did(told())}
function radios(box,name,O,hint){const f=film();box.replaceChildren(...O.map(([val,word])=>{const l=make('label'),i=make('input');i.type='radio';i.name=name;i.value=val;i.checked=mine()[name]===val;i.onchange=()=>{if(film()!==f||mine().seen)return;mine()[name]=val;ready();save();if(hint)hint(val)};l.append(i,make('span',word));if(!val)l.style.visibility='hidden';return l}))}
function pick(n){sel=n;if(mode!='path')paint()}
function show(){const f=film(),w=mine(),s=f.part=='spare';sel=0;watched=false;alone=w.who||'';for(const q of ['line','gone','keep','rests'])say[q](f[q]);$('spare').classList.toggle('on',s);$('meant').classList.toggle('on',!s);
if(s)f.ask.forEach(([id,t,n],m)=>{say[id](t);const box=$(id).parentNode;radios(box.lastChild,id,[['right','Right'],['wrong','Wrong'],['unsure',"Can't Tell"]]);box.onmouseenter=()=>pick(n);box.onfocusin=()=>pick(n)});
else{const hint=val=>{alone=val;if(mode=='stop')paint()};radios(document.querySelector('.mates'),'who',[...f.mates.map(m=>[m,m]),...Array(10-f.mates.length).fill(['','Home 00'])],hint);const box=document.querySelector('.rest');radios(box,'who',[['missing','Missing Player (Not Placed)'],['nobody','No Intended Teammate / Clearance'],['unsure',"Can't Tell"]],hint)}
[...$('list').tBodies[0].rows].forEach((e,n)=>{const r=f.rows[n];e.classList.toggle('none',!r);e.cells[0].firstChild.textContent=r?r.name:'Home 00';[1,2,3,4].forEach(c=>{e.cells[c].textContent=r?r.cells[c-1]:'0';e.cells[c].className=r&&r.rare&&c>2?'rare':''})});
$('t').value=w.text||'';$('s').textContent=Object.keys(w).length?'Saved.':'\\u00a0';$('b').disabled=k==0;$('x').disabled=k==A.length-1;$('end').style.visibility=k==A.length-1?'visible':'hidden';$('i').style.visibility='hidden';ready();play('run')}
async function save(){const f=film();const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify([f.id,W[f.id]])}).catch(()=>({ok:false}));if(film()===f)$('s').textContent=r.ok?'Saved.':'Not saved. Is the page still running?'}
$('start').onclick=()=>play('run');$('halt').onclick=halt;$('next').onclick=()=>{if(film().part=='spare'&&!mine().seen){mine().seen=true;save()}watched=true;ready();play('on')};
$('tell').onclick=()=>{mine().seen=true;save();mode='path';v.pause();still('c');ready();paint()};
$('slow').onclick=()=>{slow=!slow;$('slow').classList.toggle('on',slow);v.defaultPlaybackRate=v.playbackRate=slow?.35:1};$('big').onclick=()=>$('big').classList.toggle('on',document.querySelector('main').classList.toggle('big'));
$('t').oninput=()=>{mine().text=$('t').value;clearTimeout(timer);$('s').textContent='Saving.';timer=setTimeout(save,500)};const go=async d=>{clearTimeout(timer);if(Object.keys(mine()).length)await save();k+=d;show();scrollTo(0,0)};$('b').onclick=()=>go(-1);$('x').onclick=()=>go(1);
fetch('/data').then(r=>r.json()).then(d=>{[A,W]=d;for(const q of ['line','gone','keep','rests'])say[q]=pile(q,A.map(f=>f[q]));say.way=pile('way',A.flatMap(f=>f.rows.map(r=>r.way)));say.did=pile('did',A.flatMap(f=>f.part=='spare'?[f.did]:same(f)));const S=A.filter(f=>f.part=='spare');['open','closed'].forEach((q,n)=>say[q]=pile(q,S.map(f=>f.ask[n][1])));
$('list').tBodies[0].append(...Array.from({length:10},(_,n)=>{const e=make('tr'),c=make('td'),b=make('button');b.type='button';c.append(b);e.append(c,...[1,2,3,4].map(()=>make('td')));e.onmouseenter=()=>pick(n);b.onfocus=()=>pick(n);e.onclick=()=>{sel=n;halt()};return e}));k=Math.max(0,A.findIndex(f=>!(W[f.id]||{}).seen));show()})</script>"""
if __name__ == "__main__":
    a = sys.argv[1:] or ["serve"]
    if a[0] == "make": make("--force" in a)
    elif not (OUT / "items.json").exists(): raise SystemExit(f"no films in {OUT} yet, start with: options_page.py make")
    elif a[0] == "results": results()
    elif a[0] == "serve": serve(OUT, PAGE, PORT)
    else: raise SystemExit(__doc__)
