"""Pick decisions the position model did not expect, and cut a clip of each. moments.py MATCH HALF look          shows close-ups of the candidates, to check who is marked
moments.py MATCH HALF cut 0,3,7     cuts clips of the ones that passed
The match is left out of training, and so are the two test matches. Nothing new is fitted: this only finds moments worth a person's explanation."""
import json, sys
from pathlib import Path
import av, cv2, numpy as np
from pitchstate.calib import Calibration
from pitchstate.features import BASE
from pitchstate.predict import PLAYS
from training.history import Match, context, way
from training.play_inputs import match_data
from training.train_play import TE, load, predict, sub, train
m, h = int(sys.argv[1]), int(sys.argv[2]); OUT = Path("data/moments"); OUT.mkdir(exist_ok=True); import glob
if m in TE: sys.exit(f"{m} is a test match and is not read here")
L = load(sorted(glob.glob("data/pd_labels_*.npz"))); te = (L["m"] == m) & (L["h"] == h); nets = [train(sub(L, L["m"] != m), BASE, epochs=10, seed=s) for s in range(3)]; D = sub(L, te); P, R = (x.cpu().numpy() for x in predict(nets, D)); y = D["y"].cpu().numpy(); q = D["q"]; who = np.load(f"data/pd_labels_{m}_{h}.npz")["who"]
M = Match(m); att = np.load(f"data/plays_{m}_{h}.npz")["att"]; ids = M.ids[h]; shirt = M.H[h]["shirt"]; S = np.load(f"data/state_{m}_half.npz"); at = {int(t): i for i, t in enumerate(S["tick"])}; LD = match_data(m, h); cal = Calibration.load(f"data/cams/{m}.npz"); side = lambda j: ("Home", "Away")[int(M.H[h]["team"][j])]; name = lambda j: f"{side(j)} {int(shirt[j])}"
def spot(f, j):
    i = at.get(int(f / 2.5)); p = S["P"][i, j] if i is not None else np.full(2, np.nan); return p if np.isfinite(p).all() else LD["P"][min(f, len(LD["P"]) - 1), j]
def checked(f, p):
    """The tracker saw this player all through the passage, agrees with the labels, and the ball was at their feet."""
    k = [at.get(int(g / 2.5)) for g in range(f - 50, f + 26, 5)]
    if None in k: return False
    V = S["P"][k, p]; ok = np.isfinite(V[:, 0]); d = np.linalg.norm(V - LD["P"][np.arange(f - 50, f + 26, 5), p], axis=1); b = [np.linalg.norm(S["ball"][at[t]] - S["P"][at[t], p]) for t in range(int(f / 2.5) - 5, int(f / 2.5) + 8) if t in at]
    return ok.mean() > .9 and ok[10] and np.nanmedian(d) < 1.2 and np.nanmax(d) < 2.2 and np.nanmin(b) < 1.3
surprise = -np.log(P[np.arange(len(y)), y] + 1e-4); left = {}
# one question per spell, on arrival; at least 45 s apart; at most two of each kind of play and one per player
use = [i for i in np.argsort(-surprise) if q[i, 5] == 1 and P[i].max() > .4 and q[i, 0] > 400 and q[i, 0] < len(LD["P"]) - 200 and abs(spot(q[i, 0], q[i, 1])[1]) < 33]; got = []
for i in use:
    if len(got) >= 24: break
    if any(abs(q[i, 0] - q[g, 0]) < 500 for g in got) or sum(q[i, 1] == q[g, 1] for g in got) >= 3 or sum(y[g] == y[i] for g in got) >= 5: continue
    if not checked(q[i, 0], q[i, 1]): continue
    got.append(i)
SAY = {"simple": "passed sideways or back", "forward": "passed forward", "through": "played a through ball", "long": "played a long ball", "keep": "kept the ball", "finish": "shot or crossed", "lose": "lost the ball or cleared it"}
WAY = {0: "sideways or back", 1: "forward", 3: "long", 5: "a shot or cross", 6: "a loss or clearance"}; items = []; got.sort(key=lambda i: q[i, 0]); url = f"data/st2/videos/{m}/{m}_panorama_{'1st' if h == 1 else '2nd'}_half.mp4"
if sys.argv[3] == "look":
    T = []
    for n, i in enumerate(got):
        f, p = int(q[i, 0]), int(q[i, 1]); u = cal.to_pixel(spot(f, p)[None])[0]; z = float(cal.scale(spot(f, p)[None])[0]); ci = av.open(url); v = ci.streams.video[0]; v.thread_type = "AUTO"; ci.seek(int((v.start_time or 0) + (f - 30) / 25 / v.time_base), stream=v); w = int(z * 2.6) + 10
        for fr in ci.decode(v):
            if int(round(float((fr.pts - (v.start_time or 0)) * v.time_base) * 25)) >= f: im = np.pad(fr.to_ndarray(format="bgr24"), ((w, w), (w, w), (0, 0))); break
        ci.close(); cx, cy = int(u[0]) + w, int(u[1] - z * .8) + w; c = cv2.resize(im[cy - w:cy + w, cx - w:cx + w], (300, 300)); k = 150 / w; cv2.ellipse(c, (150, 150 + int(z * .8 * k)), (int(z * .6 * k), int(z * .22 * k)), 0, 0, 360, (40, 220, 255), 2); cv2.putText(c, f"{n} {name(p)} {M.role.get(ids[p], '')}", (5, 20), 0, .6, (255, 255, 255), 2); cv2.putText(c, f"{f // 1500}:{f // 25 % 60:02d} {PLAYS[y[i]]} {P[i, y[i]]:.0%} vs {PLAYS[P[i].argmax()]}", (5, 292), 0, .48, (255, 255, 255), 1); T.append(c)
    T += [np.zeros((300, 300, 3), np.uint8)] * (-len(T) % 6); cv2.imwrite(str(OUT / "look.jpg"), np.vstack([np.hstack(T[a:a + 6]) for a in range(0, len(T), 6)])); print(len(got), "candidates"); sys.exit()
got = [got[int(a)] for a in sys.argv[4].split(",")]
for n, i in enumerate(got):
    f, p, o, rec = (int(v) for v in q[i, :4]); c, r = context(M, h, f, ids[p], {}, att); a, b = c["the attack so far"], c["the player so far today"]; s = c["score and clock"]; ld = c["running load"]; E = [e for e in M.ev if e[1] == ids[p] and e[0] <= M.off[h] + f - 1]; w = [WAY[way(e[3])] for e in E if way(e[3]) in WAY]; tired = f"{ld[0]:.1f} km run so far, {ld[2]:.0f} m in the last 5 minutes, {ld[4]:.0f} m of that at sprint speed"; pairs = sorted(r["pair"].items(), key=lambda v: -v[1])[:3]; nm = lambda k: name(ids.index(k)) if k in ids else "a substitute"
    t = R[i].argsort()[::-1][:3]; goal = "level" if s[0] == 0 else f"{'ahead' if s[0] > 0 else 'behind'} by {abs(int(s[0]))}"
    items.append(dict(id=f"{m}-{h}-{f}", clip=f"{n + 1}.mp4", time=f"{f // 1500}:{f // 25 % 60:02d}", file=url, player=name(p), role=M.role.get(ids[p], "unknown"), did=SAY[PLAYS[o]] + (f", to {name(rec)}" if rec >= 0 else ""), failed=bool(q[i, 7]),
        chance=round(float(P[i, o]), 3), expected=[[PLAYS[k], round(float(P[i, k]), 2)] for k in np.argsort(-P[i])[:3]], receivers=[[name(who[i, k]), round(float(R[i, k]), 2)] for k in t if who[i, k] >= 0],
        facts=[["Score and Clock", f"Minute {f // 1500 + 1} of half {h}, {goal}. Their team made {s[4]:.0%} of the passes in the last 5 minutes."],
               ["This Attack", f"{a[0]} pass{'es' if a[0] != 1 else ''} by {a[9]} player{'s' if a[9] != 1 else ''} over {a[1]:.0f} seconds, {'moving the ball ' + format(abs(a[2]), '.0f') + ' m ' + ('forward' if a[2] > 0 else 'back') if abs(a[2]) >= 1 else 'with no gain in ground'}." + (f" The ball came from {nm(r['back'])}." if r["back"] else "") if a[0] else "The ball had just been won or put back into play."],
               ["This Player Today", (f"{len(w)} earlier plays. The latest were {', '.join(w[-5:])}. " if w else "No earlier plays. ") + (f"Passes most to {', '.join(f'{nm(k)} ({v})' for k, v in pairs)}. " if pairs else "") + ("Their last pass went wrong." if b[8] == 1 else "")],
               ["Running", tired + "."]]))
    x0, y0 = cal.to_pixel(spot(f, p)[None])[0]; W, H = 1400, 700; vw, vh = cal.size; x = int(np.clip(x0 - W / 2, 0, vw - W)) // 2 * 2; yy = int(np.clip(y0 - H * .55, 0, vh - H)) // 2 * 2; f0, f1 = f - 150, f + 100
    ci = av.open(url); v = ci.streams.video[0]; v.thread_type = "AUTO"; ci.seek(int((v.start_time or 0) + (f0 - 40) / 25 / v.time_base), stream=v); co = av.open(str(OUT / f"{n + 1}.mp4"), "w"); vo = co.add_stream("libx264", rate=25); vo.width, vo.height, vo.pix_fmt = W, H, "yuv420p"; vo.options = {"crf": "21", "preset": "fast"}
    for fr in ci.decode(v):
        k = int(round(float((fr.pts - (v.start_time or 0)) * v.time_base) * 25))
        if k < f0: continue
        if k > f1: break
        im = fr.to_ndarray(format="bgr24")[yy:yy + H, x:x + W].copy(); pp = spot(k, p)
        if np.isfinite(pp).all(): u = cal.to_pixel(pp[None])[0]; z = float(cal.scale(pp[None])[0]); cv2.ellipse(im, (int(u[0] - x), int(u[1] - yy)), (int(z * .75) + 5, int(z * .28) + 3), 0, 0, 360, (40, 220, 255), 2, cv2.LINE_AA)
        for pk in vo.encode(av.VideoFrame.from_ndarray(im, format="bgr24")): co.mux(pk)
        if k == f: cv2.imwrite(str(OUT / f"{n + 1}.jpg"), im)
    [co.mux(pk) for pk in vo.encode()]; co.close(); ci.close(); print(items[-1]["time"], items[-1]["player"], items[-1]["role"], items[-1]["did"], "| expected", items[-1]["expected"], flush=True)
json.dump(items, open(OUT / "items.json", "w"), indent=1)
