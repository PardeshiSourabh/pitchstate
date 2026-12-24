"""Receptions to check by eye, on a local page. Nothing leaves this computer.
receptions_page.py make MATCH FOLDER FIRST LAST [COUNT] [SEED]   draws receptions at random from the surest ones and cuts a slow close-up of each
receptions_page.py serve      opens on http://127.0.0.1:8797
receptions_page.py results    how often each statement was judged right"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import av, cv2, numpy as np
from scipy.ndimage import gaussian_filter1d
from eval.moments_page import serve
from eval.touches_check import who_is_who
from eval.tracking import truth
from pitchstate.bodies import FPS
from pitchstate.calib import Calibration
from pitchstate.spells import stretch
OUT, STEP, SURE, TALL = Path("data/receptions"), 1500, .8, 1.75      # TALL: a player's height in metres, to turn picture size into distance

def one(a):
    m, folder, lo, hi = a; S, C, T, F, Z = stretch(folder, Calibration.load(f"data/cams/lines/{m}.npz"), lo, hi); out = []
    if not T: return out
    G = truth(m, "half"); z = G["z"]
    def name(k, f): return next((f"{('Home', 'Away')[int(z['team'][j])]} {int(z['shirt'][j])}" for j, (q, _) in who_is_who(G, T, f).items() if q == k), "") if k >= 0 else ""
    for s in S:
        if s["received"] < SURE or not s["arrives"]: continue
        f = s["t"] * FPS; t = T[s["track"]]; a = int(max(f - 60, s["sent"] * FPS - 10, F[0], t["frame"][0] - 4)); b = int(min(f + np.clip(np.nan_to_num(s["next_in"], nan=1.0) * FPS + 12, 32, 50), F[-1])); n = np.arange(a, b + 1); box = np.stack([np.interp(n, t["frame"], t["box"][:, i]) for i in range(4)], 1); i = n - F[0]
        out.append(dict({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}, frame=f, frames=n.tolist(), box=box.tolist(), size=float(np.median(t["h"])), ball=Z[i, :2].tolist(), who=name(s["track"], int(f)), passer=name(s["came_from"], int(s["sent"] * FPS)), rival_name=name(s["rival"], int(f)), own_pass=None if min(T[s["came_from"]]["side"], s["side"]) < 0 else bool(T[s["came_from"]]["side"] == s["side"])))
    return out

def place(a, words): b, hand = abs(a), "right" if a > 0 else "left"; return words[0] if b < 25 else f"{words[1]} {hand}" if b < 65 else f"{words[2]} {hand}" if b < 115 else f"{words[3]} {hand}" if b < 155 else words[4]
def pace(v): return f"{v:.0f} metre{'' if round(v) == 1 else 's'} a second"
def asked(u, v):
    """What a pass asked of its receiver. u: how fast they were going away from the passer when it was sent, v: how fast they then had to go to meet it."""
    return ("was played ahead of them" if u > -1 else "made them turn and run after it" if v > 1 else "let them slow down and wait for it") if v > u else "made them come for it" if u <= 1 else "was short and made them come back for it" if v < -1 else "was short of their run"
def say(s, speeds):
    """What the measurements claim, in words. One line for each thing to judge."""
    known = lambda v: v is not None and np.isfinite(v); harder = int(round(10 * np.mean(np.array(speeds) < s["in_speed"]))); face = "" if s["facing_sure"] > .15 else " Which way they faced was hard to read."
    way = f"in the air, at a height of about {s['height']:.1f} m" if s["height"] > .45 else "just after a bounce" if known(s["since_bounce"]) and s["since_bounce"] < .5 else "low, out of the air" if s["in_flying"] else "along the ground"; came = (f"{s['passer'] or 'Somebody'} sent it from {s['travelled']:.0f} m away." if s["followed"] else f"Pitchstate lost sight of the ball on its way. The last touch it saw before was by {s['passer'] or 'somebody'}, {s['travelled']:.0f} m away.") + ("" if s["from_sure"] >= .8 else f" It is only {s['from_sure']:.0%} sure of that." if not s["followed"] else f" Pitchstate is only {s['from_sure']:.0%} sure of who sent it.") + f" It arrived {way}, at about {pace(s['in_speed'])}" + (f", harder than {harder} in 10 of the passes here" if 0 < harder < 10 else "") + "."
    if known(s["in_side"]): came += " It came from " + place(s["in_side"], ("straight ahead", "ahead on the", "their", "behind on the", "straight behind")) + "." + face
    if s["own_pass"] is None: weight = "Not judged, because Pitchstate could not tell which team the passer plays for."
    elif not s["own_pass"]: weight = "Not judged, because the ball did not come from a teammate."
    elif known(s["hurry"]):
        u, h = s["run_on"], s["hurry"]; moving = lambda v: f"running away from the passer at {pace(v)}" if v > 1 else f"coming towards the passer at {pace(-v)}" if v < -1 else "holding their distance from the passer"
        weight = f"When it was sent, they were {moving(u)}. " + ("They kept that up until it reached them, so it suited their run." if abs(h) < 1 else f"Until it reached them they were, on average, {moving(u + h)}, so it " + (asked(u, u + h) + ".") if moving(u) != moving(u + h) else "It asked for a small change of pace.") + (f" It also took them to the side, by {pace(abs(s['aside']))}." if abs(s["aside"]) > 1.5 else "")
    else: weight = "Not known."
    limb = f"The {s['part']}." if not s["foot"] else f"The {s['foot']} {s['part']}. Pitchstate is {s['foot_sure']:.0%} sure of left or right." if s["foot_sure"] > .6 else f"A {s['part']}. Pitchstate cannot tell left from right here."
    d = float(np.hypot(*s["first"])); away = "They sent it away with this touch. " if s["touches"] == 1 and s["out_speed"] > 4 else ""
    went = "The next touch came at once, so there is no telling where this one was meant to send it." if s["first_time"] < .15 else away + ("It stayed where it was" if d < .3 else f"It went {d:.1f} m " + (place(s["out_side"], ("straight ahead", "ahead and to the", "to their", "back and to the", "straight back")) if known(s["out_side"]) else "")) + (f" in the {s['first_time']:.1f} s before the next touch." if s["first_time"] < .45 else " in the next half second.")
    if known(s["kept_0.5"]) and not away: went += f" Half a second on it was {s['kept_0.5']:.1f} m from them."
    if s["rival"] >= 0 and known(s["rival_gap"]):
        g, e = s["rival_closing"], s["away_from_rival"]; near = f"{s['rival_name'] or 'An opponent'} was nearest, {s['rival_gap']:.0f} m away, " + place(s["rival_side"], ("straight ahead", "ahead on the", "on their", "behind on the", "straight behind")) + (", closing in at " + pace(g) if known(g) and g > .7 else ", moving away" if known(g) and g < -.7 else ", keeping their distance") + "."
        near += (" The touch took the ball away from them." if e > .4 else " The touch took the ball towards them." if e < -.4 else " The touch took the ball neither towards nor away from them.") if known(e) else ""
    else: near = "No opponent was found nearby."
    return [["touch", "First Touch", f"{s['who'] or 'The ringed player'} touched it first when the film stops."], ["came", "How It Came", came], ["weight", "Weight of the Pass", weight], ["foot", "What They Used", limb], ["went", "Where It Went", went], ["near", "Pressure", near]]

def film(v, s, path, tall=480):
    """Two views side by side: 20 m of play around the player, and the player close up. The film stops for a moment at the first touch."""
    n = np.array(s["frames"]); B = np.array(s["box"]); Z = np.array(s["ball"], float); m = s["size"] / TALL; foot = np.stack([gaussian_filter1d((B[:, 0] + B[:, 2]) / 2, 3, mode="nearest"), gaussian_filter1d(B[:, 3], 3, mode="nearest")], 1); k = int(np.abs(n - s["frame"]).argmin()); far = Z[np.isfinite(Z[:, 0])]; c = foot[k] + (np.clip(far[0] - foot[k], -5 * m, 5 * m) if len(far) else 0); q1, q2 = tall / (10 * m), tall / (2.9 * m)
    co = av.open(str(path), "w"); vo = co.add_stream("libx264", rate=25); e = vo.codec_context; e.width, e.height, e.pix_fmt, e.options = 3 * tall, tall, "yuv420p", {"crf": "19", "preset": "fast"}; v.set(cv2.CAP_PROP_POS_FRAMES, int(n[0]))
    for i in range(len(n)):
        ok, im = v.read()
        if not ok: break
        views = []
        for q, (x, y), w in ((q1, c - [0, .9 * m], 2 * tall), (q2, foot[i] - [0, .85 * m], tall)):
            x0, y0 = x - w / 2 / q, y - tall / 2 / q; g = cv2.warpAffine(im, np.float32([[q, 0, -x0 * q], [0, q, -y0 * q]]), (w, tall), flags=cv2.INTER_CUBIC); at = lambda p: tuple(int(a) for a in ((np.asarray(p) - [x0, y0]) * q).round())
            if w > tall: cv2.ellipse(g, at(foot[i]), (int(.55 * m * q), int(.2 * m * q)), 0, 0, 360, (40, 220, 255), 1, cv2.LINE_AA)
            if np.isfinite(Z[i, 0]): cv2.circle(g, at(Z[i]), int(.2 * m * q), (40, 220, 255), 1, cv2.LINE_AA)
            views.append(g)
        g = np.hstack(views); g[:, 2 * tall - 1 : 2 * tall + 1] = 250
        for _ in range(10 if i == k else 1):
            for pk in vo.encode(av.VideoFrame.from_ndarray(g, format="bgr24")): co.mux(pk)
    [co.mux(pk) for pk in vo.encode()]; co.close()

def make(m, folder, lo, hi, count=12, seed=1):
    with Pool(7) as p: S = sum(p.map(one, [(m, folder, a, min(a + STEP, hi)) for a in range(lo, hi, STEP)], chunksize=1), [])
    pick = []; [pick.append(i) for i in np.random.default_rng(seed).permutation(len(S)) if len(pick) < count and sum(S[j]["who"] == S[i]["who"] for j in pick) < 2]; pick.sort(); speeds = [s["in_speed"] for s in S]; OUT.mkdir(parents=True, exist_ok=True); v = cv2.VideoCapture(f"data/st2/videos/{m}/{m}_panorama_1st_half.mp4"); items = []
    for i, j in enumerate(pick): s = S[j]; film(v, s, OUT / f"{i + 1}.mp4"); f = int(s["frame"]); items.append(dict(id=f"{m}-1-{f}", clip=f"{i + 1}.mp4", time=f"{f // 1500}:{f // 25 % 60:02d}", player=s["who"] or "The ringed player", chance=round(s["received"], 2), foot_sure=round(s["foot_sure"], 2), facts=say(s, speeds)))
    (OUT / "items.json").write_text(json.dumps(items, indent=1)); print(f"{len(S)} receptions at least {SURE:.0%} likely, {len(items)} drawn")

def results():
    I, A = json.loads((OUT / "items.json").read_text()), json.loads((OUT / "answers.json").read_text())
    for k, title, _ in I[0]["facts"]: a = [A[i["id"]].get(k) for i in I if i["id"] in A]; n = sum(x in ("right", "wrong") for x in a); print(f"{title:20s} right {sum(x == 'right' for x in a)} of {n}, could not tell {sum(x == 'unsure' for x in a)}")
    for i in I:
        a = A.get(i["id"], {}); bad = [t for k, t, _ in i["facts"] if a.get(k) == "wrong"]
        if bad or a.get("text"): print(f"{i['time']} {i['player']}: wrong {', '.join(bad) or 'nothing'}. {a.get('text', '')}")

PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>First Touches</title><style>
body{margin:0;background:#fbfaf7;color:#1c1b19;font:16px/1.5 system-ui,sans-serif}main{max-width:1200px;margin:0 auto;padding:28px 20px 60px}h1,h2{font-weight:450;font-family:Georgia,serif;margin:0}h1{font-size:30px}h2{font-size:22px;margin-top:26px}p{margin:8px 0;max-width:72ch}video{width:100%;aspect-ratio:3;background:#111;border-radius:4px;display:block;margin-top:14px}.soft{color:#5d594f}fieldset{border:0;border-top:1px solid #ddd8ca;margin:0;padding:10px 0;display:grid;grid-template-columns:170px 1fr 300px;gap:0 24px;align-items:start;min-height:52px}legend{display:contents}legend span{grid-column:1;font-family:Georgia,serif}.say{grid-column:2}.pick{grid-column:3;display:flex;gap:18px}label{cursor:pointer;white-space:nowrap}label:hover{color:#430107}input[type=radio]{accent-color:#430107;margin:0 6px 0 0}textarea{width:100%;box-sizing:border-box;height:96px;font:inherit;padding:10px;border:1px solid #cfc9b9;border-radius:4px;background:#fff;margin-top:8px}button{font:inherit;background:none;border:1px solid #cfc9b9;border-radius:4px;padding:8px 14px;margin:12px 10px 0 0;cursor:pointer;color:inherit}button:hover:enabled,button:focus-visible{border-color:#430107;color:#430107;outline:none}button:disabled{color:#8b8678}@media(max-width:860px){fieldset{grid-template-columns:1fr}legend span,.say,.pick{grid-column:1}.pick{margin-top:6px}}</style>
<main><h1>First Touches</h1><p>Pitchstate found these by itself and measured what is written below each film. They were drawn at random from the ones it is surest of, at most two for each player. Please say what it got right and wrong, so nothing learns from a mistake.</p><p id=n class=soft>&nbsp;</p><video id=v muted playsinline loop autoplay></video><button id=again>Watch Again</button><button id=pause>Pause</button><button id=back>One Frame Back</button><button id=on>One Frame On</button><button id=speed>Normal Speed</button><p class=soft>Left: the play around the player, who has a ring at their feet. Right: the same player close up. The small circle is where Pitchstate thinks the ball is. The film stops for a moment at the first touch.</p>
<h2>What Pitchstate Says Happened</h2><form id=f></form><button id=all>All of It Is Right</button><h2>What Does This First Touch Tell You?</h2><p class=soft>What did it set up, or spoil? Was it a good touch for this pass? Is something missing above that you looked at?</p><textarea id=t aria-label="What this first touch tells you"></textarea><p id=s class=soft>&nbsp;</p><button id=b>Previous</button><button id=x>Next</button><p id=end class=soft style='visibility:hidden'>That was the last one. Your answers are saved.</p></main><script>
let A=[],W={},k=0,timer,slow=true;const $=i=>document.getElementById(i),v=$('v'),O=[['right','Right'],['wrong','Wrong'],['unsure',"Can't Tell"]],mine=()=>W[A[k].id]||(W[A[k].id]={});
function rate(){v.playbackRate=slow?.35:1;$('speed').textContent=slow?'Normal Speed':'Slow Motion'}
function show(){const a=A[k],w=mine();v.src='/clip/'+a.clip;v.onloadeddata=()=>{rate();v.play()};$('pause').textContent='Pause';$('n').textContent=`Reception ${k+1} of ${A.length}. ${a.player}, ${a.time} into the first-half video.`;$('f').replaceChildren(...a.facts.map(([id,h,d])=>{const e=document.createElement('fieldset'),l=document.createElement('legend'),t=document.createElement('span'),q=document.createElement('div'),p=document.createElement('div');t.textContent=h;l.append(t);q.className='say';q.textContent=d;p.className='pick';p.append(...O.map(([val,word])=>{const m=document.createElement('label'),i=document.createElement('input');i.type='radio';i.name=id;i.value=val;i.checked=w[id]===val;i.onchange=()=>{mine()[id]=val;save()};m.append(i,word);return m}));e.append(l,q,p);return e}));$('t').value=w.text||'';$('s').textContent=Object.keys(w).length?'Saved.':'\\u00a0';$('b').disabled=k==0;$('x').disabled=k==A.length-1;$('end').style.visibility=k==A.length-1?'visible':'hidden'}
async function save(){const a=A[k];const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify([a.id,W[a.id]])}).catch(()=>({ok:false}));if(A[k]===a)$('s').textContent=r.ok?'Saved.':'Not saved. Is the page still running?'}
const step=d=>{v.pause();$('pause').textContent='Play';v.currentTime=Math.max(0,Math.min(v.duration-.02,v.currentTime+d/25))};$('back').onclick=()=>step(-1);$('on').onclick=()=>step(1);$('again').onclick=()=>{v.currentTime=0;v.play();$('pause').textContent='Pause'};$('pause').onclick=()=>{if(v.paused){v.play();$('pause').textContent='Pause'}else{v.pause();$('pause').textContent='Play'}};$('speed').onclick=()=>{slow=!slow;rate()};
$('all').onclick=()=>{A[k].facts.forEach(([id])=>mine()[id]='right');document.querySelectorAll('#f input[value=right]').forEach(i=>i.checked=true);save()};
$('t').oninput=()=>{mine().text=$('t').value;clearTimeout(timer);$('s').textContent='Saving.';timer=setTimeout(save,500)};const go=async d=>{clearTimeout(timer);if(Object.keys(mine()).length)await save();k+=d;show();scrollTo(0,0)};$('b').onclick=()=>go(-1);$('x').onclick=()=>go(1);
fetch('/data').then(r=>r.json()).then(d=>{[A,W]=d;show()})</script>"""
if __name__ == "__main__":
    a = sys.argv[1:] or ["serve"]
    if a[0] == "make": make(a[1], a[2], *map(int, a[3:]))
    elif a[0] == "results": results()
    else: serve(OUT, PAGE, 8797)
