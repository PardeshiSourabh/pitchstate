"""A local page for checking body direction by hand. Nothing leaves this computer.

  prepare:  label_facing.py prepare      picks 300 players from the two test matches
  serve:    label_facing.py serve        opens on http://127.0.0.1:8795
  score:    label_facing.py score [FILE] compares the network with the labels
The page never shows the network's answer, so it cannot influence the labels.
"""
import base64, json, sys, http.server
from pathlib import Path
import numpy as np
D = Path("data/facing"); N = 300; OUT = D / "labels.json"
def prepare():
    import cv2, torch
    from pitchstate.calib import Calibration
    from pitchstate.nets import DirectionNet
    from training.align_clips import boxes
    D.mkdir(exist_ok=True, parents=True); rng = np.random.default_rng(11); items = []; net = DirectionNet().cuda().eval(); net.load_state_dict(torch.load(sys.argv[2] if len(sys.argv) > 2 else "data/dir_v2.pt"))
    for m in ("128057", "132831"):
        z = np.load(f"data/crops_{m}.npz"); X, M = z["X"], z["M"]; sp = np.hypot(M[:, 5], M[:, 6]); ok = M[:, 8] < .35; pick = []
        for lo, hi, n in ((0, .7, 60), (.7, 3, 60), (3, 12, 30)): k = np.flatnonzero(ok & (sp >= lo) & (sp < hi)); pick += list(rng.choice(k, n, replace=False))   # mostly players who are not running: that is where speed cannot help
        with torch.inference_mode(): o = net(torch.from_numpy(X[pick]).cuda().permute(0, 3, 1, 2).float() / 255).cpu().numpy()
        B = boxes(m); cap = cv2.VideoCapture(f"data/st2/mot/clips/{m}.mp4"); want = {}
        for i, p in enumerate(pick): want.setdefault(int(M[p, 0]), []).append((i, p))
        for f in range(max(want) + 1):
            cap.grab()
            for i, p in want.get(f, []):
                im = cv2.copyMakeBorder(cap.retrieve()[1], 200, 200, 200, 200, cv2.BORDER_REPLICATE); x, y, w, h = B[f, int(M[p, 1])]; r = int(h * .95); u, v = int(x + w / 2) + 200, int(y + h / 2) + 200; c = cv2.resize(im[v - r:v + r, u - r:u + r], (360, 360), interpolation=cv2.INTER_CUBIC)
                items.append(dict(match=m, frame=f, height=round(float(h)), speed=round(float(sp[p]), 2), move=float(np.angle(np.exp(1j * (np.arctan2(M[p, 6], M[p, 5]) - M[p, 7])))), guess=float(np.arctan2(o[i, 1], o[i, 0])), length=float(np.hypot(*o[i])), jpg=base64.b64encode(cv2.imencode(".jpg", c, [1, 88])[1]).decode()))
    rng.shuffle(items); json.dump(items, open(D / "items.json", "w")); print(len(items), "players ready")
PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Which Way Is the Player Facing</title><style>
body{margin:0;background:#fbfaf7;color:#1c1b19;font:16px/1.5 system-ui,sans-serif}main{max-width:860px;margin:0 auto;padding:28px 20px}h1{font:450 30px/1.2 Georgia,serif;margin:0 0 6px}.row{display:grid;grid-template-columns:360px 1fr;gap:32px;margin-top:20px;align-items:center}img{width:360px;height:360px;border-radius:4px;background:#ddd}svg{width:100%;max-width:340px;cursor:crosshair;touch-action:none}button{font:inherit;background:none;border:1px solid #d5d0c3;border-radius:4px;padding:8px 14px;cursor:pointer}button:hover,button:focus-visible{border-color:#430107;color:#430107}p{margin:6px 0}.b{display:flex;gap:12px;margin-top:18px;flex-wrap:wrap}@media(max-width:760px){.row{grid-template-columns:1fr}img{width:100%;height:auto}}</style>
<main><h1>Which Way Is the Player Facing?</h1><p>Look at the player in the middle. Click the circle where their chest points, as if you were looking down on them: top is away from the camera, bottom is towards it.</p><p id=n>&nbsp;</p><div class=row><img id=i alt="Player to judge"><svg id=s viewBox="-120 -120 240 240"><circle r=92 fill="#f4f2ec" stroke="#b9b4a7" stroke-width=2 /><circle r=5 fill="#1c1b19"/><text y=-102 text-anchor=middle font-size=13>Away From Camera</text><text y=114 text-anchor=middle font-size=13>Towards Camera</text><line id=l stroke="#430107" stroke-width=4 stroke-linecap=round /></svg></div><div class=b><button id=c>Cannot Tell (Space)</button><button id=u>Go Back (Backspace)</button></div></main><script>
let A=[],L={},k=0;const $=x=>document.getElementById(x);async function go(){[A,L]=await(await fetch('/data')).json();k=A.findIndex((_,j)=>!(j in L));if(k<0)k=A.length;show()}
function show(){if(k>=A.length){$('n').textContent='All done. Thank you. You can close this page.';return}$('i').src='data:image/jpeg;base64,'+A[k];$('n').textContent='Player '+(k+1)+' of '+A.length+'. Your answers are saved as you go.';const v=L[k];['x2','y2'].forEach((q,j)=>$('l').setAttribute(q,v==null?0:88*(j?-Math.cos(v):Math.sin(v))))}
async function put(v){if(k>=A.length)return;L[k]=v;await fetch('/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify([k,v])});k++;show()}
$('s').onclick=e=>{const p=new DOMPoint(e.clientX,e.clientY).matrixTransform($('s').getScreenCTM().inverse());put(Math.atan2(p.x,-p.y))};$('c').onclick=()=>put(null);$('u').onclick=()=>{if(k>0){k--;show()}};onkeydown=e=>{if(e.key==' '){e.preventDefault();put(null)}if(e.key=='Backspace'){e.preventDefault();$('u').click()}};go()</script>"""
class H(http.server.BaseHTTPRequestHandler):
    def _s(self, b, t): self.send_response(200); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/data": self._s(json.dumps([[a["jpg"] for a in json.load(open(D / "items.json"))], json.loads(OUT.read_text()) if OUT.exists() else {}]).encode(), "application/json")
        else: self._s(PAGE.encode(), "text/html; charset=utf-8")
    def do_POST(self):
        if self.headers.get("Origin") not in (None, "http://127.0.0.1:8795", "http://localhost:8795"): self.send_error(403); return
        k, v = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 200))); L = json.loads(OUT.read_text()) if OUT.exists() else {}; L[str(int(k))] = None if v is None else float(v); OUT.write_text(json.dumps(L)); self._s(b"{}", "application/json")
    def log_message(self, *a): pass
def score(path=OUT):
    A = json.load(open(D / "items.json")); L = json.load(open(path)); k = [int(i) for i, v in L.items() if v is not None]; e = np.degrees(np.abs(np.angle(np.exp(1j * np.array([A[i]["guess"] - L[str(i)] for i in k]))))); c = np.array([A[i]["length"] for i in k]); s = np.array([A[i]["speed"] for i in k]); print(f"{len(k)} labelled, {len(L) - len(k)} could not be told | median {np.median(e):.0f} degrees, within 30: {np.mean(e < 30):.0%}"); [print(f"   {n}: {np.mean(e[q] < 30):.0%} of {q.sum()}") for n, q in (("standing", s < .7), ("walking", (s >= .7) & (s < 3)), ("running", s >= 3))]; o = np.argsort(c); [print(f"   sureness {c[j].min():.0f} to {c[j].max():.0f}: {np.mean(e[j] < 30):.0%}") for j in np.array_split(o, 4)]; return e, c
if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare()
    elif sys.argv[1] == "score": score(*sys.argv[2:3])
    else: print("http://127.0.0.1:8795"); http.server.ThreadingHTTPServer(("127.0.0.1", 8795), H).serve_forever()
