"""A local page of real decisions to explain. Nothing leaves this computer. Opens on http://127.0.0.1:8796"""
import http.server, json, re
from pathlib import Path
PAGE = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Why Did They Do That</title><style>
body{margin:0;background:#fbfaf7;color:#1c1b19;font:16px/1.5 system-ui,sans-serif}main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}h1,h2{font-weight:450;font-family:Georgia,serif;margin:0}h1{font-size:30px}h2{font-size:22px;margin-top:22px}p{margin:8px 0}video{width:100%;aspect-ratio:2;background:#111;border-radius:4px;display:block;margin-top:14px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:0 40px}dl{margin:8px 0}dl div{border-top:1px solid #ddd8ca;padding:8px 0;min-height:98px}dt{color:#5d594f}dd{margin:0}.soft{color:#5d594f}textarea{width:100%;box-sizing:border-box;height:120px;font:inherit;padding:10px;border:1px solid #cfc9b9;border-radius:4px;background:#fff;margin-top:8px}button{font:inherit;background:none;border:1px solid #cfc9b9;border-radius:4px;padding:8px 14px;margin:12px 10px 0 0;cursor:pointer;color:inherit}button:hover:enabled,button:focus-visible{border-color:#430107;color:#430107;outline:none}button:disabled{color:#8b8678}#did{min-height:78px}@media(max-width:760px){.cols{grid-template-columns:1fr}dl div{min-height:122px}#did{min-height:104px}}</style>
<main><h1>Why Did They Do That?</h1><p>The ringed player is about to get the ball. The clip stops as it arrives, so you can decide what you would do. Then play on and write down why you think they chose what they did.</p><p id=n class=soft>&nbsp;</p><video id=v controls muted playsinline></video><button id=start>Watch From the Start</button><button id=on>See What Happened</button><div id=did></div><div class=cols><div><h2>What Was Known</h2><dl id=f></dl></div><div><h2>Your Explanation</h2><p class=soft>What mattered here? What would you need to know to have seen it coming? Is the marked play wrong?</p><textarea id=t aria-label="Your explanation"></textarea><p id=s class=soft>&nbsp;</p><button id=b>Previous</button><button id=x>Next</button><p id=end class=soft style='visibility:hidden'>That was the last one. Your answers are saved.</p></div></div></main><script>
let A=[],W={},k=0,armed=true,timer;const $=i=>document.getElementById(i),P={simple:'pass sideways or back',forward:'pass forward',through:'play a through ball',long:'play a long ball',keep:'keep the ball',finish:'shoot or cross',lose:'lose it or clear it'},STOP=6;
const pc=v=>v<.01?'under 1%':Math.round(v*100)+'%';
function show(){const a=A[k];armed=true;$('v').src='/clip/'+a.clip;$('v').currentTime=0;$('n').textContent=`Moment ${k+1} of ${A.length}. ${a.player} (${a.role}), ${a.time} into the first-half video.`;$('did').innerHTML='';$('f').replaceChildren(...a.facts.map(([h,d])=>{const e=document.createElement('div'),t=document.createElement('dt'),q=document.createElement('dd');t.textContent=h;q.textContent=d;e.append(t,q);return e}));$('t').value=W[a.id]||'';$('s').textContent=W[a.id]?'Saved.':'\\u00a0';$('b').disabled=k==0;$('x').disabled=k==A.length-1;$('end').style.visibility=k==A.length-1?'visible':'hidden'}
function reveal(){const a=A[k];const p=document.createElement('p'),q=document.createElement('p');p.textContent=`${a.player} ${a.did}${a.failed?', and it did not reach a teammate':''}.`;q.className='soft';q.textContent='From positions and speed alone, the model expected: '+a.expected.map(([n,v])=>`${P[n]} ${pc(v)}`).join(', ')+`. It gave the actual choice ${pc(a.chance)}.`;$('did').replaceChildren(p,q)}
$('v').ontimeupdate=()=>{if(armed&&$('v').currentTime>=STOP){$('v').pause();armed=false}};$('start').onclick=()=>{armed=true;$('v').currentTime=0;$('v').play()};$('on').onclick=()=>{armed=false;reveal();if($('v').currentTime<STOP)$('v').currentTime=STOP;$('v').play()};
async function save(){const a=A[k],v=$('t').value;W[a.id]=v;const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify([a.id,v])});if(A[k]===a)$('s').textContent=r.ok?'Saved.':'Not saved. Is the page still running?'}
$('t').oninput=()=>{clearTimeout(timer);$('s').textContent='Saving.';timer=setTimeout(save,500)};const go=async d=>{clearTimeout(timer);if($('t').value!==(W[A[k].id]||''))await save();k+=d;show()};$('b').onclick=()=>go(-1);$('x').onclick=()=>go(1);
fetch('/data').then(r=>r.json()).then(d=>{[A,W]=d;show()})</script>"""
class H(http.server.BaseHTTPRequestHandler):
    def _s(self, b, t, code=200, **h): self.send_response(code); [self.send_header(k.replace("_", "-"), v) for k, v in dict(Content_Type=t, Content_Length=str(len(b)), Accept_Ranges="bytes", Cache_Control="no-store", **h).items()]; self.end_headers(); self.wfile.write(b)
    def _answers(self): p = self.server.folder / "answers.json"; return json.loads(p.read_text()) if p.exists() else {}
    def do_GET(self):
        c = re.fullmatch(r"/clip/(\w+\.(mp4|jpg))", self.path); D = self.server.folder
        try:
            if c and (D / c[1]).exists():
                b = (D / c[1]).read_bytes(); r = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")); t = dict(mp4="video/mp4", jpg="image/jpeg")[c[2]]
                if r: i = int(r[1]); j = min(int(r[2] or len(b) - 1), len(b) - 1); self._s(b[i:j + 1], t, 206, Content_Range=f"bytes {i}-{j}/{len(b)}")
                else: self._s(b, t)
            elif self.path == "/data": self._s(json.dumps([json.loads((D / "items.json").read_text()), self._answers()]).encode(), "application/json")
            elif self.path == "/": self._s(self.server.page.encode(), "text/html; charset=utf-8")
            else: self.send_error(404)
        except (BrokenPipeError, ConnectionResetError): pass
    def do_POST(self):
        port = self.server.server_address[1]
        if self.headers.get("Origin") not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"): self.send_error(403); return
        k, v = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 40000))); L = self._answers(); L[str(k)[:40]] = v if isinstance(v, dict) else str(v); T = self.server.folder / "answers.tmp"; T.write_text(json.dumps(L, indent=1, ensure_ascii=False)); T.replace(T.with_suffix(".json")); self._s(b"{}", "application/json")
    def log_message(self, *a): pass
def serve(folder, page, port): s = http.server.ThreadingHTTPServer(("127.0.0.1", port), H); s.folder, s.page = Path(folder), page; print(f"http://127.0.0.1:{port}", flush=True); s.serve_forever()
if __name__ == "__main__": serve("data/moments", PAGE, 8796)
