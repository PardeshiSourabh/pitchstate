"""Play a match at true speed through every service and time each update.

  live_run.py MATCH SECONDS [--break] [--keep OBS.npz]
  --break kills each service once and restarts it; --keep saves what the live perception stage sent
Needs Redis on REDIS_URL. Writes data/live_MATCH.json.
"""
import json, os, signal, subprocess, sys, time
import numpy as np
from pitchstate.bus import Bus
from pitchstate.clock import now as clock
m, secs, brk = sys.argv[1], float(sys.argv[2]), "--break" in sys.argv; bus = Bus(); env = dict(os.environ, MATCH=m, PYTHONPATH=os.getcwd(), OMP_NUM_THREADS="3"); os.makedirs("data/logs", exist_ok=True)
for k in ("obs", "state", "play", "preview", "snapshot", "anchor", "recorded"): bus.r.delete(f"{k}:{m}")
procs = {}; wait = []; said = 0
def start(n):
    cmd = [sys.executable, "-m", f"services.{n}"] if n != "api" else [sys.executable, "-m", "uvicorn", "services.api:app", "--port", "8100", "--log-level", "warning"]; procs[n] = subprocess.Popen(cmd, env=env, stdout=open(f"data/logs/live_{n}.log", "a"), stderr=subprocess.STDOUT)
keep = sys.argv[sys.argv.index("--keep") + 1] if "--keep" in sys.argv else None; keeper = subprocess.Popen([sys.executable, "eval/keep_obs.py", m, keep], env=env) if keep else None
for n in ("state", "predict", "record", "api"): open(f"data/logs/live_{n}.log", "w").close(); start(n)
open("data/logs/live_perceive.log", "w").close(); time.sleep(4); start("perceive"); D, T, W, gaps, info, arr = [], [], [], [], [], {}; a = b = b"0"; t0 = None; events = 0; plan = []; back = {}; smi = 0
if brk: plan = [(40, "state"), (70, "predict"), (100, "perceive"), (140, "record")]
while True:
    for i, s in bus.read(f"state:{m}", a, block=50, count=100):
        a = i
        if "tick" in s: arr[s["tick"]] = s["arrived"]; gaps += [s["tick"]] if s["gap"] else []; events += len(s["events"])
    end = False
    for i, p in bus.read(f"play:{m}", b, block=50, count=100):
        b = i
        if p.get("end"): end = True; continue
        wait.append(p)
    ready = [p for p in wait if p["tick"] in arr]; wait = [p for p in wait if p["tick"] not in arr]        # a prediction can be read before its state
    for p in ready: t0 = t0 or clock(); D.append(p["sent"] - arr[p["tick"]]); T.append(p["tick"]); W.append(p["sent"])
    now = clock()
    if plan and t0 and now - t0 > plan[0][0]: n = plan.pop(0)[1]; procs[n].send_signal(signal.SIGKILL); procs[n].wait(); print(f"{now - t0:.0f} s: killed {n}", flush=True); time.sleep(3); start(n); back[n] = now - t0
    if now - smi > 5: smi = now; q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,utilization.decoder", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(","); info.append([float(x) for x in q])
    if t0 and len(T) - said >= 3000: said = len(T); print(f"{now - t0:.0f} s in, {len(T)} updates, typical delay {np.median(D[-600:]):.2f} s", flush=True)
    dead = [n for n, p in procs.items() if p.poll() not in (None, 0)]
    if dead: print("stopped unexpectedly:", dead, flush=True); failed = True; break
    if end or (t0 and now - t0 > secs): break
    if t0 is None and now - (globals().setdefault("T0", now)) > 150: print("nothing arrived"); break
time.sleep(3); keeper and (keeper.send_signal(signal.SIGTERM), keeper.wait(120)); [p.send_signal(signal.SIGTERM) for p in procs.values()]; [p.wait(20) for p in procs.values()]
D, W, T = np.array(D), np.array(W), np.array(T); info = np.array(info); own = D                            # counted from the arrival of the moment described, not of the newest frame
r = dict(match=m, seconds=float(W[-1] - W[0]), updates=len(T), expected=int(T[-1] - T[0] + 1), per_second=round(len(T) / (W[-1] - W[0]), 2), missing=int(T[-1] - T[0] + 1 - len(set(T))), repeated=int(len(T) - len(set(T))), gap_ticks=len(set(gaps)), delay_typical=round(float(np.median(own)), 3), delay_95=round(float(np.percentile(own, 95)), 3), delay_99=round(float(np.percentile(own, 99)), 3), delay_max=round(float(own.max()), 2), over_2s=round(float(np.mean(own > 2)), 5), gpu_memory_mb=float(info[:, 0].max()), gpu_busy=float(np.median(info[:, 1])), events=events, restarted=back)
r["completed"] = "failed" not in globals(); json.dump(r, open(f"data/live_{m}{'_break' if brk else ''}.json", "w"), indent=1); np.savez(f"data/live_{m}{'_break' if brk else ''}.npz", delay=own, tick=T); print(json.dumps(r, indent=1)); sys.exit(0 if r["completed"] else 1)
