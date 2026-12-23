"""Run one heavy job safely. Usage: python3 training/guard.py GIGABYTES LOGNAME command...

On WSL a single out-of-memory kill makes systemd stop every program in the session. So the kernel must never get
that far: this watches the job four times a second and ends it itself at its limit, or when the machine has under
3 GB free. A lock allows one heavy job at a time, and the job runs outside the session's own scope.
"""
import fcntl, os, signal, subprocess, sys, time
FLOOR = 3.0
def available(): return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
def group_rss(pg):
    n = 0
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            if int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[2]) == pg: n += sum(int(l.split()[1]) for l in open(f"/proc/{p}/status") if l.startswith(("RssAnon", "RssShmem")))
        except (OSError, IndexError, ValueError): pass
    return n / 2**20
def main():
    limit, name, cmd = float(sys.argv[1]), sys.argv[2], sys.argv[3:]
    if "GUARD_INNER" not in os.environ:
        os.makedirs("data/logs", exist_ok=True); os.execvp("systemd-run", ["systemd-run", "--user", "--quiet", "--collect", "--wait", "--pipe", "--same-dir", "-p", "OOMPolicy=continue", "--setenv=GUARD_INNER=1", f"--setenv=PYTHONPATH={os.getcwd()}", f"--setenv=PATH={os.environ['PATH']}", f"--setenv=OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '4')}", sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
    lock = open("data/.heavy.lock", "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: sys.exit("another heavy job is running")
    if available() < limit + FLOOR: sys.exit(f"not started: {available():.1f} GB free, needs {limit + FLOOR:.0f}")
    log = open(f"data/logs/{name}.log", "w"); j = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True); top, why = 0.0, None
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(j.pid, signal.SIGKILL))
    while j.poll() is None:
        r, a = group_rss(j.pid), available(); top = max(top, r)
        if r > limit or a < FLOOR: why = f"stopped by the guard: job {r:.1f} GB (limit {limit:.0f}), machine {a:.1f} GB free"; os.killpg(j.pid, signal.SIGKILL); j.wait(); break
        time.sleep(.25)
    print(open(log.name).read()[-6000:], end=""); print(why or f"finished with code {j.returncode}", f"| peak {top:.1f} GB", flush=True); sys.exit(1 if why else j.returncode)
if __name__ == "__main__": main()
