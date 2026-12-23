"""Turn SoccerTrack v2 raw exports into compact arrays, one file per half, indexed by video frame (0-based).

Positions are centred metres: x right, y towards the camera. The source rounds to 1% of the pitch,
so a 0.6 s smoothing window is applied to player tracks.
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT = Path("data/st2"); OUT = Path("data/labels"); OUT.mkdir(parents=True, exist_ok=True)
MATCHES = ["117092", "117093", "118575", "118576", "118577", "118578", "128057", "128058", "132831", "132877"]
FR = re.compile(r'<frame matchTime="([^"]*)" frameNumber="(\d+)" eventPeriod="(\w+)" ballStatus="(\w+)"')
PL = re.compile(r'playerId="(\w+)" loc="\[([^,]+), ([^\]]+)\]"')

def meta(m):
    t = (ROOT / f"raw/{m}/{m}_tracker_box_metadata.xml").read_text()
    side = dict(re.findall(r'<team id="(\d+)"[^>]*side="(\w+)"', t))
    return {p: dict(shirt=s, pos=q, team=side[tm]) for p, s, q, tm in
            re.findall(r'<player id="(\d+)"[^>]*shirtNumber="(\d*)" position="(\w*)" teamId="(\d+)"', t)}

def parse(m):
    halves = {"FIRST_HALF": [], "SECOND_HALF": []}; cur = None
    with open(ROOT / f"raw/{m}/{m}_tracker_box_data.xml", encoding="utf-8") as f:
        for line in f:
            if "<frame" in line:
                g = FR.search(line)
                cur = None if g is None or g[3] not in halves else dict(t=float(g[1]) if g[1] != "nan" else np.nan, n=int(g[2]), s=g[4], p={})
                if cur is not None: halves[g[3]].append(cur)
            elif cur is not None and "playerId" in line:
                g = PL.search(line)
                if g:
                    try: cur["p"][g[1]] = (float(g[2]) * 105 - 52.5, float(g[3]) * 68 - 34)
                    except ValueError: pass
    return halves

def run(m):
    info = meta(m); H = parse(m); nodes = list(csv.DictReader(open(ROOT / f"raw/{m}/{m}_player_nodes.csv", encoding="utf-8-sig")))
    bas = json.load(open(ROOT / f"bas/{m}/{m}_12_class_events.json"))["actions"]
    for hi, (per, fr) in enumerate(H.items(), 1):
        n0 = fr[0]["n"]; N = fr[-1]["n"] - n0 + 1; ids = sorted({p for f in fr for p in f["p"] if p != "ball"})
        X = np.full((N, len(ids), 2), np.nan, np.float32); B = np.full((N, 2), np.nan, np.float32); T = np.full(N, np.nan); live = np.zeros(N, bool)
        ix = {p: i for i, p in enumerate(ids)}
        for f in fr:
            k = f["n"] - n0; T[k] = f["t"]; live[k] = f["s"] != "BALLOUT"
            for p, v in f["p"].items():
                if p == "ball": B[k] = v
                else: X[k, ix[p]] = v
        b = np.load(ROOT / f"ball/{m}_{hi}{'st' if hi == 1 else 'nd'}_ball.npz"); by = b["y"] * (1 if not b["y_flipped"] else 1)
        # line the export up with the video by matching the ball track
        best = min(((np.nanmean(np.abs(B[max(o, 0):][:20000:7][: len(b["x"][max(-o, 0):][:20000:7])] - np.c_[b["x"], sy * by][max(-o, 0):][:20000:7][: len(B[max(o, 0):][:20000:7])])), o, sy)
                    for sy in (1, -1) for o in range(-60, 400)), key=lambda z: z[0])
        err, o, sy = best; V = len(b["x"]); src = np.arange(V) + o; ok = (src >= 0) & (src < N)
        def take(a, fill): r = np.full((V,) + a.shape[1:], fill, a.dtype); r[ok] = a[src[ok]]; return r
        X, B, T, live = take(X, np.nan), take(B, np.nan), take(T, np.nan), take(live, False)
        if sy == -1: X[..., 1] *= -1; B[..., 1] *= -1
        # Two matches store player y mirrored against ball y. At a pass the two must coincide, so test it.
        f, j = np.array([(a["frame"] - 1, ix[a["player_id"]]) for a in bas if a["gameTime"].startswith(f"{hi} -") and a["label"] == "PASS" and a.get("player_id") in ix and a["frame"] <= V]).T
        gap = [np.nanmedian(np.linalg.norm(B[f] - X[f, j] * [1, q], axis=1)) for q in (1, -1)]; mir = gap[1] < gap[0]
        if mir: X[..., 1] *= -1
        S = X.copy()
        for j in range(S.shape[1]):
            good = np.isfinite(S[:, j, 0])
            if good.sum() < 50: continue
            a = np.flatnonzero(good)
            for d in (0, 1): v = np.interp(np.arange(V), a, S[a, j, d]); v = uniform_filter1d(v, 15); S[good, j, d] = v[good]
        ev = []
        for r in nodes:
            if r["event_period"] != per or not r["event_time"]: continue
            k = int(np.nanargmin(np.abs(T - float(r["event_time"]))))
            if abs(T[k] - float(r["event_time"])) > 200: continue
            ev.append(dict(frame=k, player=r["player_id"], types=r["event_types"].split(), rel=r["relative_player_id"], live=True))
        ba = [dict(frame=a["frame"] - 1, label=a["label"], player=a.get("player_id")) for a in bas if a["gameTime"].startswith(f"{hi} -")]
        np.savez_compressed(OUT / f"{m}_{hi}.npz", xy=S, raw=X, ball=B, live=live, ids=np.array(ids),
                            team=np.array([0 if info[p]["team"] == "home" else 1 for p in ids], np.int8), gk=np.array([info[p]["pos"] == "GK" for p in ids]), shirt=np.array([info[p]["shirt"] for p in ids]))
        json.dump(dict(nodes=ev, bas=ba), open(OUT / f"{m}_{hi}.json", "w"))
        on = np.isfinite(X[..., 0]).sum(1)
        print(f"{m} half {hi}: {V} frames, ball match error {err:.2f} m at offset {o} flip {sy}, players mirrored {bool(mir)}, passer to ball {min(gap):.2f} m, players on pitch median {int(np.median(on))}, touches {len(ev)}, benchmark events {len(ba)}", flush=True)

if __name__ == "__main__":
    for m in sys.argv[1:] or MATCHES: run(m)
