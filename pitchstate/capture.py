"""Record everything that needs the video, once, for every frame. Everything else is calculated from this recording.

The rule that avoids going back to the video: a value that needs pixels is saved here, raw, with its confidence and
before any decision is made from it. Doubtful detections are kept. Names, tracks, touches, passes, state of play and
player profiles are calculated later, so better ideas only need a new calculation.

  python -m pitchstate.capture VIDEO CALIBRATION.npz SHEET.json FOLDER [START END]     seconds; carries on where it stopped

Two of these may work on one folder at the same time, on different stretches of a whole number of minutes.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from .clock import now
VERSION, PART = "1.2", 1500                            # frames in one file
WHO = 149; f4, f2, i4, i2 = pa.float32(), pa.float16(), pa.int32(), pa.int16()
TABLES = {
 "frames": [("frame", i4, "Video frame number"), ("seconds", pa.float64(), "Time in the video"), ("camera", i2, "Which camera; 0 for a single fixed one"), ("view", i4, "Which entry of the calibration list places this frame on the pitch"), ("live", pa.bool_(), "False for a replay or a cut-away")],
 "people": [("frame", i4, "Video frame number"), ("seen", i2, "Number of this detection within the frame; not a player's identity"), ("box", pa.list_(f4, 4), "Left, top, right, bottom in video pixels"), ("conf", f4, "Chance that it is a person"),
            ("xy", pa.list_(f4, 2), "Metres from the centre spot: x to the right, y towards the camera"), ("pose", pa.list_(f2, 51), "17 body points as x, y, confidence; x and y in pixels from the box's top left"), ("spread", pa.list_(f2, 17), "How far off each body point may be, in pixels, as the network sees it"),
            ("belief", pa.list_(f2, 2), "Confidence in this skeleton, and in the best one with left and right the other way round"), ("facing", f4, "Body direction on the pitch, radians, straight from the network"),
            ("sure", f4, "How sure the direction network is, 0 to 1"), ("colour", pa.list_(f4, 6), "Average colour of shirt and shorts"), ("who", pa.list_(f2, WHO), "Shirt-number scores and an appearance code, for telling players apart")],
 "ball": [("frame", i4, "Video frame number"), ("rank", i2, "0 is the likeliest place"), ("uv", pa.list_(f4, 2), "Video pixels"), ("conf", f4, "Chance that it is the ball"), ("xy", pa.list_(f4, 2), "Metres, if the ball is on the ground; empty where that place is off the map")]}
SHEET = dict(match=None, competition=None, season=None, kick_off=None, venue=None, surface=None, weather=None, footage_rights=None, home=None, away=None, lineup=[], substitutions=[], halves=[], notes=None)
PLAYER = dict(name=None, person=None, team=None, shirt=None, gk=None, position=None, foot=None, born=None, height=None)   # person: the same code in every match
def schema(t): return pa.schema([pa.field(n, k, metadata={"description": d}) for n, k, d in TABLES[t]], metadata={"capture": VERSION})
def digest(path, whole=True):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if whole:
            while b := f.read(1 << 22): h.update(b)
        else: n = os.path.getsize(path); h.update(str(n).encode() + f.read(1 << 24)); f.seek(max(0, n - (1 << 24))); h.update(f.read())
    return h.hexdigest()
def sheet(given):
    """The match sheet with every known field present; what nobody has filled in stays empty, never guessed."""
    s = SHEET | {k: v for k, v in given.items() if k in SHEET}; s["lineup"] = [PLAYER | {k: v for k, v in p.items() if k in PLAYER} for p in given.get("lineup", [])]; return s

class Writer:
    def __init__(s, folder): s.d = Path(folder); s.d.mkdir(parents=True, exist_ok=True); s.rows = {t: [] for t in TABLES}; s.n = 0; s.first = None
    def add(s, frame, seconds, o, camera=0, view=0, live=True):
        s.first = frame if s.first is None else s.first; s.n += 1; s.rows["frames"].append((frame, seconds, camera, view, live)); tl = o["box"][:, :2]; P = o["pose"].copy(); P[..., :2] -= tl[:, None]
        for i in range(len(o["conf"])): s.rows["people"].append((frame, i, o["box"][i], o["conf"][i], o["xy"][i], P[i].reshape(-1).astype(np.float16), np.asarray(o["spread"][i], np.float16), np.asarray(o["belief"][i], np.float16), o["facing"][i], o["sure"][i], o["colour"][i], np.asarray(o["who"][i], np.float16)))
        s.rows["ball"] += [(frame, i, b[:2], b[2], b[3:5]) for i, b in enumerate(o["ball"])]
    def close(s, part):
        """Write one part. The frames file goes last: a part counts as saved only once it is there."""
        for t in ("people", "ball", "frames"):
            c = list(zip(*s.rows[t])) or [()] * len(TABLES[t]); f = s.d / f"{t}-{part:07d}.parquet"; tmp = f.with_suffix(".tmp"); A = []
            for v, (_, k, _) in zip(c, TABLES[t]): A.append(pa.FixedSizeListArray.from_arrays(pa.array(np.concatenate(v) if v else np.zeros(0, k.value_type.to_pandas_dtype()), k.value_type), k.list_size) if pa.types.is_fixed_size_list(k) else pa.array(v, k))
            pq.write_table(pa.table(A, schema=schema(t)), tmp, compression="zstd"); os.replace(tmp, f); s.rows[t] = []
        s.n = 0; s.first = None

def parts(folder): return sorted(int(f.stem.split("-")[1]) for f in Path(folder).glob("frames-*.parquet"))
def read(folder, every=None, conf=.3, ball=.08, balls=6, everywhere=False, cal=None, span=None):
    """Play a recording back as the live system would have seen it. every: ticks per second, or None for each frame.
    everywhere: also give ball places above and beyond the pitch, where only a ball in the air can be.
    cal: a better calibration than the one used while recording; everything is put on the pitch again from its pixels. span: only frames from the first number up to the second."""
    N = {t: [n for n, _, _ in TABLES[t]] for t in TABLES}; want = None; fps = json.loads((Path(folder) / "capture.json").read_text())["video"]["fps"]
    P = parts(folder); lo, hi = span or (0, 10**9)
    for p, q in zip(P, P[1:] + [10**9]):
        if q <= lo or p >= hi: continue
        T = {t: pq.read_table(Path(folder) / f"{t}-{p:07d}.parquet") for t in TABLES}
        def col(t, n): a = T[t][n].combine_chunks(); return a.values.to_numpy(zero_copy_only=False)[a.offset * a.type.list_size:].reshape(-1, a.type.list_size) if pa.types.is_fixed_size_list(a.type) else a.to_numpy(zero_copy_only=False)
        D = {t: {n: col(t, n) for n in N[t]} for t in TABLES}
        if cal is not None:
            from .calib import BALL, Calibration
            q, was = D["people"], Calibration.load(Path(folder) / "view-0.npz"); g = cal.stand(q["box"]); g = np.where(np.isfinite(g), g, q["xy"]); a, b = q["xy"] - was.cam, g - cal.cam; q["facing"] = np.angle(np.exp(1j * (q["facing"] - np.arctan2(a[:, 1], a[:, 0]) + np.arctan2(b[:, 1], b[:, 0])))).astype(np.float32); q["xy"] = g.astype(np.float32); D["ball"]["xy"] = cal.to_pitch(D["ball"]["uv"], BALL).astype(np.float32)
        F = D["frames"]["frame"]; pi, bi = (np.searchsorted(D[t]["frame"], np.r_[F, F[-1] + 1]) for t in ("people", "ball"))
        for i, f in enumerate(F):
            n = int(f)
            if not lo <= n < hi: continue
            if every:
                n = int(round(f * every / fps))
                if int(round(n * fps / every)) != f: continue
            a, b = slice(pi[i], pi[i + 1]), slice(bi[i], bi[i + 1]); q, g = D["people"], D["ball"]; k = q["conf"][a] > conf; o = {c: q[c][a][k] for c in ("box", "conf", "xy", "spread", "belief", "facing", "sure", "colour", "who")}
            P = q["pose"][a][k].reshape(-1, 17, 3).astype(np.float32); P[..., :2] += o["box"][:, None, :2]; o["pose"] = P; w = g["conf"][b] > ball; w &= everywhere | ((np.abs(g["xy"][b]) < (54.5, 36)).all(1)); w &= np.cumsum(w) <= balls; o["ball"] = np.c_[g["uv"][b][w], g["conf"][b][w], g["xy"][b][w]].astype(np.float32); yield n, o

def main(video, calibration, given, folder, start=0, end=None, weights="weights", clips=None):
    """clips: list of (start, end) in seconds, to record only those moments, one part each; otherwise start to end."""
    import av, torch, rfdetr
    from .calib import Calibration
    from .perceive import Perceiver
    from .pose import POINTS, Pose
    from .source import Source
    d = Path(folder); d.mkdir(parents=True, exist_ok=True); cal = Calibration.load(calibration); v = av.open(video).streams.video[0]; fps = float(v.average_rate); W = {n: f"{weights}/{n}.pt" for n in ("ball", "direction", "identity")}; low = dict(person=.1, ball=.03, balls=16)
    about = dict(capture=VERSION, video=dict(fingerprint=digest(video, False), covers="size, first and last 16 MB", fps=fps, size=[v.codec_context.width, v.codec_context.height]), views=[dict(view=0, file="view-0.npz", sha256=digest(calibration))], body_points=POINTS, thresholds=low,
                 networks={n: digest(p) for n, p in W.items()} | dict(people="RFDETRMedium", pose="RFDETRKeypointPreview", rfdetr=__import__("importlib.metadata", fromlist=["x"]).version("rfdetr"), torch=torch.__version__), sheet=sheet(json.loads(Path(given).read_text())))
    f = d / "capture.json"
    if f.exists():
        old = json.loads(f.read_text())
        if {k: v for k, v in old.items() if k != "sheet"} != json.loads(json.dumps({k: v for k, v in about.items() if k != "sheet"})): sys.exit("This folder holds a recording made from another video, or with other networks. Use a new folder.")
    else: cal.save(d / "view-0.npz"); g = f.with_suffix(f".{os.getpid()}"); g.write_text(json.dumps(about, indent=1, ensure_ascii=False)); os.replace(g, f)
    P = Perceiver(cal, W["ball"], W["direction"], W["identity"], person_threshold=low["person"], balls=low["balls"], ball_threshold=low["ball"], pose=Pose(), wide=True); have = set(parts(d)); w = Writer(d); t0 = now(); n = 0
    for a, z in clips or [(start, end)]:
        a = int(round(a * fps)); z = None if z is None else int(round(z * fps))
        while a in have: a += PART
        if z is not None and a >= z: continue
        part = a
        for t in Source(video, P.roi, start_s=max(0, a - .25) / fps, end_s=None if z is None else (z - 1) / fps, fps=fps, rate=fps):
            while t.frame >= part + PART:
                if w.n: w.close(part)
                part += PART
            if part in have: continue
            w.add(t.frame, t.frame / fps, P(t.planes)); n += 1
            if n % PART == 0: print(f"{t.frame / fps:.0f} s of video read, {n / (now() - t0):.1f} frames a second", flush=True)
        if w.n: w.close(part)
    size = sum(x.stat().st_size for x in d.glob("*.parquet")) / 1e6; print(f"{n} frames, {n / (now() - t0):.1f} a second, {size:.0f} MB in the folder, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB on the card")
if __name__ == "__main__": a = sys.argv[1:]; main(*a[:4], *map(float, a[4:6]))
