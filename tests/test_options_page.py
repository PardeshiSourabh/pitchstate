"""The freeze-frame page. What the list says must have been known when the film stops, the film must stop on the picture the tracker used, and answers must never be lost or counted wrongly.
The matches here are made up: they need no video, no labels and no graphics card."""
import http.server, json, re, threading, urllib.error, urllib.request
from types import SimpleNamespace
import numpy as np, pytest, torch
import eval.options_page as page, training.arrive as arrive
from eval.moments_page import H as Handler
from pitchstate.features import BASE, NAMES, SHIFT
from pitchstate.predict import PlayNet
from pitchstate.state import lanes
from training.arrive import Arrive, Half, headed
from training.train_play import TE
IDS = [str(100 + i) for i in range(22)]; TEAM = np.repeat([0, 1], 11)

def match(m, seed, n=1500, when=None):
    """Two halves with a pass every 60 frames, some of which do not arrive. Player numbers are the same in every match, so that people have earlier passes."""
    r = np.random.default_rng(seed); H, ev, off = {}, [], 0
    for h in (1, 2):
        side = 1 if h == 1 else -1; home = np.c_[np.r_[-48, r.uniform(-38, 25, 10)], np.r_[0, r.uniform(-28, 28, 10)]]; away = np.c_[np.r_[48, r.uniform(-25, 38, 10)], np.r_[0, r.uniform(-28, 28, 10)]]; xy = (side * np.r_[home, away] + np.cumsum(r.normal(0, .04, (n, 22, 2)), 0)).astype(np.float32); H[h] = dict(xy=xy, team=TEAM, gk=np.isin(np.arange(22), (0, 11)), shirt=np.tile(np.arange(1, 12), 2))
        for f in range(60, n - 50, 60): a = int(r.integers(1, 22)); t = TEAM[a]; b = int(r.choice([k for k in range(22) if TEAM[k] == t and k != a])); ok = r.random() < .8; ev.append((off + f, IDS[a], int(t), {"pass", "passSucceeded" if ok else "passFailed"}, IDS[b] if ok else "", h, f))
        off += n
    return SimpleNamespace(m=str(m), when=when or f"2020-01-{seed + 1:02d}", H=H, ids={1: IDS, 2: IDS}, ev=ev)
def film(X, h=1, seed=0):
    """What the live system would have made of that half: the same places with some error, two people it lost, and the ball at the passer's feet and then on its way."""
    r = np.random.default_rng(seed); xy = X.H[h]["xy"]; T = np.arange(1, len(xy) * 2 // 5 - 1); f = np.round(T * 2.5).astype(int); P = (xy[f] + r.normal(0, .2, (len(T), 22, 2))).astype(np.float32); P[:, [5, 17]] = np.nan; ball = np.zeros((len(T), 2), np.float32)
    for e in X.ev:
        if e[5] == h: s = np.abs(f - e[6]) <= 30; a = IDS.index(e[1]); go = np.clip(f[s] - e[6], 0, None)[:, None] / 25; ball[s] = xy[f[s], a] + go * [9, 4]
    return dict(tick=T, half=np.int64(h), start=np.int64(0), P=P, V=np.gradient(P, axis=0) * 10, ball=ball, bv=np.gradient(ball, axis=0) * 10)
def spells(X, h=1): return np.array([(e[6] - (5 if i % 3 == 0 else 40), IDS.index(e[1]), 0, -1, 0, 1, i, 0) for i, e in enumerate(X.ev) if e[5] == h])              # every third passer gets the ball only after the stop
@pytest.fixture(scope="module")
def world():
    torch.set_num_threads(2); X = {m: match(m, i) for i, m in enumerate(arrive.MATCHES)}; H = {(m, h): Half(X[m], h) for m in X for h in (1, 2)}; torch.manual_seed(0); return X, H, Arrive(list(H.values())), [PlayNet([NAMES.index(f) for f in BASE]).eval() for _ in range(4)]
M = 118576
@pytest.fixture
def one(world):
    X, H, A, nets = world; Z = film(X[M]); D = page.moments(H[M, 1], Z, spells(X[M])); return X[M], H[M, 1], Z, D, A, nets

def test_the_two_test_matches_are_refused():
    for m in TE:
        with pytest.raises(ValueError, match="test match"): Half(match(m, 0), 1)
    assert not set(TE) & {*arrive.MATCHES, *page.HALVES, *page.CLIPS}

def test_nothing_after_the_stop_changes_the_list(one):
    """Everything later than the stop is replaced by nonsense: places, speeds, the ball, later passes, and who this pass went to."""
    X, H, Z, D, A, nets = one; r = np.random.default_rng(1); assert len(D) > 8
    for d in D[2:8]:
        was = page.options(H, Z, d, nets, A); i, g = d["i"], d["f"] - SHIFT; Z2 = {k: np.array(v) for k, v in Z.items()}
        for k in ("P", "V", "ball", "bv"): Z2[k][i + 1 :] = r.normal(0, 30, Z2[k][i + 1 :].shape)
        half = {k: np.array(v) for k, v in X.H[1].items()}; half["xy"][g + 1 :] = r.normal(0, 30, half["xy"][g + 1 :].shape); ev = [e if e[5] == 1 and e[6] <= g else (*e[:3], {"pass", "passFailed"}, "", *e[5:]) if e[6] == d["f"] and e[5] == 1 else (*e[:1], IDS[int(r.integers(22))], int(r.integers(2)), {"pass", "passFailed"}, "", *e[5:]) for e in X.ev]
        H2 = Half(SimpleNamespace(**{**vars(X), "H": {1: half, 2: X.H[2]}, "ev": ev}), 1); d2 = next(q for q in page.moments(H2, Z2, spells(X)) if q["f"] == d["f"] and q["who"] == d["who"]); B = Arrive.__new__(Arrive); vars(B).update(vars(A)); gone = np.array([q["m"] == M and (q["h"], q["f"]) > (1, g) for q in A.D]); B.ok = np.where(gone, 1 - A.ok, A.ok); B.e = np.where(gone, 9.0, A.e)
        now = page.options(H2, Z2, d2, nets, B); assert now == was
        assert page.options(H2, Z, dict(d, i=i + 3, at=H.options(d, Z["P"][i + 3].astype(float), Z["V"][i + 3].astype(float))), nets, A) != was              # the check itself can fail: a later moment gives another list

def test_the_own_record_holds_only_earlier_passes(one):
    X, H, Z, D, A, nets = one; d = D[-1]; own = [q for q in A.D if q["who"] == d["who"]]; before = [q for q in own if (q["when"][0], q["h"], q["f"]) < (H.when, d["h"], d["f"])]; assert A.record(d, H.when)[1] == len(before) and 0 < len(before) < len(own)
    d, q = next((d, q) for d in reversed(D) for q in A.D if q["who"] == d["who"] and (q["m"], q["h"]) == (M, 1) and q["f"] < d["f"]); many = lambda f: A.record(dict(d, f=f), H.when)[1]; assert many(q["f"] + SHIFT) == many(q["f"] + SHIFT - 1) + 1              # a pass played after the stop is not an earlier one yet
    assert A.record(d, "1999") == (0.0, 0)

def test_the_seconds_to_spare_are_the_live_ones(one):
    X, H, Z, D, A, nets = one
    for d in D[:6]:
        x = page.options(H, Z, d, nets, A); P, V = Z["P"][d["i"]].astype(float), Z["V"][d["i"]].astype(float); on = np.flatnonzero(np.isfinite(P[:, 0])); live = lanes(P[on], V[on], TEAM[on], int(np.flatnonzero(on == IDS.index(d["who"]))[0]))[1]
        for r in x["rows"]:
            assert r["spare"] == live[np.flatnonzero(on == r["k"])[0]]; L = r["far"]; at = P[IDS.index(d["who"])] + r["where"] * (P[r["k"]] - P[IDS.index(d["who"])]); t = arrive.arrival(P[[r["first"]]], V[[r["first"]]], at[None])[0, 0] - r["where"] * L / np.clip(9 + .3 * L, 10, 20); assert abs(t - r["spare"]) < 1e-9 and TEAM[r["first"]] != TEAM[r["k"]]              # the opponent it names is the one who takes that long
        assert abs(sum(r["score"] for r in x["rows"]) - 1) < 1e-5 and {"Home 6", "Away 7"} == set(x["gone"])

def test_the_ball_on_its_way_and_the_path(one):
    X, H, Z, D, A, nets = one; Q = spells(X); late = {(q[1], q[0]) for q in Q}; assert {d["coming"] for d in D} == {True, False} and all(d["coming"] == ((IDS.index(d["who"]), d["f"] - 5) in late) for d in D)
    Z = {k: np.array(v) for k, v in Z.items()}; i, j = 100, 3; P = Z["P"]; P[i + 6] = np.nan; P[i + 6, [3, 7, 8, 9]] = [[0, 0], [20, 0], [0, 20], [-15, 0]]; Z["ball"][i + 10] = [6, .5]; assert headed(Z, i, j, [7, 8, 9]) == 7; Z["ball"][i + 10] = [1, 6]; assert headed(Z, i, j, [7, 8, 9]) == 8
    Z["ball"][i + 10] = [1, 1]; assert headed(Z, i, j, [7, 8, 9]) is None; Z["ball"][i + 10] = np.nan; assert headed(Z, i, j, [7, 8, 9]) is None              # it has hardly moved, or was lost
    Z["ball"][i + 10] = [16, 0]; assert headed(Z, i, j, [7, 8, 9]) == 7; Z["ball"][i + 10] = [17, 0]; assert headed(Z, i, j, [7, 8, 9]) is None              # 17 m in 0.4 s: no ball is that fast

def test_the_film_stops_on_the_trackers_picture(tmp_path):
    """Also when the film begins late on its own clock, as three of them do."""
    import av
    from pitchstate.source import Source
    p = tmp_path / "f.mp4"; c = av.open(str(p), "w"); s = c.add_stream("libx264", rate=25); e = s.codec_context; e.width, e.height, e.pix_fmt, e.options = 64, 48, "yuv420p", {"crf": "1", "g": "50"}; grey = lambda k: 20 + 10 * (k % 20)
    for k in range(700): f = av.VideoFrame.from_ndarray(np.full((48, 64, 3), grey(k), np.uint8), format="bgr24"); f.pts = k + 25; [c.mux(q) for q in s.encode(f)]
    [c.mux(q) for q in s.encode()]; c.close(); T = {t.n: t for t in Source(str(p), (0, 0, 64, 48), start_s=20, end_s=26)}; Z = dict(tick=np.arange(1, 270)); assert len(T) > 50
    for i in range(210, 250): k = page.frame(Z, i); t = T[int(Z["tick"][i])]; n, im = next(page.pictures(p, k, k)); assert n == k == t.frame and abs(float(im.mean()) - grey(k)) < 4; assert abs((float(t.planes[1][0].mean()) - 16) * 255 / 219 - grey(k)) < 4              # neighbours are 10 apart

def made_up(n=40): return {m: [dict(m=m, h=1, stop=100 + 130 * k, ok=k % 4 != 0, k=k) for k in range(n)] for m in (*page.HALVES, *page.CLIPS)}
def test_the_draw():
    G = made_up(); valid = lambda part, d, r: {} if part == "spare" or not d["ok"] else None; got = page.draw(G, valid, 5); count = lambda part, m: sum(d["m"] == m and d["part"] == part for d in got)
    assert len(got) == 24 and [d["part"] for d in got] == ["spare"] * 12 + ["meant"] * 12 and all(count(p, m) == (2 if m in page.HALVES else 1) for p in ("spare", "meant") for m in G) and not any(d["ok"] for d in got if d["part"] == "meant")
    assert all(a is b or a["m"] != b["m"] or abs(a["stop"] - b["stop"]) > page.RUN + page.ON for a in got for b in got); assert [d["k"] for d in page.draw(G, valid, 5)] == [d["k"] for d in got] != [d["k"] for d in page.draw(G, valid, 6)]
    G[128058] = [dict(m=128058, h=1, stop=23765, ok=False)] + G[128058]; assert all((d["m"], d["stop"]) != page.SKETCH for s in range(40) for d in page.draw(G, valid, s))
    with pytest.raises(SystemExit, match="not enough"): page.draw(G, lambda *a: None)

@pytest.fixture
def folder(tmp_path, monkeypatch): monkeypatch.setattr(page, "OUT", tmp_path / "options"); return tmp_path / "options"
@pytest.mark.parametrize("file, words", [("1a.mp4", "1 films"), ("answers.json", "your answers"), ("1.jpg", "0 films")])
def test_nothing_is_overwritten(folder, monkeypatch, file, words):
    """`make` stops before it does anything, and once more before the new folder takes the old one's place."""
    folder.mkdir(); (folder / file).write_text("precious"); monkeypatch.setattr(page, "Match", lambda *a: pytest.fail("it began to work"))
    with pytest.raises(SystemExit, match=words) as e: page.make()
    assert "--force" in str(e.value); new = folder.parent / "new"; new.mkdir()
    with pytest.raises(SystemExit): page.swap(new, False)
    assert (folder / file).read_text() == "precious" and [p.name for p in folder.iterdir()] == [file]
def test_force_moves_the_old_ones_aside(folder):
    folder.mkdir(); (folder / "answers.json").write_text("precious"); new = folder.parent / "new"; new.mkdir(); (new / "1a.mp4").write_text("film"); kept = page.swap(new, True); assert (kept / "answers.json").read_text() == "precious" and [p.name for p in folder.iterdir()] == ["1a.mp4"]
def test_an_empty_place_needs_no_force(folder): new = folder.parent / "new"; new.mkdir(); (new / "1a.mp4").write_text("film"); assert page.swap(new, False) is None and (folder / "1a.mp4").exists()

def films():
    """Four films for each part. In every part the ball was on its way in the first two."""
    I = [dict(id=f"s{n}", part="spare", line=f"Film {n}.", coming=n < 2, ask=[["open", f"open {n}", 0], ["closed", f"closed {n}", 1]]) for n in range(4)]; return I + [dict(id=f"m{n}", part="meant", line=f"Film {n + 4}.", coming=n < 2, named="Home 7") for n in range(5)]
def test_the_answers_are_counted_as_agreed(folder, capsys):
    folder.mkdir(); (folder / "items.json").write_text(json.dumps(films())); (folder / "about.json").write_text(json.dumps(dict(read=305, failed=331))); page.results(); empty = capsys.readouterr().out; assert empty.count("nothing judged yet") == 2 and "not answered 8" in empty
    (folder / "answers.json").write_text(json.dumps(dict(s0=dict(open="wrong", closed="wrong", text="too late"), s1=dict(open="right", closed="unsure"), s2=dict(open="right", closed="right"), s3=dict(open="right", closed="right"), m0=dict(who="missing"), m1=dict(who="nobody"), m2=dict(who="Home 7"), m3=dict(who="Home 7"), m4=dict(who="unsure")))); page.results(); s = capsys.readouterr().out
    for words in ("right in 5 of 7 (71%), in between", "said to be open: right in 3 of 4 | said to be closed: right in 2 of 3 | could not tell 1, not answered 0", "ball still on its way: 2 of 3 statements missed | ball at their feet: 0 of 4 missed", "names the same teammate in 2 of 4 (50%), in between", "you named a teammate on the list 2 times, and the path agrees in 2 | a missing player 1 | no intended teammate 1 | could not tell 1, not answered 0", "ball still on its way: 2 of 2 passes missed | ball at their feet: 0 of 2 missed", "305 of 331", "wrong: open 0", "too late", "the path says Home 7, you say a missing player", "you say no intended teammate"): assert words in s, (words, s)
@pytest.mark.parametrize("right, judged, says", [(8, 10, "good"), (7, 10, "in between"), (6, 10, "in between"), (5, 10, "this counts against it"), (0, 0, "nothing judged")])
def test_the_first_bar(right, judged, says): assert says in page.verdict(right, judged, .8, .6)
@pytest.mark.parametrize("right, judged, says", [(6, 10, "good"), (5, 10, "in between"), (4, 10, "this counts against it")])
def test_the_second_bar(right, judged, says): assert says in page.verdict(right, judged, .6, .5)
def test_misses_that_gather_are_told_from_luck():
    even = page.split([(True, True), (True, False), (False, True), (False, False)] * 3, "statements"); assert "do not gather" in even[1]; all_there = page.split([(True, True)] * 6 + [(False, False)] * 14, "statements"); assert "They gather there" in all_there[1] and len(page.split([(True, False), (False, False), (None, True)], "statements")) == 1
    assert "Too few to say" in page.split([(True, True), (True, False), (False, False), (False, False)], "statements")[1]

def test_the_warnings_are_always_in_sight():
    html = page.PAGE[: page.PAGE.index("<script>")]; assert not re.search(r"<details|<dialog|title=\"|hidden[ >]", html)
    for words in ("Hard Passes Look Better Than They Are", "An option nobody tries is never seen failing", "Oracle IDs", "Names, teams and goalkeepers come from the match record", "does the list miss"): before = html.lower().index(words.lower()); tag = html[html.rindex("<", 0, before) : before]; assert "visibility" not in tag and "soft" not in tag, tag
    script = page.PAGE[page.PAGE.index("<script>") :]; assert all(w in script for w in ("Missing Player (Not Placed)", "No Intended Teammate / Clearance", "Can't Tell"))
def test_what_the_page_says():
    r = dict(name="Home 22", far=25.2, rival="Away 28", where=.56, spare=-.42, score=.3); assert page.way(r) == "Home 22 is 25 m away. Along the ground, Away 28 would get to the ball 0.4 seconds before it passes, about halfway." and "would be 0.3 seconds too late" in page.claim(dict(r, spare=.31)); assert "together with the ball" in page.way(dict(r, spare=-.01)) and "0.1 seconds too late" in page.way(dict(r, spare=.05))
    assert page.missing(["Home 33"], "Home").endswith("missing from the list.") and page.missing(["Away 1", "Away 12"], "Home").endswith("Away 1 and Away 12 at this moment, so nobody counts them as being in the way.") and "Teammates among them" in page.missing(["Home 33", "Away 1", "Away 12"], "Home") and "everybody" in page.missing([], "Home"); assert (page.share(.0199), page.share(.02), page.share(.999)) == ("under 2%", "2%", "99%")

def test_the_page_is_served_only_here(tmp_path):
    (tmp_path / "items.json").write_text("[]"); (tmp_path / "1.jpg").write_bytes(b"picture"); (tmp_path / "1a.mp4").write_bytes(b"0123456789"); s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler); s.folder, s.page = tmp_path, page.PAGE; threading.Thread(target=s.serve_forever, daemon=True).start(); at = f"http://127.0.0.1:{s.server_address[1]}"
    def get(path, **h): return urllib.request.urlopen(urllib.request.Request(at + path, **h))
    try:
        a, b = get("/clip/1.jpg"), get("/clip/1a.mp4", headers={"Range": "bytes=2-5"}); assert (a.headers["Content-Type"], a.read()) == ("image/jpeg", b"picture") and (b.status, b.read()) == (206, b"2345")
        for path in ("/clip/items.json", "/clip/../items.json", "/clip/2.jpg", "/answers.json"):
            with pytest.raises(urllib.error.HTTPError): get(path)
        for origin, ok in ((at, True), ("http://elsewhere.example", False)):
            q = dict(data=json.dumps(["s1", dict(open="right")]).encode(), headers={"Origin": origin})
            if ok: assert get("/answer", **q).status == 200
            else:
                with pytest.raises(urllib.error.HTTPError): get("/answer", **q)
        assert json.loads(get("/data").read()) == [[], dict(s1=dict(open="right"))]
    finally: s.shutdown()
