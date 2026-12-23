"""A recording must give back exactly what was seen, and must hold what every planned signal needs."""
import json
import numpy as np
from pitchstate.capture import PLAYER, Writer, parts, read, sheet
from pitchstate.statespace import SIGNALS, missing, page

def seen(r, n, b): return dict(box=np.c_[r.uniform(0, 4000, (n, 2)), r.uniform(4001, 4090, (n, 2))].astype(np.float32), conf=r.uniform(.1, 1, n).astype(np.float32), xy=r.normal(size=(n, 2)).astype(np.float32), facing=r.normal(size=n).astype(np.float32), sure=r.uniform(size=n).astype(np.float32), colour=r.uniform(size=(n, 6)).astype(np.float32), who=r.normal(size=(n, 149)).astype(np.float16), pose=np.where(r.uniform(size=(n, 1, 1)) < .1, np.nan, r.uniform(0, 1, (n, 17, 3))).astype(np.float32), ball=np.c_[r.uniform(0, 4000, (b, 2)), np.sort(r.uniform(.03, 1, b))[::-1], r.normal(size=(b, 2))].astype(np.float32))
def test_what_was_seen_comes_back(tmp_path):
    r = np.random.default_rng(0); (tmp_path / "capture.json").write_text(json.dumps(dict(video=dict(fps=25.0)))); w = Writer(tmp_path); O = {}
    for f in range(100, 130):
        O[f] = seen(r, 0 if f == 110 else int(r.integers(1, 9)), int(r.integers(0, 5))); O[f]["pose"][..., :2] += O[f]["box"][:, None, :2]; w.add(f, f / 25, O[f])
        if f == 114: w.close(100)
    w.close(115); back = dict(read(tmp_path, conf=0, ball=0, balls=99)); assert list(back) == list(O) and parts(tmp_path) == [100, 115]
    for f, o in O.items():
        for k in o: assert np.allclose(o[k], back[f][k], atol=.05 if k == "pose" else 1e-6, equal_nan=True), (f, k)
    assert [n for n, _ in read(tmp_path, every=10)] == [n for n in range(40, 53) if 100 <= round(n * 2.5) < 130]
def test_an_unfinished_part_does_not_count(tmp_path): (tmp_path / "people-0000000.parquet").write_bytes(b"x"); assert parts(tmp_path) == []
def test_the_sheet_never_guesses(): s = sheet(dict(lineup=[dict(shirt=9)], junk=1)); assert s["weather"] is None and "junk" not in s and s["lineup"][0] == PLAYER | dict(shirt=9)
def test_every_signal_is_recorded(): assert missing() == {} and len({s[1] for s in SIGNALS}) == len(SIGNALS)
def test_the_page_is_current(): assert open("docs/state-space.md").read() == page()
