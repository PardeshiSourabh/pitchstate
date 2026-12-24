import json
import numpy as np, pyarrow.parquet as pq, pytest, torch
from test_core import play
from pitchstate.dataset import COLS, Writer
from pitchstate.features import NAMES, mirror, tokens
from pitchstate.predict import PLAYS, PlayNet, load, play_inputs, save
from pitchstate.schema import to_state

def test_prediction_for_every_player(cal, lineup, tmp_path):
    s = play(cal, lineup, 30, ball=lambda t: (0.0, 5.0))[1][-1]; s["attack"] = [1, -1]; torch.manual_seed(0); save([PlayNet(range(len(NAMES)))], tmp_path / "p.pt"); net = load(tmp_path / "p.pt")[0]; X, g = play_inputs(s, np.array([p["gk"] for p in lineup]))
    with torch.inference_mode(): a, to, q = net(X, g)
    p = to.softmax(1).numpy(); assert a.shape == (22, len(PLAYS)); t = s["team"]; assert all(p[i, t != t[i]].max() < 1e-6 and p[i, i] < 1e-6 for i in range(22))
def test_teams_are_treated_alike():
    """The same situation turned round for the other team must look the same to the model."""
    r = np.random.default_rng(0); P = r.uniform(-30, 30, (22, 2)); V = r.normal(0, 2, (22, 2)); t = np.repeat([0, 1], 11); gk = np.zeros(22, bool); a = tokens(P, V, t, gk, P[0], V[0], 0, [1, -1], np.zeros(22), np.ones(22)); b = tokens(-P, -V, 1 - t, gk, -P[0], -V[0], 0, [1, -1], np.full(22, np.pi), np.ones(22)); assert np.allclose(a[0], b[0], atol=1e-4) and np.allclose(a[1], b[1], atol=1e-5)
def test_mirror_twice_is_nothing(): X, g = torch.randn(2, 5, len(NAMES)), torch.randn(2, 9); a = mirror(*mirror(X, g)); assert torch.equal(a[0], X) and torch.equal(a[1], g)
def test_dataset_round_trip(cal, lineup, tmp_path):
    S = [to_state(s, lineup) for s in play(cal, lineup, 40, ball=lambda t: (0.0, 5.0))[1]]; w = Writer(tmp_path, dict(source="test"), chunk=7); [w.add(s) for s in S]; w.close(); t = pq.read_table(tmp_path / "players.parquet"); assert t.num_rows == sum(len(s.players) for s in S) and all(f.metadata[b"description"] for f in t.schema) and set(p.name for p in tmp_path.iterdir()) == {f"{k}.parquet" for k in COLS}
def test_api_refuses_odd_names(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient; import services.api as api
    monkeypatch.setattr(api, "DIR", str(tmp_path)); c = TestClient(api.app); assert c.get("/api/matches").json() == [] and c.get("/api/matches/..%2Fetc").status_code == 404 and c.get("/api/matches/none").status_code == 404 and "pitchstate" in c.get("/metrics").text
def test_the_latest_state_comes_with_its_prediction(cal, lineup, tmp_path, monkeypatch):
    """A prediction follows its state by a moment. Asked in between, the answer is the newest state that already has one."""
    from fastapi.testclient import TestClient; import services.api as api; from pitchstate.bus import pack
    (tmp_path / "m").mkdir(); (tmp_path / "m/match.json").write_text(json.dumps(dict(lineup=lineup))); monkeypatch.setattr(api, "DIR", str(tmp_path)); monkeypatch.setenv("MATCH_DIR", str(tmp_path)); S = play(cal, lineup, 30, ball=lambda t: (0.0, 5.0))[1][-3:]
    P = [dict(tick=s["tick"], src="0-1", ids=s["id"], play=np.full((22, len(PLAYS)), 1 / len(PLAYS), np.float32), to=np.full((22, 22), 1 / 22, np.float32), quick=np.zeros(22, np.float32)) for s in S]; Q = {}
    class Redis:
        async def xrevrange(s, stream, count): return [(b"%d-0" % i, {b"d": pack(m)}) for i, m in enumerate(Q[stream])][::-1][:count]
    monkeypatch.setattr(api.app.state, "r", Redis(), raising=False); ask = lambda: TestClient(api.app).get("/api/matches/m/state").json()
    Q |= {"state:m": S, "play:m": P[:2]}; a = ask(); assert a["tick"] == S[1]["tick"] and all(p["next_play"] for p in a["players"])
    Q["play:m"] = P; assert ask()["tick"] == S[2]["tick"]; Q["play:m"] = []; a = ask(); assert a["tick"] == S[2]["tick"] and not any(p["next_play"] for p in a["players"])
