"""Nothing a network is told may come from later than the live system can know. A made-up match is taken the whole way from the pitch to the network's answer, as in teaching: player 3 gets the ball and passes to player 5, who keeps it."""
import json, os
import numpy as np, pytest, torch
import eval.events, training.play_inputs as pi
from pitchstate.features import BASE, NAMES, SHIFT
from pitchstate.predict import OldPlayNet, PlayNet, load, save
from pitchstate.track import DT, LAG
from training.train_play import load as questions, predict, train
Q = np.array([(75, 3, 4, -1, 0, 0, 0, 0), (100, 3, 0, 5, 0, 1, 0, 0), (125, 3, 0, 5, 0, 2, 0, 0), (150, 3, 0, 5, 0, 2, 0, 0), (185, 5, 4, -1, 0, 0, 1, 0), (210, 5, 4, -1, 0, 1, 1, 0), (235, 5, 0, 3, 0, 2, 1, 0), (260, 5, 0, 3, 0, 2, 1, 0)])          # frame, player, play, to whom, quick, kind (1 s before, as it arrives, while keeping), spell, failed
def match(seed=0):
    r = np.random.default_rng(seed); P = np.cumsum(r.normal(0, .05, (400, 22, 2)), 0) + np.random.default_rng(0).uniform(-30, 30, (1, 22, 2)); b = np.cumsum(r.normal(0, .3, (400, 2)), 0); return dict(P=P, V=np.gradient(P, axis=0) * 25, team=np.repeat([0, 1], 11), gk=np.arange(22) % 11 == 0, ball=b, bv=np.gradient(b, axis=0) * 25, q=Q.copy(), att=np.array([1.0, -1.0]), live=np.ones(400), ang=r.uniform(-3, 3, (400, 22)))
def told(D, source, shift, monkeypatch, tmp_path):
    """What the networks get for each question, and what one of them answers."""
    monkeypatch.chdir(tmp_path); os.makedirs("data/labels", exist_ok=True); json.dump({}, open("data/labels/1_clip.json", "w")); monkeypatch.setattr(torch.Tensor, "cuda", lambda s: s); monkeypatch.setattr(pi, "SHIFT", shift); monkeypatch.setattr(pi, "match_data", lambda m, h: D)
    live = [dict(tick=t, P=D["P"][f] + .1, V=D["V"][f], team=D["team"], ang=D["ang"][f], face_conf=np.ones(22), ball=dict(xy=D["ball"][f] + .2, v=D["bv"][f])) for t in range(150) for f in [int(t * 2.5)]]; monkeypatch.setattr(eval.events, "play", lambda m, what: (dict(boxes=D["P"]), None, None, live))
    pi.from_labels((1, 1)) if source == "labels" else pi.from_video((1, "half")); D = questions([f"data/pd_{source}_1_{1 if source == 'labels' else 'half'}.npz"]); torch.manual_seed(0); return D, predict([PlayNet(range(len(NAMES))).eval()], D)
def same(a, b, i): return all(torch.equal(a[0][k][i], b[0][k][i]) for k in ("X", "g")) and all(torch.allclose(x[i], y[i], atol=1e-6) for x, y in zip(a[1], b[1]))

@pytest.mark.parametrize("shift", [5, 15])
@pytest.mark.parametrize("source", ["labels", "video", "labelsface"])
def test_the_future_changes_nothing(source, shift, monkeypatch, tmp_path):
    """Everything on the pitch after the moment the inputs are from becomes another match, and no later question is asked. What a network is told about this one has to stay the same to the last digit."""
    a = told(match(), source, shift, monkeypatch, tmp_path); assert len(a[0]["y"]) == len(Q)
    for i in range(len(Q)):
        D, other = match(), match(7); f = Q[i, 0] - shift + 1
        for k in ("P", "V", "ball", "bv", "ang"): D[k][f:] = other[k][f:]
        D["q"] = Q[: i + 1].copy(); assert same(a, told(D, source, shift, monkeypatch, tmp_path), i), f"question {i} knows something from later"
@pytest.mark.parametrize("source", ["labels", "video", "labelsface"])
def test_the_answer_and_the_kind_of_question_are_not_told(source, monkeypatch, tmp_path):
    """Whether the ball is still on its way or just arriving shows only afterwards, like the play itself."""
    a = told(match(), source, SHIFT, monkeypatch, tmp_path)
    for i, kind in enumerate(Q[:, 5]): D = match(); D["q"] = Q[: i + 1].copy(); D["q"][i, [2, 3, 4, 5, 7]] = (5, -1, 1, (1, 0, 2)[kind], 1); assert same(a, told(D, source, SHIFT, monkeypatch, tmp_path), i), f"question {i} gives itself away"
def test_networks_are_taught_from_places_only(monkeypatch, tmp_path):
    """Teaching needs the inputs and the right answers, nothing else that is known about a question."""
    D = told(match(), "labels", SHIFT, monkeypatch, tmp_path)[0]; train({k: D[k] for k in ("X", "g", "y", "to", "quick")}, BASE, epochs=1, bs=4)
def test_inputs_are_no_newer_than_the_live_answer():
    """The live system describes a moment LAG ticks after it. A state that is newer than that already holds what comes next."""
    assert SHIFT / 25 >= LAG * DT - 1e-9

# HAS-BALL SHIM: delete from here to the end, and OldPlayNet above, once new weights are taught. See pitchstate/predict.py.
def test_only_todays_weights_get_the_flag(tmp_path):
    for kind, width in ((PlayNet, 9), (OldPlayNet, 10)): save([kind(range(14))], tmp_path / "p.pt"); net = load(tmp_path / "p.pt")[0]; assert type(net) is kind and net.g[0].in_features == width
@pytest.mark.skipif(not os.path.exists("weights/play.pt"), reason="no weights here")
def test_the_shim_is_still_needed(): assert isinstance(load("weights/play.pt")[0], OldPlayNet), "new weights are here: delete everything marked HAS-BALL SHIM"
