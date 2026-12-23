"""Do the detected events match the labelled ones? Same kind, within a second, by the right player."""
import sys, numpy as np
from eval.tracking import *
from pitchstate.engine import Engine
KINDS = {"pass": ("PASS", "HIGH PASS", "CROSS", "FREE KICK", "THROW IN"), "high": ("HIGH PASS", "CROSS"), "shot": ("SHOT",), "tackle": ("PLAYER SUCCESSFUL TACKLE",), "ball out": ("OUT",)}
def play(m, what, seconds=None):
    G = truth(m, what); tick, O = load(f"data/obs_{m}_{what}.npz"); L = lineup(G, int(tick[0] * 2.5)); E = Engine(Calibration.load(f"data/cams/{m}.npz"), L); S = []
    for t, o in zip(tick[: int(seconds * 10) if seconds else None], O): S += E.step(int(t), o)
    return G, L, E, S
def match(mine, theirs, tol=12):
    if not mine or not theirs: return []
    C = np.array([[abs(a[0] - b[0]) + (0 if a[1] == b[1] else 6) for b in theirs] for a in mine], float); r, c = linear_sum_assignment(np.minimum(C, 50)); return [(i, j) for i, j in zip(r, c) if abs(mine[i][0] - theirs[j][0]) <= tol]
from scipy.optimize import linear_sum_assignment
if __name__ == "__main__":
    for m in sys.argv[2:]:
        G, L, E, S = play(m, sys.argv[1]); J = [p["j"] for p in L]; last = S[-1]["tick"]; ev = [e for s in S for e in s["events"]]; print(m, "events", {k: sum(e["kind"] == k for e in ev) for k in {e["kind"] for e in ev}})
        for k, lab in KINDS.items():
            mine = [(e["tick"], J[e["id"]] if e["id"] is not None else -1) for e in ev if (e["kind"] == k if k != "high" else e["kind"] == "pass" and e["high"])]; th = [(e["frame"] / 2.5, G["ids"].index(e["player"]) if e["player"] in G["ids"] else -1) for e in G["bas"] if e["label"] in lab and e["frame"] / 2.5 <= last and (k != "pass" or True)]; M = match(mine, th); same = np.mean([mine[i][1] == th[j][1] for i, j in M]) if M else 0; tm = np.mean([G["z"]["team"][mine[i][1]] == G["z"]["team"][th[j][1]] for i, j in M if th[j][1] >= 0 and mine[i][1] >= 0]) if M and k != "ball out" else 0
            print(f"   {k}: labelled {len(th)}, found {len(M) / max(len(th), 1):.0%}, of ours real {len(M) / max(len(mine), 1):.0%} (ours {len(mine)}) | right player {same:.0%}, right team {tm:.0%} | time off median {np.median([mine[i][0] - th[j][0] for i, j in M]) * .1 if M else 0:.1f} s", flush=True)
