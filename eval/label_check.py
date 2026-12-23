"""Do ball and player labels share the same left-right convention? At a pass, ball and passer must coincide."""
import json, sys, numpy as np
for m in sys.argv[1:]:
    for h in (1, 2):
        z = np.load(f"data/labels/{m}_{h}.npz"); R, b, ids = z["raw"], z["ball"], list(z["ids"]); e = json.load(open(f"data/labels/{m}_{h}.json"))
        L = [(x["frame"], ids.index(x["player"])) for x in e["bas"] if x["label"] == "PASS" and x["player"] in ids]; f, p = np.array(L).T
        for sy in (1, -1): print(m, h, "same" if sy == 1 else "opposite", "ball to passer median m %.2f" % np.nanmedian(np.linalg.norm(b[f] * [1, sy] - R[f, p], axis=1)), end=" | ")
        lag = {k: round(float(np.nanmedian(np.linalg.norm(b[np.clip(f + k, 0, len(b) - 1)] - R[f, p], axis=1))), 2) for k in (-25, -12, 0, 12, 25)}; print("by lag", lag)
