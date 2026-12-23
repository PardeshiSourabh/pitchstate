"""How accurate are the dataset's own positions? Corners and throw-ins happen at known places on the pitch."""
import json, sys, numpy as np
for m in sys.argv[1:]:
    c, t = [], []
    for h in (1, 2):
        z = np.load(f"data/labels/{m}_{h}.npz"); R, ids = z["raw"], list(z["ids"]); e = json.load(open(f"data/labels/{m}_{h}.json"))
        for x in e["nodes"]:
            if x["player"] not in ids: continue
            p = R[x["frame"], ids.index(x["player"])]
            if "cornerKick" in x["types"]: c.append(np.r_[np.abs(p) - [52.5, 34], p])
            if "throwIn" in x["types"]: t.append(p)
    c, t = np.array(c), np.array(t); f = lambda q: f"{np.nanmedian(np.abs(q) - 34):+.2f} (n={len(q)})"
    print(m, f"corners n={len(c)} offset x,y {np.nanmedian(c[:, :2], 0).round(2)} | throw-ins y<0 {f(t[t[:, 1] < 0, 1])}  y>0 {f(t[t[:, 1] > 0, 1])}", flush=True)
