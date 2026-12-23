"""Add a smooth correction to the camera model; judged only on left-out points."""
import sys,numpy as np; sys.path.insert(0,"step0")
from calib import load,fit,to_pitch
from scipy.interpolate import RBFInterpolator as R
c=sys.argv[1]; xy,uv=load(c); idx=np.random.default_rng(0).permutation(len(xy)); res={s:[] for s in("none",0.,.01,.1,1.,10.)}
for f in np.array_split(idx,8):
    tr=np.setdiff1d(idx,f); p=fit(xy[tr],uv[tr]); a=to_pitch(p,uv[tr]); b=to_pitch(p,uv[f])
    for s in res:
        q=b if s=="none" else b+R(a/50,xy[tr]-a,smoothing=s,kernel="thin_plate_spline")(b/50)
        res[s]+=list(np.linalg.norm(q-xy[f],axis=1))
for s,e in res.items(): print(c,"smoothing",s,"left-out error m: median %.2f, worst 5%% above %.2f"%tuple(np.percentile(e,[50,95])))
