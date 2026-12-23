"""Pixel to pitch metres for a fixed camera, fitted from the 65 hand-marked points.
Camera model: OpenCV fisheye (4 distortion terms) plus pose. Checked by leaving points out."""
import json, ast, numpy as np, cv2
from scipy.optimize import least_squares
def load(c):
    k=json.load(open(f"data/st2/raw/{c}/{c}_keypoints.json"))
    return np.array([ast.literal_eval(a) for a in k],float), np.array(list(k.values()),float)
def project(p,xy):
    X=np.c_[xy-[52.5,34],np.zeros(len(xy))]
    K=np.array([[p[0],0,p[1]],[0,p[0]*p[12],p[2]],[0,0,1.]])
    o,_=cv2.fisheye.projectPoints(X[:,None],p[3:6],p[6:9],K,np.r_[p[9:12],0.]); return o[:,0]
def fit(xy,uv,cx=2048,cy=540):
    best=None
    for f in (900,1400,2000):
        for tilt in (1.75,1.95,2.2):
            p0=np.r_[f,cx,cy,tilt,0,0,0,5,70,0,0,0,1.]
            try: r=least_squares(lambda p:(project(p,xy)-uv).ravel(),p0,loss="soft_l1",f_scale=5,x_scale=np.r_[1000,1000,1000,1,1,1,30,30,50,.1,.1,.1,1],max_nfev=300)
            except cv2.error: continue
            if best is None or r.cost<best.cost: best=r
    return best.x
def to_pitch(p,uv,iters=12):
    """Invert by Newton steps from a grid start."""
    g=np.stack(np.meshgrid(np.linspace(-3,108,75),np.linspace(-3,71,50)),-1).reshape(-1,2); q=project(p,g)
    out=np.empty((len(uv),2))
    for i in range(0,len(uv),4000):
        b=uv[i:i+4000]; x=g[((b[:,None]-q[None])**2).sum(-1).argmin(1)].copy()
        for _ in range(iters):
            e=b-project(p,x); h=.05
            Jx=(project(p,x+[h,0])-project(p,x-[h,0]))/(2*h); Jy=(project(p,x+[0,h])-project(p,x-[0,h]))/(2*h)
            det=Jx[:,0]*Jy[:,1]-Jx[:,1]*Jy[:,0]
            st=np.c_[(e[:,0]*Jy[:,1]-e[:,1]*Jy[:,0])/det,(Jx[:,0]*e[:,1]-Jx[:,1]*e[:,0])/det]; x+=np.clip(st,-5,5)
        out[i:i+4000]=x
    return out
if __name__=="__main__":
    for c in ("117093","132877"):
        xy,uv=load(c); p=fit(xy,uv); e=np.linalg.norm(to_pitch(p,uv)-xy,axis=1)
        idx=np.random.default_rng(0).permutation(len(xy)); ho=[]
        for fold in np.array_split(idx,3):
            tr=np.setdiff1d(idx,fold); q=fit(xy[tr],uv[tr]); ho+=list(np.linalg.norm(to_pitch(q,uv[fold])-xy[fold],axis=1))
        ho=np.array(ho); np.save(f"data/calib_{c}.npy",p)
        print(c,"points",len(xy),"fit err m median/p95",np.percentile(e,[50,95]).round(2),"left-out",np.percentile(ho,[50,95]).round(2),flush=True)
