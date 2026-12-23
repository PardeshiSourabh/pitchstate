"""Off-the-shelf RF-DETR Medium on 29 real frames per match: how many labelled players does it find, and does it see a ball?"""
import sys,time,numpy as np,torch,rfdetr,warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"step0"); from calib import project
from torchvision.ops import nms,box_iou
m=rfdetr.RFDETRMedium()
def tiles(sz,step,ys): return [(x,y,sz) for y in ys for x in range(480,3560-sz+step,step)]
LAY={"native 576px":tiles(576,480,(130,)),"zoom 1.3x":tiles(448,370,(130,300)),"zoom 1.8x":tiles(320,260,(130,360,390))}
for c in("117093","132877"):
    z=np.load(f"data/frames_{c}.npz"); d=np.genfromtxt(f"data/st2/mot/{c}.txt",delimiter=","); p=np.load(f"data/calib_{c}.npy")
    g=np.stack(np.meshgrid(np.linspace(5,100,20),np.linspace(5,63,12)),-1).reshape(-1,2); px=np.linalg.norm(project(p,g+[.5,0])-project(p,g-[.5,0]),axis=1)
    print(c,"ball diameter px (0.22 m) far/middle/near",(np.percentile(px,[5,50,95])*.22).round(1))
    for name,L in LAY.items():
        hit=tot=balls=0; extra=[]; small=[0,0]; t=0
        for f,i in zip(z["f"],z["i"]):
            rgb=f[:,:,::-1]; crop=[np.ascontiguousarray(rgb[y:y+s,x:x+s]) for x,y,s in L]
            t0=time.perf_counter(); r=[]
            for b in range(0,len(crop),12): r+=m.predict(crop[b:b+12],threshold=.25,include_source_image=False) if len(crop[b:b+12])>1 else [m.predict(crop[b],threshold=.25,include_source_image=False)]
            t+=time.perf_counter()-t0; bx=[];sc=[];ball=False
            for (x,y,s),q in zip(L,r):
                per=q.class_id==1; bx.append(q.xyxy[per]+[x,y,x,y]); sc.append(q.confidence[per]); ball|=bool((q.class_id==37).any())
            bx=torch.tensor(np.concatenate(bx)).float(); sc=torch.tensor(np.concatenate(sc)).float(); bx=bx[nms(bx,sc,.5)]
            G=d[d[:,0]==i][:,2:6]; gb=torch.tensor(np.c_[G[:,:2],G[:,:2]+G[:,2:]]).float(); best=box_iou(gb,bx).max(1).values.numpy()>=.4
            hit+=best.sum(); tot+=len(best); s=G[:,3]<42; small[0]+=best[s].sum(); small[1]+=s.sum(); balls+=ball; extra.append(len(bx)-best.sum())
        print(f"  {name}: {len(L)} tiles, players found {hit/tot:.1%} (under 42 px: {small[0]/small[1]:.1%}), other person boxes per frame {np.mean(extra):.1f}, frames with a ball seen {balls}/29, {t/29*1000:.0f} ms/frame",flush=True)
