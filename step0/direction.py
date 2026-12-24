"""Can body direction be read from a crop? Label: movement direction of fast runners. Train on one match, test on the other."""
import os,sys,numpy as np,torch,torch.nn.functional as Fn,torchvision,cv2
os.makedirs("out",exist_ok=True)
sys.path.insert(0,"step0"); from calib import to_pitch
torch.manual_seed(0); np.random.seed(0)
def prep(c):
    z=np.load(f"data/crops_{c}.npz"); X=z["crops"]; m=z["meta"]; p=np.load(f"data/calib_{c}.npy")
    foot=np.c_[m[:,2]+m[:,4]/2,m[:,3]+m[:,5]]; P=to_pitch(p,foot.astype(float)).reshape(-1,22,2)
    v=np.full_like(P,np.nan); v[2:-2]=(P[4:]-P[:-4])/(20/25)      # 0.8 s window, crops every 0.2 s
    v=v.reshape(-1,2); P=P.reshape(-1,2); sp=np.linalg.norm(v,axis=1)
    R=cv2.Rodrigues(p[3:6])[0]; C=(-R.T@p[6:9])[:2]+[52.5,34]
    ray=P-C; a=np.arctan2(v[:,1],v[:,0])-np.arctan2(ray[:,1],ray[:,0])  # angle relative to line of sight
    print(c,"camera at",C.round(1),"speed m/s p50/p95",np.nanpercentile(sp,[50,95]).round(2),"fast runners",int((sp>3.5).sum())); return X,m[:,5],a,sp
D={c:prep(c) for c in ("117093","132877")}
mean=torch.tensor([.406,.456,.485]).view(1,3,1,1).cuda(); std=torch.tensor([.225,.224,.229]).view(1,3,1,1).cuda()
def T(x): return (torch.from_numpy(x).cuda().permute(0,3,1,2).float()/255-mean)/std
def run(tr,te):
    X,h,a,sp=D[tr]; k=np.where((sp>3.5)&(sp<10))[0]; x=T(X[k]); y=torch.tensor(a[k],dtype=torch.float32).cuda()
    net=torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc=torch.nn.Linear(512,2); net.cuda(); E=8; bs=128
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.05); n=len(k); sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=E*(n//bs))
    for e in range(E):
        for b in torch.randperm(n).cuda().split(bs):
            if len(b)<bs: continue
            xb,yb=x[b],y[b].clone(); f=torch.rand(len(b)).cuda()<.5
            xb=torch.where(f.view(-1,1,1,1),xb.flip(3),xb); yb=torch.where(f,-yb,yb)
            xb=xb*(1+.4*(torch.rand(len(b),1,1,1).cuda()-.5))+.4*(torch.rand(len(b),3,1,1).cuda()-.5)
            xb=torch.roll(xb,tuple(np.random.randint(-4,5,2)),(2,3))
            with torch.autocast("cuda",torch.bfloat16): o=net(Fn.interpolate(xb,size=112,mode="bilinear"))
            o=o.float(); kap=o.norm(dim=1)+1e-4; loss=-(o[:,0]*yb.cos()+o[:,1]*yb.sin()-torch.log(torch.special.i0e(kap))-kap).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval(); Xt,ht,at,st=D[te]
    with torch.inference_mode(): o=torch.cat([net(Fn.interpolate(T(Xt[i:i+512]),size=112,mode="bilinear")) for i in range(0,len(Xt),512)]).float().cpu().numpy()
    pr=np.arctan2(o[:,1],o[:,0]); kap=np.hypot(*o.T); er=np.degrees(np.abs(np.angle(np.exp(1j*(pr-at)))))
    f=(st>3.5)&(st<10); base=np.angle(np.exp(1j*a[k]).mean()); bl=np.degrees(np.abs(np.angle(np.exp(1j*(base-at[f])))))
    print(f"\ntrain {tr} ({n} crops) test {te} ({f.sum()} crops): median error {np.median(er[f]):.0f} deg, within 30 deg {np.mean(er[f]<30):.0%}, over 90 deg {np.mean(er[f]>90):.0%} | constant guess median {np.median(bl):.0f}, within 30 {np.mean(bl<30):.0%}")
    for lo,hi in((0,40),(40,50),(50,65),(65,200)):
        q=f&(ht>=lo)&(ht<hi); print(f"  height {lo}-{hi}px n={q.sum()} median {np.median(er[q]):.0f} within30 {np.mean(er[q]<30):.0%}")
    t=np.quantile(kap[f],[.3,.5]); [print(f"  keep most confident {s}: within30 {np.mean(er[f&(kap>v)]<30):.0%}") for s,v in(("70%",t[0]),("50%",t[1]))]
    # slow players: no label, make a sheet to judge by eye
    s=np.where(st<.8)[0]; s=np.random.default_rng(1).choice(s,32,replace=False); cells=[]
    np.save(f"data/slow_{te}.npy",np.c_[s,pr[s],kap[s]])
    for draw in (0,1):
        cells=[]
        for j,i in enumerate(s):
            c=cv2.resize(Xt[i],(170,170),interpolation=cv2.INTER_CUBIC); cv2.putText(c,str(j+1),(4,16),0,.5,(255,255,255),1)
            if draw: q=pr[i]; dx,dy=np.sin(q),-np.cos(q); cv2.arrowedLine(c,(85,150),(int(85+55*dx),int(150+30*dy)),(0,0,255),3,tipLength=.3)
            cells.append(c)
        cv2.imwrite(f"out/slow_{te}_{draw}.png",np.vstack([np.hstack(cells[r:r+8]) for r in range(0,32,8)]))
run("117093","132877"); run("132877","117093")
