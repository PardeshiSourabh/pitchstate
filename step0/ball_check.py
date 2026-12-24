import os,sys,numpy as np,cv2,torch,rfdetr,warnings; os.makedirs("out",exist_ok=True); warnings.filterwarnings("ignore")
sys.path.insert(0,"step0"); from calib import to_pitch
from torchvision.ops import nms,box_iou
from scipy.optimize import linear_sum_assignment as lsa
m=rfdetr.RFDETRMedium(); L=[(x,130,576) for x in range(480,3464,480)]
for c in("117093","132877"):
    z=np.load(f"data/frames_{c}.npz"); p=np.load(f"data/calib_{c}.npy"); d=np.genfromtxt(f"data/st2/mot/{c}.txt",delimiter=","); cells=[]; on=[]; hit=0
    for f,i in zip(z["f"],z["i"]):
        r=m.predict([np.ascontiguousarray(f[y:y+s,x:x+s,::-1]) for x,y,s in L],threshold=.25,include_source_image=False); B=[];S=[];PB=[];PS=[]
        for (x,y,s),q in zip(L,r):
            k=q.class_id==37; B.append(q.xyxy[k]+[x,y,x,y]); S.append(q.confidence[k]); k=q.class_id==1; PB.append(q.xyxy[k]+[x,y,x,y]); PS.append(q.confidence[k])
        PB=torch.tensor(np.concatenate(PB)).float(); PS=torch.tensor(np.concatenate(PS)).float(); PB=PB[nms(PB,PS,.6)]
        G=d[d[:,0]==i][:,2:6]; io=box_iou(torch.tensor(np.c_[G[:,:2],G[:,:2]+G[:,2:]]).float(),PB).numpy(); a,b=lsa(-io); hit+=(io[a,b]>=.4).sum()
        B=np.concatenate(B); S=np.concatenate(S); n=0
        if len(B):
            keep=nms(torch.tensor(B).float(),torch.tensor(S).float(),.3).numpy(); B,S=B[keep],S[keep]
            q=to_pitch(p,np.c_[(B[:,0]+B[:,2])/2,B[:,3]].astype(float)); ins=(q[:,0]>-1)&(q[:,0]<106)&(q[:,1]>0)&(q[:,1]<69); n=ins.sum(); B,S=B[ins],S[ins]
        on.append(n)
        if n:
            j=S.argmax(); x,y=int((B[j,0]+B[j,2])/2),int((B[j,1]+B[j,3])/2); cr=cv2.resize(f[max(0,y-28):y+28,x-28:x+28],(170,170),interpolation=cv2.INTER_CUBIC); cv2.circle(cr,(85,85),26,(0,220,255),1); cv2.putText(cr,f"{len(on)} {S[j]:.2f}",(4,16),0,.5,(255,255,255),1)
        else: cr=np.zeros((170,170,3),np.uint8); cv2.putText(cr,f"{len(on)} none",(4,16),0,.5,(255,255,255),1)
        cells.append(cr)
    cells+=[np.zeros((170,170,3),np.uint8)]*(30-len(cells)); cv2.imwrite(f"out/ball_{c}.png",np.vstack([np.hstack(cells[r:r+10]) for r in(0,10,20)]))
    print(c,"players found, one box each",f"{hit/(22*29):.1%}","| frames with ball-like object inside pitch",int(np.sum(np.array(on)>0)),"/29; exactly one",int(np.sum(np.array(on)==1)))
