"""Decode a clip by frame count, check that labels line up, save one crop per player every 5th frame."""
import sys, numpy as np, cv2
c=sys.argv[1]; d=np.genfromtxt(f"data/st2/mot/{c}.txt",delimiter=","); N=int(d[:,0].max())+1
B=np.full((N,23,4),np.nan); B[d[:,0].astype(int),d[:,1].astype(int)]=d[:,2:6]; B=B[:,1:]
def notgrass(im,b):
    s=[]
    for x,y,w,h in b:
        if not np.isfinite(x): continue
        q=im[max(0,int(y)):int(y+h),max(0,int(x+w*.25)):int(x+w*.75)].astype(int)
        if q.size: s.append(np.mean(~((q[...,1]>q[...,2]+12)&(q[...,1]>q[...,0]+12))))
    return np.mean(s)
cap=cv2.VideoCapture(f"data/st2/mot/clips/{c}.mp4"); offs=list(range(-30,31,1)); score=np.zeros(len(offs)); ns=0
crops=[];meta=[];S=64;pad=80
for i in range(N):
    ok=cap.grab()
    if not ok: break
    if i%5: continue
    im=cap.retrieve()[1]
    if i%250==100: score+=[notgrass(im,B[min(max(i+o,0),N-1)]) for o in offs]; ns+=1
    P=cv2.copyMakeBorder(im,pad,pad,pad,pad,cv2.BORDER_REPLICATE)
    for j,(x,y,w,h) in enumerate(B[i]):
        cx,cy=x+w/2+pad,y+h/2+pad; s=h*1.2
        M=np.array([[S/s,0,S/2-cx*S/s],[0,S/s,S/2-cy*S/s]]); crops.append(cv2.warpAffine(P,M,(S,S),flags=cv2.INTER_AREA if s>S else cv2.INTER_CUBIC)); meta.append((i,j,x,y,w,h))
score/=ns; k=int(np.argmax(score))
print(c,"decoded",i+1,"best label offset",offs[k],"frames; score at best",round(score[k],3),"at 0",round(score[30],3),"at -25",round(score[5],3))
np.savez(f"data/crops_{c}.npz",crops=np.array(crops,np.uint8),meta=np.array(meta,np.float32))
