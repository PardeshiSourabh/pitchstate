import os,numpy as np,cv2
os.makedirs("out",exist_ok=True)
for c in("117093","132877"):
    X=np.load(f"data/crops_{c}.npz")["crops"]; cells=[]
    for j,(i,q,k) in enumerate(np.load(f"data/slow_{c}.npy")[:24]):
        a=cv2.resize(X[int(i)],(170,170),interpolation=cv2.INTER_CUBIC); b=np.full((60,170,3),40,np.uint8)
        cv2.arrowedLine(b,(85,30),(int(85+26*np.sin(q)),int(30-26*np.cos(q))),(0,220,255),2,tipLength=.35); cv2.putText(b,f"{j+1}",(4,16),0,.5,(255,255,255),1); cv2.putText(b,f"k{k:.0f}",(125,52),0,.45,(180,180,180),1); cells.append(np.vstack([a,b]))
    cv2.imwrite(f"out/slowfix_{c}.png",np.vstack([np.hstack(cells[r:r+8]) for r in(0,8,16)]))
