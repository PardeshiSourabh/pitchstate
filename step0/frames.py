import sys,numpy as np,cv2
c=sys.argv[1]; cap=cv2.VideoCapture(f"data/st2/mot/clips/{c}.mp4"); F=[];I=[]
for i in range(2901):
    cap.grab()
    if i%100==50: F.append(cap.retrieve()[1]); I.append(i)
np.savez(f"data/frames_{c}.npz",f=np.array(F),i=np.array(I)); print(c,len(F),"frames")
