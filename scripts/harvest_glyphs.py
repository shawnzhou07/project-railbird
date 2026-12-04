import sys, glob, cv2, numpy as np, pickle
sys.path.insert(0, ".")
from railbird.windows import detect_windows
GH, GW = 48, 32
out=[]
paths = sorted(glob.glob("frames/survey20/*.png")) + sorted(glob.glob("frames/act/*.png")) + sorted(glob.glob("frames/pv_0*.png"))[:30]
for p in paths:
    f=cv2.imread(p)
    for slot,w in enumerate(detect_windows(f,green_v_min=80)):
        if w.bbox is None: continue
        wx,wy,ww,wh=w.bbox; win=f[wy:wy+wh,wx:wx+ww]
        hsv=cv2.cvtColor(win,cv2.COLOR_BGR2HSV)
        m=cv2.inRange(hsv,(0,0,170),(180,60,255))
        n,lab,st,ct=cv2.connectedComponentsWithStats(m,8)
        for i in range(1,n):
            bx,by,bw,bh,a=st[i]
            if not (0.045*wh<=bh<=0.080*wh): continue
            if not (0.012*ww<=bw<=0.050*ww): continue
            if a < 0.25*bw*bh: continue
            g=(lab[by:by+bh,bx:bx+bw]==i).astype(np.uint8)*255
            g=cv2.resize(g,(GW,GH),interpolation=cv2.INTER_AREA)
            cy=int(ct[i][1]); px=max(0,int(bx-0.010*ww))
            bg=hsv[cy,px]
            out.append(dict(img=g,bg=tuple(int(v) for v in bg),src=p,slot=slot,
                            rel=(round(bx/ww,3),round(by/wh,3)),hw=(bw,bh)))
pickle.dump(out,open("/tmp/glyphs/harvest.pkl","wb"))
print("harvested",len(out),"glyph candidates from",len(paths),"frames")
