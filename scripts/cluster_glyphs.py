import pickle, numpy as np, cv2
d=pickle.load(open("/tmp/glyphs/harvest.pkl","rb"))
X=np.stack([g["img"].astype(np.float32)/255.0 for g in d])
clusters=[]   # (centroid, [idx])
for i,x in enumerate(X):
    best,bd=None,None
    for ci,(c,mem) in enumerate(clusters):
        dist=np.abs(c-x).mean()
        if bd is None or dist<bd: best,bd=ci,dist
    if best is not None and bd<0.085:
        c,mem=clusters[best]; mem.append(i)
        clusters[best]=((c*(len(mem)-1)+x)/len(mem), mem)
    else:
        clusters.append((x.copy(),[i]))
clusters.sort(key=lambda t:-len(t[1]))
print("clusters:",len(clusters))
reps=[]
for ci,(c,mem) in enumerate(clusters):
    if len(mem)<4: continue
    reps.append((ci,len(mem),(c>0.5).astype(np.uint8)*255))
print("clusters with >=4 members:",len(reps))
# montage, 8 per row, with index labels
cols=8; rows=(len(reps)+cols-1)//cols
TH,TW=70,50
sheet=np.zeros((rows*TH,cols*TW),np.uint8)
for k,(ci,n,img) in enumerate(reps):
    r,cc=divmod(k,cols)
    tile=np.zeros((TH,TW),np.uint8)
    tile[18:18+48,9:9+32]=img
    cv2.putText(tile,str(k),(2,14),cv2.FONT_HERSHEY_SIMPLEX,0.45,255,1)
    sheet[r*TH:(r+1)*TH, cc*TW:(cc+1)*TW]=tile
cv2.imwrite("/tmp/glyphs/sheet.png",cv2.resize(255-sheet,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
pickle.dump([(ci,n) for ci,n,_ in reps],open("/tmp/glyphs/reps.pkl","wb"))
pickle.dump(clusters,open("/tmp/glyphs/clusters.pkl","wb"))
print("sizes:",[n for _,n,_ in reps])
