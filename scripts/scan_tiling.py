"""Stream the whole clip at 1fps and count table windows per frame."""
import sys, subprocess, numpy as np, cv2
from collections import Counter
sys.path.insert(0, ".")
from railbird.windows import detect_windows
W,H = 2346,1736
cmd=["ffmpeg","-nostdin","-loglevel","error","-i","videos/clip.mov",
     "-vf","fps=1","-f","rawvideo","-pix_fmt","bgr24","-"]
p=subprocess.Popen(cmd, stdout=subprocess.PIPE)
n=0; counts=Counter(); runs=[]; prev=None
while True:
    buf=p.stdout.read(W*H*3)
    if len(buf)<W*H*3: break
    f=np.frombuffer(buf,np.uint8).reshape(H,W,3)
    k=len(detect_windows(f, green_v_min=80))
    counts[k]+=1
    if k!=prev: runs.append([n,n,k]); prev=k
    else: runs[-1][1]=n
    n+=1
p.wait()
print("frames scanned (1fps):", n)
print("windows-per-frame histogram:", dict(sorted(counts.items())))
print("\nruns (t_start_s, t_end_s, n_windows):")
for a,b,k in runs: print(f"  {a:4d}..{b:4d}s  n={k}")
