"""Can a 1fps sample reconstruct the action sequence?

GG draws a green/amber countdown bar under the seat that is to act. Its
position identifies the seat; a change of position means that player's turn
ended, i.e. exactly one action happened. Sampling the bar at a high rate and
measuring how long each turn lasts answers the question directly:

  a turn shorter than the sample interval can fall entirely between two 1fps
  frames, and that action is then invisible -- no badge, no bar, and if it was
  a check or a fold, no pot or stack change either.
"""
import sys, subprocess
import numpy as np, cv2
sys.path.insert(0, ".")
from railbird.windows import detect_windows

W, H = 2346, 1736
START, DUR, FPS, SLOT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])

def bar(win):
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (25,140,140), (90,255,255))
    n,_,st,_ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x,y,w,h,a = st[i,0], st[i,1], st[i,2], st[i,3], st[i,4]
        if w >= 40 and 2 <= h <= 14 and w/max(h,1) >= 6:
            if best is None or a > best[4]: best = (x,y,w,h,a)
    if best is None: return None
    return (int(best[0])//20*20, int(best[1])//20*20)   # quantise to a seat

cmd = ["ffmpeg","-nostdin","-loglevel","error","-ss",str(START),"-i","videos/clip.mov",
       "-t",str(DUR),"-vf",f"fps={FPS}","-f","rawvideo","-pix_fmt","bgr24","-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
series, i = [], 0
while True:
    buf = p.stdout.read(W*H*3)
    if len(buf) < W*H*3: break
    f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    wins = detect_windows(f, green_v_min=80)
    t = START + i/FPS
    if len(wins) > SLOT and wins[SLOT].bbox:
        x,y,w,h = wins[SLOT].bbox
        series.append((t, bar(f[y:y+h, x:x+w])))
    i += 1
p.wait()

# episodes: maximal runs of the same bar position (None = nobody on the clock)
eps, cur = [], None
for t, b in series:
    if cur is None or b != cur[0]:
        if cur is not None: eps.append((cur[0], cur[1], t - cur[1]))
        cur = (b, t)
end = series[-1][0] + 1/FPS if series else START
if cur is not None: eps.append((cur[0], cur[1], end - cur[1]))

turns = [e for e in eps if e[0] is not None]
d = np.array([e[2] for e in turns]) if turns else np.array([])
print(f"table slot {SLOT}, t={START}..{START+DUR}s, sampled at {FPS}fps ({len(series)} frames)")
print(f"on-the-clock turns observed : {len(turns)}  ({len(turns)/DUR*60:.1f}/min)")
if len(d):
    print(f"turn duration  min {d.min():.2f}s  p10 {np.percentile(d,10):.2f}s  median {np.median(d):.2f}s  p90 {np.percentile(d,90):.2f}s  max {d.max():.2f}s")
    for thr in (0.5, 1.0, 1.5, 2.0):
        print(f"  turns shorter than {thr:.1f}s : {(d<thr).sum():3d}/{len(d)} = {100*(d<thr).mean():5.1f}%")
gaps = [e for e in eps if e[0] is None]
g = np.array([e[2] for e in gaps]) if gaps else np.array([])
if len(g):
    print(f"no-clock gaps  n={len(g)} median {np.median(g):.2f}s  max {g.max():.2f}s  (between hands / instant actions)")
