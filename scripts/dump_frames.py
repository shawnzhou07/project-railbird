"""Read every frame once and cache the FrameStates as JSON.

Reading a frame costs dozens of tesseract calls, so anything that wants to
study the frame sequence -- hand boundaries, table sessions, stability -- reads
this cache instead of re-running the pipeline. The cache is derived and
disposable: delete it and re-run.

    python scripts/dump_frames.py [frames_dir] [out.json]
"""
import sys, os, glob, json
from dataclasses import asdict
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import read_frame

d = sys.argv[1] if len(sys.argv) > 1 else "frames"
out = sys.argv[2] if len(sys.argv) > 2 else "out/frame_states.json"
files = sorted(glob.glob(os.path.join(d, "pv_*.png")))
if not files:
    sys.exit("no frames in %s" % d)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

states = []
for i, fn in enumerate(files, 1):
    img = cv2.imread(fn)
    if img is None:
        continue
    fs = read_frame(img, int(fn.split("_")[-1].split(".")[0]))
    states.append(asdict(fs))
    print("\r%d/%d %s" % (i, len(files), os.path.basename(fn)), end="", flush=True)

with open(out, "w") as fh:
    json.dump(states, fh)
print("\nwrote %s (%d frames)" % (out, len(states)))
