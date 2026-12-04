"""Action badge hit rate, and how often a badge is claimed where there is none."""
import sys, glob, cv2
from collections import Counter
sys.path.insert(0, ".")
from railbird.windows import detect_windows
from railbird.seats import read_seats

acts, gated, total = Counter(), 0, 0
per_frame = []
for p in sorted(glob.glob("frames/pv_*.png")):
    f = cv2.imread(p)
    row = []
    for slot, w in enumerate(detect_windows(f, green_v_min=80)):
        for s in read_seats(f, w):
            total += 1
            if s.action_text: gated += 1
            if s.action:
                acts[s.action] += 1
                row.append((slot, s.name, s.action))
    per_frame.append((p.split("/")[-1], row))
print(f"seat-reads: {total}")
print(f"colour gate passed (badge-ish colour present): {gated} = {100*gated/total:.1f}%")
print(f"badge OCR'd to a known action: {sum(acts.values())} = {100*sum(acts.values())/total:.1f}%")
print("actions seen:", dict(acts))
print("\nfirst 12 frames with actions:")
n = 0
for name, row in per_frame:
    if row and n < 12:
        print(f"  {name}: " + "; ".join(f"slot{s} {nm}={a}" for s, nm, a in row)); n += 1
