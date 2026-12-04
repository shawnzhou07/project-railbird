"""Seat detection hit rate, and whether per-seat consensus fixes name OCR.

For every frame, read every window's seats. Group reads by seat anchor
(quantised), then per seat report the modal name and how often a single frame
agreed with it. That is CLAUDE.md's identity ladder rung 1 measured directly:
if consensus is worth building, the modal name should be right even when a
large share of individual reads are not.
"""
import sys, glob, cv2
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from railbird.windows import detect_windows
from railbird.title import read_title
from railbird.seats import read_seats

paths = sorted(glob.glob("frames/pv_*.png"))
per_slot_counts = defaultdict(Counter)
names = defaultdict(list)     # (slot, anchor) -> [name, ...]
stacks = defaultdict(list)
table_of = {}

for p in paths:
    f = cv2.imread(p)
    for slot, w in enumerate(detect_windows(f, green_v_min=80)):
        if slot not in table_of:
            r = read_title(f, w)
            table_of[slot] = f"{r.table_id.pool} {r.table_id.table_no}" if r.ok else "?"
        ss = read_seats(f, w)
        per_slot_counts[slot][len(ss)] += 1
        for s in ss:
            key = (slot, round(s.anchor[0], 1), round(s.anchor[1], 1))
            names[key].append(s.name)
            stacks[key].append(s.stack)

print(f"frames: {len(paths)}\n")
print("seats found per frame, by window:")
for slot in sorted(per_slot_counts):
    c = per_slot_counts[slot]
    print(f"  slot {slot} ({table_of[slot]:>10s}): {dict(sorted(c.items()))}")

print(f"\n{'window':>6s} {'anchor':>12s} {'n':>3s} {'modal name':22s} {'agree':>6s}  runners-up")
tot_reads = tot_agree = 0
for key in sorted(names):
    slot, ax, ay = key
    vals = [v for v in names[key] if v]
    if not vals: continue
    c = Counter(vals)
    modal, hits = c.most_common(1)[0]
    tot_reads += len(vals); tot_agree += hits
    others = ", ".join(f"{k}({v})" for k, v in c.most_common()[1:4])
    print(f"{slot:>6d} {f'{ax},{ay}':>12s} {len(vals):3d} {modal:22s} {100*hits/len(vals):5.1f}%  {others}")
print(f"\nper-read name accuracy vs consensus: {tot_agree}/{tot_reads} = {100*tot_agree/tot_reads:.1f}%")
print(f"distinct seats tracked: {len(names)}")
