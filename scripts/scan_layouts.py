"""Collect seat anchor positions per table, to learn each table's layout."""
import sys, glob, cv2
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from railbird.windows import detect_windows
from railbird.title import read_title
from railbird.seats import read_seats

anchors = defaultdict(Counter)
for p in sorted(glob.glob(sys.argv[1])):
    f = cv2.imread(p)
    for w in detect_windows(f, green_v_min=80):
        r = read_title(f, w)
        if not r.ok: continue
        key = f"{r.table_id.pool} {r.table_id.table_no}"
        for s in read_seats(f, w):
            anchors[key][(round(s.anchor[0], 2), round(s.anchor[1], 2))] += 1

for k in sorted(anchors):
    seen = [(a, n) for a, n in anchors[k].items() if n >= 3]
    seen.sort(key=lambda t: (t[0][1], t[0][0]))
    print(f"\n{k}: {len(seen)} stable anchors")
    for a, n in seen:
        print(f"    {a}  seen {n}")
