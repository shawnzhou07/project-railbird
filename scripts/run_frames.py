"""Run frame.py over a directory of frames and report per-stage hit rates.

Honest measurement: every number here is a count over real frames, with no
smoothing and no retries. Usage:  python scripts/run_frames.py [frames_dir]
"""
import sys, glob, os, collections
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import read_frame

d = sys.argv[1] if len(sys.argv) > 1 else "frames"
files = sorted(glob.glob(os.path.join(d, "pv_*.png")))
if not files:
    sys.exit("no frames in %s" % d)

tot = collections.Counter()
per_slot = collections.defaultdict(collections.Counter)
boards = collections.defaultdict(list)
notes = collections.Counter()

for fn in files:
    img = cv2.imread(fn)
    if img is None:
        continue
    fs = read_frame(img, int(fn.split("_")[-1].split(".")[0]))
    tot["frames"] += 1
    tot["windows"] += len(fs.tables)
    for t in fs.tables:
        k = t.table.pool + " " + t.table.table_no if t.table else "slot%d?" % t.slot
        c = per_slot[k]
        c["seen"] += 1
        c["title"] += t.table is not None
        c["pot"] += t.pot is not None
        c["dealer"] += t.dealer_seat is not None
        c["hero"] += t.hero_seat is not None
        c["hero_is_0"] += (t.hero_seat == 0)
        c["seats"] += len(t.seats)
        c["named"] += sum(1 for s in t.seats if s.name)
        c["stacked"] += sum(1 for s in t.seats if s.stack is not None)
        boards[k].append(len(t.board))
        for n in t.notes:
            notes[n.split(":")[0]] += 1

print("frames %d, window-reads %d\n" % (tot["frames"], tot["windows"]))
hdr = "%-12s %5s %6s %6s %7s %7s %6s %6s"
print(hdr % ("table", "seen", "title", "pot", "dealer", "hero@0", "named", "stack"))
for k in sorted(per_slot):
    c = per_slot[k]
    n, s = c["seen"], max(c["seats"], 1)
    print(hdr % (k, n, "%.0f%%" % (100*c["title"]/n), "%.0f%%" % (100*c["pot"]/n),
                 "%.0f%%" % (100*c["dealer"]/n), "%.0f%%" % (100*c["hero_is_0"]/n),
                 "%.0f%%" % (100*c["named"]/s), "%.0f%%" % (100*c["stacked"]/s)))

print("\nboard size over time (0=preflop):")
for k in sorted(boards):
    print("  %-12s %s" % (k, "".join(str(min(b, 9)) for b in boards[k])))

print("\nnotes raised:")
for n, c in notes.most_common():
    print("  %4d  %s" % (c, n))
