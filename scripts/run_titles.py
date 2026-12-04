"""Read every detected window's title across a set of frames."""
import sys, glob, cv2, re
from collections import defaultdict, Counter
sys.path.insert(0, ".")
from railbird.windows import detect_windows
from railbird.title import read_title

pattern = sys.argv[1]
label_t = sys.argv[2] if len(sys.argv) > 2 else ""
paths = sorted(glob.glob(pattern))
reads, fails = 0, []
seen = defaultdict(list); seats_seen = defaultdict(set); per_frame = {}
nwins = Counter()
for i, p in enumerate(paths, start=1):
    f = cv2.imread(p)
    wins = detect_windows(f, green_v_min=80)
    nwins[len(wins)] += 1
    row = []
    for slot, w in enumerate(wins):
        r = read_title(f, w); reads += 1
        if r.ok:
            t = r.table_id
            key = f"{t.game} {t.pool} {t.table_no}"
            seen[key].append(i); seats_seen[key].add(t.bracket_n)
            row.append(key)
        else:
            fails.append((p, slot, r.text)); row.append("UNREAD")
    per_frame[(i, p.split("/")[-1])] = row

print(f"frames={len(paths)}  windows/frame counts={dict(nwins)}")
print(f"title reads={reads}  parsed={reads-len(fails)} ({100*(reads-len(fails))/max(reads,1):.1f}%)  failed={len(fails)}")
for p, slot, txt in fails[:15]:
    print(f"   {p} slot{slot}: {txt!r}")

def ranges(xs):
    xs=sorted(xs); out=[]; s=pv=xs[0]
    for v in xs[1:]:
        if v==pv+1: pv=v
        else: out.append((s,pv)); s=pv=v
    out.append((s,pv)); return out

print(f"\n{'table':20s} {'n':>4s}  {'[N] seen':10s} index ranges")
for k in sorted(seen):
    print(f"{k:20s} {len(seen[k]):4d}  {str(sorted(seats_seen[k])):10s} {ranges(seen[k])}")
print("\nper-frame:")
for (i, name) in sorted(per_frame):
    print(f"  {name}: " + " | ".join(per_frame[(i,name)]))
