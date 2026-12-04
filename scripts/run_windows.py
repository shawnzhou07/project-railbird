"""Run window detection over every extracted frame and report hit rates."""
import sys, glob, cv2
sys.path.insert(0, ".")
from railbird.windows import detect_windows, GREEN_V_MIN

paths = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "frames/pv_*.png"))
doc_total = meas_total = 0
rows = []
for p in paths:
    f = cv2.imread(p)
    doc = detect_windows(f)                      # documented green V>100
    meas = detect_windows(f, green_v_min=80)     # measured: unfocused green V=94
    doc_total += len(doc); meas_total += len(meas)
    rows.append((p.split("/")[-1], len(doc), len(meas), meas))

print(f"{'frame':12s} {'doc':>4s} {'meas':>5s}  windows (x,y,w,h)[clipped]")
for name, nd, nm, ws in rows:
    desc = " ".join(
        f"{w.bbox}{'*' + ','.join(w.clipped) if w.clipped else ''}" if w.bbox else "NO-EXTENTS"
        for w in ws
    )
    print(f"{name:12s} {nd:4d} {nm:5d}  {desc}")

n = len(paths)
from collections import Counter
print(f"\nframes: {n}")
print(f"documented green V>{GREEN_V_MIN}: {doc_total} windows, mean {doc_total/n:.2f}/frame; counts {dict(Counter(r[1] for r in rows))}")
print(f"measured  green V>80           : {meas_total} windows, mean {meas_total/n:.2f}/frame; counts {dict(Counter(r[2] for r in rows))}")
ext_ok = sum(1 for _,_,_,ws in rows for w in ws if w.bbox)
ext_all = sum(len(ws) for _,_,_,ws in rows)
print(f"extents recovered: {ext_ok}/{ext_all} = {100*ext_ok/max(ext_all,1):.1f}%")
sizes = Counter((w.bbox[2], w.bbox[3]) for _,_,_,ws in rows for w in ws if w.bbox)
print("bbox sizes:", dict(sizes))
