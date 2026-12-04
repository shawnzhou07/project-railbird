"""Is seat text readable if the desktop were tiled 6 or 8 tables instead of 4?

There is no 6+ table footage in this recording -- the whole 11:40 clip is 2x2 --
so this takes REAL native-resolution seat crops and resamples them to the window
scale a 6- or 8-table tiling would give on this 2346x1736 desktop, then OCRs
them. A real 6-table capture re-renders the text with proper hinting at that
size, which is kinder than downsampling a bitmap, so these numbers are a LOWER
bound on legibility.

GG window aspect is 1166x867 = 1.345.
  2x2  height-limited -> 1167px wide   (measured 1166)
  3x2 / 2x3 / 3x3     ->  ~780px wide  (scale 0.669)
  4x2                 ->  ~586px wide  (scale 0.502)
"""
import cv2, numpy as np, subprocess, tempfile, os

img = cv2.imread("frames/pv_001.png")
SCALES = [("2x2 native  1166px", 1.0), ("6 tables     780px", 780/1166), ("8 tables     586px", 586/1166)]

# (y0,y1,x0,x1), ground truth read off the native frame
CROPS = [
    ((238, 262, 165, 300), "Jay321",       "name"),
    ((266, 292, 165, 300), "200 BB",       "stack"),
    ((190, 212, 400, 540), "T4rik",        "name"),
    ((218, 242, 400, 540), "39 BB",        "stack"),
    ((190, 214, 618, 752), "LuoSF",        "name"),
    ((216, 244, 600, 770), "300.2 BB",     "stack"),
    ((643, 668, 862,1005), "Nicholas0612", "name"),
    ((668, 696, 862,1005), "295.7 BB",     "stack"),
    ((638, 666, 178, 300), "MaxExploit",   "name"),
]

def ocr(a):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.png"); cv2.imwrite(p, a)
        r = subprocess.run(["tesseract", p, "stdout", "--psm", "7"],
                           capture_output=True, text=True, check=False)
    return " ".join(r.stdout.split())

def prep(crop, up):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def ink_h(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rows = np.where((th > 0).sum(1) >= 2)[0]
    return int(rows.max() - rows.min() + 1) if len(rows) else 0

for sname, s in SCALES:
    print(f"\n=== {sname} ===")
    print(f"{'truth':14s} {'kind':6s} {'ink':>4s}  {'OCR @3x':30s} {'OCR @5x':30s}")
    e3 = e5 = c3 = c5 = 0
    heights = []
    for (y0,y1,x0,x1), truth, kind in CROPS:
        c = img[y0:y1, x0:x1]
        if s != 1.0:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h = ink_h(c); heights.append((kind, h))
        r3, r5 = ocr(prep(c, 3)), ocr(prep(c, 5))
        e3 += r3 == truth; e5 += r5 == truth
        c3 += truth in r3;  c5 += truth in r5
        f = lambda r: ("=" if r == truth else "~" if truth in r else " ")
        print(f"{truth:14s} {kind:6s} {h:4d}  {f(r3)}{r3!r:29s} {f(r5)}{r5!r:29s}")
    n = len(CROPS)
    nm = [h for k,h in heights if k=="name"]; st = [h for k,h in heights if k=="stack"]
    print(f"  ink height  name median {np.median(nm):.0f}px   stack median {np.median(st):.0f}px")
    print(f"  exact        3x {e3}/{n}  5x {e5}/{n}")
    print(f"  contains     3x {c3}/{n}  5x {c5}/{n}")
