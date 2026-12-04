"""Measure seat-name and stack text height at the real 2x2 window scale.

Row-projection on a seat-plate crop: binarise, find the bands of rows that
carry ink, and report each band's height. The upper band is the player name,
the lower one the stack. Digit/cap height is what Tesseract has to resolve.
"""
import sys, cv2, numpy as np

img = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "frames/pv_001.png")

PLATES = {   # (y0,y1,x0,x1) seat plates in the top-left window, verified visually
    "Jay321 / 200 BB":  (236, 300, 150, 310),
    "T4rik / 39 BB":    (190, 258, 390, 550),
    "LuoSF / 300 BB":   (190, 258, 600, 770),
    "Nicholas0612":     (600, 672, 810, 970),
    "Lady1103 / 48 BB": (218, 285, 820, 990),
}

def bands(crop, thresh=100, min_rows=3):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
    ink = (th > 0).sum(axis=1)
    on = ink >= 2
    out, y = [], 0
    while y < len(on):
        if on[y]:
            s = y
            while y < len(on) and on[y]: y += 1
            if y - s >= min_rows: out.append((s, y - 1, y - s))
        else: y += 1
    return out

print(f"{'plate':20s}  text bands (y0,y1,height) within crop")
name_h, stack_h = [], []
for label, (y0,y1,x0,x1) in PLATES.items():
    bs = bands(img[y0:y1, x0:x1])
    print(f"{label:20s}  {bs}")
    if len(bs) >= 2:
        name_h.append(bs[0][2]); stack_h.append(bs[1][2])

print(f"\nseat NAME  ink height: {name_h}  median {np.median(name_h):.0f}px")
print(f"seat STACK ink height: {stack_h}  median {np.median(stack_h):.0f}px")
