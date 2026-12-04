"""Card reading stability. No ground truth needed: within one hand the board
only ever GROWS (flop -> turn -> river), so a frame whose cards are neither the
same as the last nor an extension of it is either a new hand or a misread."""
import sys, glob, cv2
from collections import Counter
sys.path.insert(0, ".")
from railbird.windows import detect_windows
from railbird.cards import read_cards

paths = sorted(glob.glob("frames/pv_*.png"))
prev = {}
same = grew = reset = 0
confs, counts = [], Counter()
for p in paths:
    f = cv2.imread(p)
    for slot, w in enumerate(detect_windows(f, green_v_min=80)):
        cs = [str(c) for c in read_cards(f, w)]
        confs += [c.confidence for c in read_cards(f, w)] if False else []
        counts[len(cs)] += 1
        old = prev.get(slot)
        if old is not None and cs:
            if cs == old: same += 1
            elif len(cs) > len(old) and cs[:len(old)] == old: grew += 1
            elif old and cs != old: reset += 1
        prev[slot] = cs
print(f"frames {len(paths)} x 4 windows")
print("cards detected per window-frame:", dict(sorted(counts.items())))
print(f"consecutive pairs: identical {same}, legal growth {grew}, changed otherwise {reset}")
tot = same + grew + reset
print(f"stable or growing: {same+grew}/{tot} = {100*(same+grew)/max(tot,1):.1f}%")
