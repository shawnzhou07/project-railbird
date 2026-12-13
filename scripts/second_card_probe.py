"""The pixel half: read frames and ask where the hero's second card went.

`board_reads` and `hole_reads` are newer than every notes file in the corpus,
so misfiled-versus-never-detected cannot be settled by a replay (measured: 0
of 23 files carry them). It can be settled on a few hundred FRAMES, which is
far cheaper than a re-parse and writes nothing: pull frames out of one
recording with ffmpeg at native resolution -- never downscale, seat text is
~12px -- and read them with current code.

    ffmpeg -ss 300 -i <clip>.mov -t 120 -r 1 -vsync 0 /tmp/rb-frames/pv_%05d.png
    python scripts/second_card_probe.py /tmp/rb-frames

For every seat that comes back holding ONE card it reports how far the nearest
BOARD card sat from that seat's anchor. A board card just outside HOLE_RADIUS
is a hole card misfiled by `frame._split`; no card anywhere near the seat is a
detection miss in `cards.py`. It also counts the frames where more than five
board cards were read, since `read_frame` keeps five and drops the rest --
which is how a misfiled hole card disappears without trace.
"""
import collections
import glob
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import HOLE_RADIUS, read_frame

BANDS = ((HOLE_RADIUS, 0.18), (0.18, 0.20), (0.20, 0.22), (0.22, 0.25))


def band(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo:.2f}-{hi:.2f} from the anchor"
    return "0.25 or further" if d >= 0.25 else f"inside {HOLE_RADIUS}"


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        sys.exit(f"no frames in {folder}")
    held = collections.Counter()
    nearest = collections.Counter()
    notes = collections.Counter()
    seats = 0
    for n, path in enumerate(files, 1):
        img = cv2.imread(path)
        if img is None:
            continue
        state = read_frame(img, n)
        for table in state.tables:
            for note in table.notes:
                if "card" in note:
                    notes[note.split("(")[0].strip()] += 1
            for st in table.seats:
                k = len(st.hole_cards or [])
                held[k] += 1
                if k != 1:
                    continue
                seats += 1
                who = "hero" if st.is_hero else "opponent"
                if not table.board_reads:
                    nearest[f"{who}: no board card in the frame"] += 1
                    continue
                d = min(math.dist(c.rel, st.anchor) for c in table.board_reads)
                nearest[f"{who}: {band(d)}"] += 1
        if n % 25 == 0:
            print(f"  {n}/{len(files)} frames", flush=True)

    print(f"\n{len(files)} frames, {seats} seat-frames holding one card")
    print("\ncards held per seat-frame")
    for k, v in sorted(held.items()):
        print(f"  {k} card(s)  {v:6d}")
    print("\nnearest board card to a seat holding one card")
    for k, v in nearest.most_common():
        print(f"  {k:<44} {v:6d}")
    print("\nwhat the frames said about cards")
    for k, v in notes.most_common(15):
        print(f"  {k[:70]:<70} {v:5d}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rb-frames")
