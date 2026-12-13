"""Where cards actually sit, chair by chair -- the calibration the split rests on.

`frame._split` gives a run of cards to the nearest chair within HOLE_RADIUS
(0.15) and everything else to the board. That threshold was measured once,
over frames whose hole cards were mostly OPPONENTS' at showdown, and the
evidence says it does not hold at the bottom of the table:

  * 811 of 1355 half-read seats are the HERO's, whose cards are face up for
    the whole hand and had ten-plus frames of exposure
    (`scripts/holecard_census.py`)
  * chair 0 -- the bottom-centre chair, which in the GG client is always the
    hero's -- and chair 8 beside it carry 2414 and 2502 complaint instances
    against 932-1157 for every other chair
  * 3482 hands report cards "on the felt but not aligned to a seat", and 338
    report a board of six to twelve cards, of which five are kept and the rest
    dropped (`scripts/frame_notes_census.py`)

So this measures the thing itself rather than its consequences: read the cards
out of a frame, and for every card report its distance to the nearest
calibrated chair, per chair. If chair 0's cards sit beyond 0.15 the hero's own
hand is being filed as board or stray, and the fix is the radius or the anchor
-- not the card reader.

Writes nothing. Pull frames at NATIVE resolution; never downscale, seat text
is ~12px (CLAUDE.md).

    ffmpeg -nostdin -ss 300 -i <clip> -t 200 -r 1 -vsync 0 /tmp/rb-frames/pv_%05d.png
    python scripts/chair_card_probe.py /tmp/rb-frames
"""
import collections
import glob
import math
import os
import statistics
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import seats as seats_mod
from railbird.cards import read_cards
from railbird.frame import HOLE_RADIUS, read_frame, ring_positions
from railbird.windows import detect_windows


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        sys.exit(f"no frames in {folder}")
    per_chair = collections.defaultdict(list)
    hero_chair = collections.Counter()
    cards_seen = 0

    for n, path in enumerate(files, 1):
        img = cv2.imread(path)
        if img is None:
            continue
        # read_frame for the seat ring and who the hero is; read_cards for the
        # raw faces, before anything is filed as board or hole.
        state = read_frame(img, n)
        windows = detect_windows(img)
        for table, window in zip(state.tables, windows):
            layout = seats_mod.KNOWN_LAYOUTS.get(table.max_seats)
            if layout is None:
                continue
            chairs = list(enumerate(ring_positions(layout)))
            for st in table.seats:
                if st.is_hero:
                    hero_chair[st.seat] += 1
            for card in read_cards(img, window):
                cards_seen += 1
                idx, d = min(((i, math.dist(card.rel, a)) for i, a in chairs),
                             key=lambda p: p[1])
                per_chair[idx].append(d)
        if n % 25 == 0:
            print(f"  {n}/{len(files)} frames", flush=True)

    print(f"\n{len(files)} frames, {cards_seen} card faces read")
    print(f"the hero read at chair: {dict(hero_chair)}")
    print(f"\nHOLE_RADIUS is {HOLE_RADIUS}. Distance from each card to its "
          f"nearest chair:")
    print("  chair  cards   min   p25   med   p75   max   inside  outside")
    for idx in sorted(per_chair):
        ds = sorted(per_chair[idx])
        q = statistics.quantiles(ds, n=4) if len(ds) > 3 else [ds[0]] * 3
        inside = sum(1 for d in ds if d < HOLE_RADIUS)
        print(f"  {idx:>5}  {len(ds):5d}  {ds[0]:.3f} {q[0]:.3f} {q[1]:.3f} "
              f"{q[2]:.3f} {ds[-1]:.3f}  {inside:6d}  {len(ds) - inside:7d}")
    print("\nA chair whose cards cluster just OUTSIDE the radius is a hand "
          "being filed as board; one with nothing inside it never had cards.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rb-frames")
