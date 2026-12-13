"""What separates a 38.9%-clean recording from a 7.8%-clean one at the SAME
capture size: how many tables were tiled, and how big each window ended up.

MEASURED (`scripts/resolution_census.py`, 23 recordings): capture size does
not predict quality on its own. The fourteen recordings between 1432 and 1440
wide -- within 8 pixels of each other -- run from 7.8% to 38.9% clean, a
five-fold spread at effectively identical resolution. The 1920-wide group is
the WORST in the corpus despite being a third wider than the 1436 group, and
those five are 1920x942: very wide and only ~940 tall, so a 2x2 tiling leaves
each window ~470px high.

So the suspect is the WINDOW, not the desktop. CLAUDE.md's open risk says it
outright: at six to eight tables each window falls to 590-790px wide and seat
text to 6-8px, which may be unreadable at any upscale. Every TableState in the
notes carries its window's bbox, so this is measurable over the whole corpus
with no video: per recording, the tables tiled per frame and the window size
that resulted, beside the clean rate.

    python scripts/window_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions


def med(xs):
    return statistics.median(xs) if xs else 0


def main(paths, fps=8.0):
    rows = []
    for path in paths:
        states, _ = load_notes(path)
        if not states:
            continue
        size = collections.Counter((s.width, s.height) for s in states)
        (W, H), _ = size.most_common(1)[0]
        per_frame = [len(s.tables) for s in states if s.tables]
        widths, heights = [], []
        for s in states:
            for t in s.tables:
                if t.bbox:
                    widths.append(t.bbox[2])
                    heights.append(t.bbox[3])
        hands = []
        for session in table_sessions(states, video_id="census", fps=fps):
            hands.extend(build_hands(session, fps=fps))
        if not hands:
            continue
        seats = sum(len(h.seats) for h in hands)
        half = sum(1 for h in hands for s in h.seats
                   if s.hole_cards and len(s.hole_cards) < 2)
        clean = sum(1 for h in hands if not any(o.breaks for o in h.occlusions))
        rows.append((med(widths), W, H, os.path.basename(path)[:16],
                     med(per_frame), max(per_frame or [0]), med(heights),
                     len(hands), 100 * half / max(seats, 1),
                     100 * clean / max(hands and len(hands) or 1, 1)))

    rows.sort()
    print(f"{len(rows)} recordings, by median window width\n")
    print("  win w  win h  tables/frame  capture      recording         "
          " hands  half-read   clean")
    for w, W, H, name, tpf, tmax, h, n, half, clean in rows:
        print(f"  {w:5.0f}  {h:5.0f}  {tpf:4.1f} (max {tmax})  "
              f"{W}x{H}  {name:<16}  {n:5d}  {half:7.1f}%  {clean:5.1f}%")

    print("\nIf clean tracks the WINDOW size while it ignored the capture "
          "size, the lever is how many tables are tiled, not the monitor.")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
