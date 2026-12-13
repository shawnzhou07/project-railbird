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

        def rate(pred):
            return 100 * sum(1 for h in hands if pred(h)) / len(hands)

        # Why a recording is dirty, not just how dirty: these separate an
        # OCCLUSION story (windows overlapping, so the tiling matters) from a
        # FRAGMENTATION story (sessions cut short, so the title reads matter)
        # from a plain size story.
        span = rate(lambda h: any("observed span" in (o.cost or "")
                                  for o in h.occlusions))
        button = rate(lambda h: any(o.breaks == "position"
                                    for o in h.occlusions))
        clipped = rate(lambda h: any(o.region == "window"
                                     for o in h.occlusions))
        blocked = rate(lambda h: any(o.breaks is None and o.cost is None
                                     and o.region not in (None, "window")
                                     for o in h.occlusions))
        rows.append((med(widths), W, H, os.path.basename(path)[:16],
                     med(per_frame), max(per_frame or [0]), med(heights),
                     len(hands), 100 * half / max(seats, 1),
                     100 * clean / max(len(hands), 1),
                     span, button, clipped, blocked))

    rows.sort()
    print(f"{len(rows)} recordings, by median window width\n")
    print("  win w  win h  tables/frame  capture      recording         "
          " hands  half-read   clean    span  button  clipped  blocked")
    for (w, W, H, name, tpf, tmax, h, n, half, clean,
         span, button, clipped, blocked) in rows:
        print(f"  {w:5.0f}  {h:5.0f}  {tpf:4.1f} (max {tmax})  "
              f"{W}x{H}  {name:<16}  {n:5d}  {half:7.1f}%  {clean:5.1f}%  "
              f"{span:5.1f}%  {button:5.1f}%  {clipped:6.1f}%  {blocked:6.1f}%")

    print("\nMEASURED: half-read seats track WINDOW WIDTH monotonically "
          "across all 23 recordings\n(634px 4.6-6.3%, 715px 1.6-3.8%, 1167px "
          "0.2%, 1502px 0.4%) -- the first footage\nevidence for CLAUDE.md's "
          "6-8 table open risk. But the CLEAN rate tracks table\nCOUNT the "
          "other way: at an identical 715px window, four tables run 39.5-47.2% "
          "clean,\nthree 13.9-28.9%, two 9.5-18.8%. The columns above are for "
          "finding out WHY:\nspan faults say sessions are being cut short, "
          "clipped and blocked say windows are\noverlapping or off-screen.")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
