"""Does the corpus's CAPTURE RESOLUTION explain the unread cards and names?

MEASURED while choosing a clip for the chair probe: only ONE of the 23
recordings is shot at the resolution CLAUDE.md's verified findings are written
against (~2376x1698). Fourteen are about 1440x1050 and five about 1920x940, so
in most of the corpus a window is around 60% of the documented size and seat
text is nearer 7px than 12px -- the regime CLAUDE.md says may be below what
Tesseract can read at any upscale, and says is a CAPTURE-side fix rather than
a thresholding one.

That is a better candidate for the hero's missing second card than any
geometry: the chair probe found every one of chair 0's cards sitting at
0.080-0.096 against a radius of 0.15, with a clean empty gap out to 0.234, so
nothing is marginal in the split -- but it was run on the one clip that is NOT
representative.

This tests the hypothesis across the whole corpus without any video, because
every FrameState carries the frame's own width and height. Per recording it
reports the capture size beside the rates that should degrade with it:
half-read seats, unreadable seat names, boards no street deals, and the clean
rate. If the rates track the width, the fix is the capture and no detector
change will buy much.

    python scripts/resolution_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions


def main(paths, fps=8.0):
    rows = []
    for path in paths:
        states, _ = load_notes(path)
        if not states:
            continue
        sizes = collections.Counter((s.width, s.height) for s in states)
        (w, h), _ = sizes.most_common(1)[0]
        hands = []
        for session in table_sessions(states, video_id="census", fps=fps):
            hands.extend(build_hands(session, fps=fps))
        if not hands:
            continue
        seats = sum(len(x.seats) for x in hands)
        half = sum(1 for x in hands for s in x.seats
                   if s.hole_cards and len(s.hole_cards) < 2)
        noname = sum(1 for x in hands for s in x.seats if s.name_raw is None)
        clean = sum(1 for x in hands if not any(o.breaks for o in x.occlusions))
        board = sum(1 for x in hands
                    if any("no street deals" in (o.cost or "")
                           for o in x.occlusions))
        rows.append((w, h, os.path.basename(path)[:16], len(hands), seats,
                     half, noname, board, clean))

    rows.sort()
    print(f"{len(rows)} recordings, by capture width\n")
    print("  width x height   recording          hands  seats  half-read  "
          "no name  bad board   clean")
    for w, h, name, n, seats, half, noname, board, clean in rows:
        print(f"  {w:5d} x {h:5d}   {name:<16}  {n:5d}  {seats:5d}  "
              f"{100 * half / max(seats, 1):8.1f}%  "
              f"{100 * noname / max(seats, 1):6.1f}%  "
              f"{100 * board / max(n, 1):8.1f}%  "
              f"{100 * clean / max(n, 1):5.1f}%")

    print("\nby capture size")
    agg = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for w, h, _, n, seats, half, noname, board, clean in rows:
        a = agg[(w, h)]
        a[0] += n; a[1] += seats; a[2] += half
        a[3] += noname; a[4] += board; a[5] += clean
    for (w, h), a in sorted(agg.items()):
        n, seats, half, noname, board, clean = a
        print(f"  {w:5d} x {h:5d}  {n:5d} hands  half-read "
              f"{100 * half / max(seats, 1):5.1f}%  no name "
              f"{100 * noname / max(seats, 1):5.1f}%  bad board "
              f"{100 * board / max(n, 1):5.1f}%  clean "
              f"{100 * clean / max(n, 1):5.1f}%")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
