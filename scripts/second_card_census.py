"""The hero's missing second card: never detected, or detected and misfiled?

MEASURED (`scripts/holecard_census.py`, 23 recordings): 1355 seats come back
holding one card of two, 811 of them the HERO's -- whose cards are face up
from the deal to the muck -- and every one of those seats had ten or more
frames that read a card there. 1075 never showed two cards in any single
frame. So a card that could be seen for the whole hand went unread over dozens
of chances, which is one of exactly two faults:

  not detected   `cards.py` never found a second face. The repair is in the
                 card reader.
  misfiled       it WAS found and went somewhere else. `frame._split` assigns
                 a run of cards to the nearest chair within HOLE_RADIUS
                 (0.15) and everything else to the board, so a second card
                 sitting a little further out lands on the board instead --
                 and that would also explain boards reading counts no street
                 deals (340 hands).

This asks which, off the per-card reads the notes already carry: for every
frame where a half-read seat showed exactly one hole card, how far the nearest
BOARD card sat from that seat's anchor. A board card just outside the radius
is a misfiled hole card; nothing near the seat means nothing was detected.

Older notes have no `board_reads`/`hole_reads` -- they predate those fields --
so coverage is reported rather than assumed.

    python scripts/second_card_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import HOLE_RADIUS
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions

BANDS = ((HOLE_RADIUS, 0.18), (0.18, 0.20), (0.20, 0.22), (0.22, 0.25))


def band(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo:.2f}-{hi:.2f} from the anchor"
    return "0.25 or further" if d >= 0.25 else f"under {HOLE_RADIUS}"


def main(paths, fps=8.0):
    nearest = collections.Counter()
    per_seat = collections.Counter()
    coverage = collections.Counter()
    frames_seen = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            obs = session.observations
            by_frame = {o.frame: o for o in obs}
            for hand in build_hands(session, fps=fps):
                half = [s for s in hand.seats
                        if s.hole_cards and len(s.hole_cards) < 2]
                for s in half:
                    closest = None
                    for f in range(hand.frame_start, hand.frame_end + 1):
                        o = by_frame.get(f)
                        if o is None:
                            continue
                        reads = o.table.board_reads or []
                        coverage["frames with board reads" if reads
                                 else "frames without"] += 1
                        st = next((x for x in o.table.seats
                                   if x.seat == s.seat), None)
                        if st is None or len(st.hole_cards or []) != 1:
                            continue
                        frames_seen += 1
                        if not reads:
                            nearest["no board card read in the frame"] += 1
                            continue
                        d = min(math.dist(c.rel, st.anchor) for c in reads)
                        nearest[band(d)] += 1
                        closest = d if closest is None else min(closest, d)
                    if closest is not None:
                        per_seat[band(closest)] += 1
                    else:
                        per_seat["nothing to compare"] += 1

    print(f"\n{frames_seen} frames where a half-read seat showed one card")
    for k, n in coverage.most_common():
        print(f"  {k:<28} {n:7d}")
    if not frames_seen:
        return
    print("\nnearest board card to that seat, per FRAME")
    for k, n in nearest.most_common():
        print(f"  {k:<32} {n:7d} ({100 * n / frames_seen:4.1f}%)")
    print("\nand per SEAT, taking its closest frame")
    for k, n in per_seat.most_common():
        print(f"  {k:<32} {n:5d}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
