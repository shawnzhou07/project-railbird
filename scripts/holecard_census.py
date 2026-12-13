"""Why 1067 hands read one of a seat's two hole cards, and whose seat it is.

Second on the sole-reason ranking after the button, and the only one of the
top four that is neither boundary work nor a money gate: 374 hands whose ONLY
fault is a seat showing one card where a hand has two (docs/stats.md 32.3).

`_hand` already prefers the widest reading a seat ever gave -- two cards beat
one however often the one was seen -- so a flagged seat is one that NEVER
showed two cards in any frame, or one that showed two and had them rejected.
Which of those it is decides where the repair goes, and so does whose seat it
is: the hero's own cards are face up for the whole hand, while an opponent's
are face up only at showdown, so the two are different detectors failing.

    python scripts/holecard_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions


def main(paths, fps=8.0):
    whose = collections.Counter()
    widest = collections.Counter()
    runs = collections.Counter()
    board_at = collections.Counter()
    seats = hands_flagged = total = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            obs = session.observations
            by_frame = {o.frame: o for o in obs}
            for hand in build_hands(session, fps=fps):
                total += 1
                half = [s for s in hand.seats
                        if s.hole_cards and len(s.hole_cards) < 2]
                if not half:
                    continue
                hands_flagged += 1
                board_at[len(hand.board)] += 1
                for s in half:
                    seats += 1
                    whose["hero" if s.is_hero else "opponent"] += 1
                    # What the frames themselves held for this seat: the most
                    # cards ever read at once, and how many frames read any.
                    best = 0
                    saw = 0
                    for f in range(hand.frame_start, hand.frame_end + 1):
                        o = by_frame.get(f)
                        if o is None:
                            continue
                        for st in o.table.seats:
                            if st.seat != s.seat:
                                continue
                            n = len(st.hole_cards or [])
                            best = max(best, n)
                            saw += 1 if n else 0
                    widest[f"{best} card(s) at best"] += 1
                    runs[min(saw, 10)] += 1

    print(f"\n{total} hands, {hands_flagged} with a half-read seat, "
          f"{seats} such seats")
    if not seats:
        return
    print("\nwhose seat")
    for k, n in whose.most_common():
        print(f"  {k:<10} {n:5d} ({100 * n / seats:4.1f}%)")
    print("\nmost cards ever read at that seat in one frame")
    for k, n in widest.most_common():
        print(f"  {k:<18} {n:5d}")
    print("\nframes that read ANY card there (10 means 10 or more)")
    for k, n in sorted(runs.items()):
        print(f"  {k:>3} frames  {n:5d}")
    print("\nboard length of the hand it was in")
    for k, n in sorted(board_at.items()):
        print(f"  board {k}  {n:5d}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
