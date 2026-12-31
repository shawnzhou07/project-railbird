"""Where does a record that ends just after its own deal come from?

docs/stats.md 41.4 split the button audit's residue and 55 confirmed the
split on the 38 new recordings: of 115 records the audit refuses with ONE
uncontradicted seat after the deal, 107 fail on the SPAN rather than on
legibility -- the record holds fewer than BUTTON_HOLD_S frames after its own
first deal. A hand does not end two seconds after the cards go out, so the
boundary is wrong. There are two ways it can be wrong and they want opposite
repairs:

  cut short   the deal sits at the START of a short record, and the rest of
              the hand is in the NEXT record, which has no deal of its own.
              A boundary fired mid-hand. Repair: the boundary that fired.
  cut late    the deal sits at the END of a long record, so the frames before
              it belong to the PREVIOUS hand -- the boundary came too late and
              this record covers the tail of one hand and the head of another.
              Repair: place a boundary AT the deal.

This asks which, per record, and what the successor looks like, so the two are
counted rather than guessed. Read-only; replays stored notes, no video.

    python scripts/short_tail_probe.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from railbird.replay import load as load_notes
from railbird.tracker import (BUTTON_HOLD_S, DEMOTES, MERGE_S,
                              _deal_indices, _frames, _lit_series,
                              build_hands, post_deal_button, table_sessions)


def main(paths, fps=8.0):
    hold = _frames(BUTTON_HOLD_S, fps)
    # The tracker's own rule, not a copy of it: two rises closer than MERGE_S
    # are one dealing animation (docs/stats.md 41.5, 56).
    dmerge = _frames(MERGE_S, fps)
    shapes = collections.Counter()
    tails, heads, lens, gaps = [], [], [], []
    successor = collections.Counter()
    faults = collections.Counter()
    total_records = 0

    for path in paths:
        states, _ = load_notes(str(path))
        for session in table_sessions(states, video_id="probe", fps=fps):
            hands = build_hands(session, fps=fps)
            spans = {h.hand_no: [o for o in session.observations
                                 if h.frame_start <= o.frame <= h.frame_end]
                     for h in hands}
            total_records += len(hands)
            for i, h in enumerate(hands):
                tables = [o.table for o in spans[h.hand_no]]
                if not tables:
                    continue
                deals = sorted(_deal_indices(_lit_series(tables), merge=dmerge))
                if not deals:
                    continue
                tail = len(tables) - deals[0]
                if tail >= hold:
                    continue
                seat, why, readable, _ = post_deal_button(tables, fps)
                if seat is not None:
                    continue
                lens.append(len(tables))
                tails.append(tail)
                heads.append(deals[0])
                if deals[0] <= hold:
                    shapes["deal at the START: the record was cut short"] += 1
                else:
                    shapes["deal at the END: the boundary came too late"] += 1
                for o in h.occlusions:
                    if o.breaks in DEMOTES:
                        faults[o.breaks] += 1
                if i + 1 < len(hands):
                    nxt = [o.table for o in spans[hands[i + 1].hand_no]]
                    nd = sorted(_deal_indices(_lit_series(nxt), merge=dmerge))
                    if not nd:
                        successor["successor has NO deal of its own"] += 1
                    else:
                        # How far is the successor's first deal from this
                        # record's? If it is inside MERGE_S it is the SECOND
                        # rise of one dealing animation, not a second hand.
                        gap = (len(tables) - deals[0]) + nd[0]
                        gaps.append(gap)
                        successor["successor deals again within MERGE_S"
                                  if gap <= hold else
                                  "successor deals again later"] += 1
                else:
                    successor["last record of the session"] += 1

    print(f"{len(paths)} artifacts, {total_records} records")
    print(f"{sum(shapes.values())} records end under {hold} frames after "
          f"their own first deal AND keep no button\n")
    for k, n in shapes.most_common():
        print(f"  {k:<48} {n:5d}")
    print()
    for k, n in successor.most_common():
        print(f"  {k:<48} {n:5d}")
    print("\ndemoting faults these records carry")
    for k, n in faults.most_common():
        print(f"  {k:<48} {n:5d}")
    if lens:
        print(f"\n  record length  median {statistics.median(lens):.0f} frames"
              f"  (min {min(lens)}, max {max(lens)})")
        print(f"  frames before the deal  median {statistics.median(heads):.0f}")
        print(f"  frames after the deal   median {statistics.median(tails):.0f}")
    if gaps:
        print(f"  deal-to-next-deal gap   median {statistics.median(gaps):.0f}"
              f" frames  (min {min(gaps)}, max {max(gaps)})")
        import collections as _c
        hist = _c.Counter(min(g, 40) for g in gaps)
        print("  gap histogram (40 = 40+):")
        for g in sorted(hist):
            print(f"    {g:3d}  {'#' * min(60, hist[g])} {hist[g]}")


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(argv)
