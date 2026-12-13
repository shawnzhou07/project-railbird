"""Why 2091 hands do not show their ending, split by cause (docs/stats.md 31).

The no-showdown fault -- "N players still holding cards with no showdown" --
is the biggest single block on the clean-hand count, and section 9 says it
pools three different faults without saying in what proportion. This splits
them, over the stored per-frame notes, so the fix is aimed rather than tuned:

    python scripts/ending_census.py ~/railbird-data/out/*.notes.jsonl.gz --fps 8

Buckets, in the order they are decided:

  fragment        the record holds no voluntary action at all, or fewer than
                  FRAGMENT frames. There is nothing here to end.
  swept           the felt CLEARS within SWEEP frames after the record ends.
                  The hand did end, and on time -- what is missing is the
                  last board card and so the winner, not the ending.
  split           the record ends and the next one begins with no sweep
                  between them, so the hand continues into the next record.
                  This is a boundary fault, not a read fault.
  dark            the record runs to the end of the session (nothing after
                  it to say either way).
  lit             neither: the felt neither clears nor is re-dealt, so the
                  plates stayed lit over a boundary that fired for some other
                  reason.

Each bucket is reported with the board length it reached, because that says
which repair it wants: 0 is a board never read at all, 3 or 4 is a street
that went unread, and 5 cannot occur here by construction.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions

FRAGMENT = 6      # frames: at 8 fps, under a second
SWEEP = 24        # frames to look past the record's end for empty felt
TAIL = 4          # frames at the end of a record that must agree on the board


def lit_count(table):
    return sum(1 for s in table.seats if s.has_cards)


def main(paths, fps):
    buckets = collections.Counter()
    boards = collections.defaultdict(collections.Counter)
    spans = collections.defaultdict(list)
    tails = collections.Counter()
    # The headline the repair is judged on, so one run of this script is a
    # before/after: hands carrying no fault at all, which is what counts in a
    # statistic now (docs/stats.md 31).
    clean = 0
    hands_total = flagged = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            obs = session.observations
            by_frame = {o.frame: i for i, o in enumerate(obs)}
            hands = build_hands(session, fps=fps)
            hands_total += len(hands)
            clean += sum(1 for h in hands
                         if not any(o.breaks for o in h.occlusions))
            for hand in hands:
                if not any("no showdown" in (o.cost or "")
                           for o in hand.occlusions):
                    continue
                flagged += 1
                span = hand.frame_end - hand.frame_start + 1
                acted = [a for a in hand.actions
                         if a.kind not in ("post", "ante")]
                end = by_frame.get(hand.frame_end)
                after = obs[end + 1:end + 1 + SWEEP] if end is not None else []
                if not acted or span < FRAGMENT:
                    b = "fragment"
                elif not after:
                    b = "dark"
                elif any(not o.table.board and not o.table.unread
                         and lit_count(o.table) <= 1 for o in after):
                    b = "swept"
                elif any(lit_count(o.table) > lit_count(obs[end].table)
                         for o in after):
                    b = "split"
                else:
                    b = "lit"
                # For the swept bucket the repair on the table is to accept
                # the sweep as the ending. That is only honest where the
                # board was actually being READ at the end -- a tail of
                # unread frames means the board may have moved on without
                # us, and calling the hand ended would write "the turn never
                # came" for a turn nobody looked at.
                if b == "swept":
                    tail = obs[max(0, end - TAIL + 1):end + 1]
                    stable = (tail and not any(o.table.unread for o in tail)
                              and all(len(o.table.board) == len(hand.board)
                                      for o in tail))
                    tails["stable" if stable else "unread or moving"] += 1
                buckets[b] += 1
                boards[b][len(hand.board)] += 1
                spans[b].append(span)

    print(f"\n{hands_total} hands, {clean} carrying no fault at all "
          f"({100 * clean / hands_total:.1f}%), "
          f"{flagged} carrying the no-showdown fault")
    if not flagged:
        return
    for b, n in buckets.most_common():
        med = sorted(spans[b])[len(spans[b]) // 2]
        shape = " ".join(f"board{k}={v}" for k, v in sorted(boards[b].items()))
        print(f"  {b:<9} {n:5d} ({100 * n / flagged:4.1f}%)  "
              f"median {med:4d} frames  {shape}")
    if tails:
        print("\nof the swept hands, the board read over the last "
              f"{TAIL} frames:")
        for k, n in tails.most_common():
            print(f"  {k:<18} {n:5d}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rate = 8.0
    if "--fps" in sys.argv:
        rate = float(sys.argv[sys.argv.index("--fps") + 1])
    main(args, rate)
