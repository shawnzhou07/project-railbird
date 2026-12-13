"""Why 2091 hands do not show their ending, split by cause (docs/stats.md 31).

The no-showdown fault -- "N players still holding cards with no showdown" --
is the biggest single block on the clean-hand count, and section 9 says it
pools three different faults without saying in what proportion. This splits
them, over the stored per-frame notes, so the fix is aimed rather than tuned:

    python scripts/ending_census.py ~/railbird-data/out/*.notes.jsonl.gz --fps 8

Buckets, in the order they are decided, and they follow the rule `_hand` now
applies rather than a taxonomy of their own:

  fragment        no voluntary action at all, or fewer than FRAGMENT frames.
                  There is nothing here to end.
  no board        the record never read a board card. The felt is empty in
                  every frame of such a hand AND of whatever follows it, so a
                  sweep cannot speak for it -- the same reason the boundary
                  veto cannot (tracker.hand_boundaries). Unknowable from the
                  board; it wants the money channel or a lit-count drop.
  swept           cards on the felt at the record's end, none on it within
                  SWEEP frames after. The hand DID end: what is missing is
                  the last board card and the winner, not the ending. This is
                  the bucket the repair clears, and only where the board was
                  stable over the record's last TAIL frames.
  redealt         no sweep, but more plates lit shortly after than at the
                  end: a deal we cannot pair with a clearing of the felt.
  dark            the record runs to the end of the session.
  lit             none of the above: the felt neither cleared nor was
                  re-dealt.

Each bucket is reported with the board length it reached, because that says
which repair it wants: 3 or 4 is a street that went unread, and 5 cannot
occur here by construction.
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
PRESENCE = 2      # frames a deal must hold for, as tracker.PRESENCE_MIN_FRAMES


def lit_count(table):
    return sum(1 for s in table.seats if s.has_cards)


def main(paths, fps):
    buckets = collections.Counter()
    boards = collections.defaultdict(collections.Counter)
    spans = collections.defaultdict(list)
    tails = collections.Counter()
    after_no_board = collections.Counter()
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
                elif not hand.board:
                    b = "no board"
                elif not after:
                    b = "dark"
                elif any(not o.table.board and not o.table.unread
                         for o in after):
                    b = "swept"
                elif any(lit_count(o.table) > lit_count(obs[end].table)
                         for o in after):
                    b = "redealt"
                else:
                    b = "lit"
                # For the swept bucket the repair on the table is to accept
                # the sweep as the ending. That is only honest where the
                # board was actually being READ at the end -- a tail of
                # unread frames means the board may have moved on without
                # us, and calling the hand ended would write "the turn never
                # came" for a turn nobody looked at.
                # The `no board` bucket is where the fault now lives, and the
                # board cannot speak for it at all. So ask what else the
                # frames after the record say about a hand having ended --
                # each of these is a rules-level signal, not a detector: the
                # button advances exactly once per hand, and cards being
                # dealt means a hand began.
                if b == "no board":
                    moved = any(o.table.dealer_seat is not None
                                and hand.button_seat is not None
                                and o.table.dealer_seat != hand.button_seat
                                for o in after)
                    end_lit = lit_count(obs[end].table)
                    dealt = sum(1 for o in after
                                if lit_count(o.table) > end_lit)
                    signal = ("button moved" if moved else
                              "cards dealt" if dealt >= PRESENCE else
                              "nothing after")
                    after_no_board[signal] += 1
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
    if after_no_board:
        print("\nof the hands that never read a board, what the frames after "
              "the record show:")
        for k, n in after_no_board.most_common():
            print(f"  {k:<16} {n:5d}")
    if tails:
        print("\nof the swept hands, the board read over the last "
              f"{TAIL} frames:")
        for k, n in tails.most_common():
            print(f"  {k:<18} {n:5d}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        # Drop the VALUE as well as the flag. It was only dropping the flag,
        # so "8" arrived as a 24th file and the run died on it -- after five
        # minutes of work, at the very end.
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
