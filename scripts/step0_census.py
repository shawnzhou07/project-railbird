"""What the step-0 pairs actually ARE -- the 75% of button refusals nobody has
characterised.

Three quarters of the audit's refusals (979 of 1290 hands, 1030 pairs) are two
adjacent records reading the SAME button, which two real consecutive hands
never do. Two attempts to extract a better button read from the post-deal
frames have now been measured and refuted in opposite directions (docs/stats.md
34.6), so the reads themselves are probably not what is wrong. This asks what
the pairs look like instead, because the candidate causes want completely
different repairs:

  one hand twice     a boundary fired inside a hand, so the second record is
                     the same hand and SHOULD read the same button. Fixed by
                     boundaries, not by the audit. (`_rejoin_one_hand` already
                     fuses what it can prove; 23 were measured this way.)
  a fragment         one of the two is a sliver -- no deal in it, or a span
                     shorter than a hand can be. Nothing was dealt, so nothing
                     advanced, and the audit is comparing a record to a
                     non-record.
  never played       a record with no board, no action and no money: a hand
                     that was cancelled or never began. The button does not
                     advance over one of those, so the REPEAT IS CORRECT and
                     the audit is refusing two good hands for it.
  seat turnover      the seat the button should have moved to is not dealt in
                     the later hand. Online rooms do not all advance the disc
                     the same way when the next seat empties.
  unexplained        both records look like whole hands and the next seat was
                     occupied. These are the ones that are genuinely wrong.

Per bucket it prints the pair count, how many of the hands in it carry POSITION
as their ONLY fault (i.e. how many go clean if that bucket is answered), and
the median record length in frames, so a bucket full of slivers is visible as
one.

    python scripts/step0_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import (DEMOTES, build_hands, table_sessions,
                              _deal_indices, _lit_series)


def ring_of(hand):
    return {s.seat for s in hand.seats if s.dealt_in is not False}


def played(hand):
    """Did anything happen in this record at all?"""
    money = hand.commitments is not None and hand.commitments.raises > 0
    return bool(hand.board) or bool(hand.actions) or money


def sole_position(hand):
    """POSITION is the only thing keeping this hand out of every statistic."""
    breaks = {o.breaks for o in hand.occlusions if o.breaks in DEMOTES}
    return breaks == {"position"}


def main(paths, fps=8.0):
    buckets = collections.Counter()
    sole = collections.Counter()
    lengths = collections.defaultdict(list)
    pairs = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            hands = build_hands(session, fps=fps)
            spans = {h.hand_no: [o for o in session.observations
                                 if h.frame_start <= o.frame <= h.frame_end]
                     for h in hands}
            for a, b in zip(hands, hands[1:]):
                if a.button_seat is None or b.button_seat is None:
                    continue
                if a.button_seat != b.button_seat:
                    continue
                pairs += 1
                dealt = {h.hand_no: bool(_deal_indices(
                    _lit_series([o.table for o in spans[h.hand_no]])))
                    for h in (a, b)}
                ring = sorted(ring_of(a) | {b.button_seat})
                nxt = (ring[(ring.index(a.button_seat) + 1) % len(ring)]
                       if a.button_seat in ring and len(ring) > 1 else None)

                if not dealt[b.hand_no] and not played(b):
                    kind = "one hand twice (no deal, nothing played in B)"
                elif not dealt[b.hand_no] or not dealt[a.hand_no]:
                    kind = "a fragment (no deal observed in one of them)"
                elif not played(a) or not played(b):
                    kind = "never played (no board, no action, no money)"
                elif nxt is not None and nxt not in ring_of(b):
                    kind = "seat turnover (the next seat is not dealt in B)"
                else:
                    kind = "unexplained (two whole hands, next seat occupied)"
                buckets[kind] += 1
                for h in (a, b):
                    lengths[kind].append(h.frame_end - h.frame_start + 1)
                    if sole_position(h):
                        sole[kind] += 1

    print(f"\n{pairs} adjacent pairs reading the SAME button")
    if not pairs:
        return
    print(f"{'bucket':<52} {'pairs':>6} {'sole':>6} {'median frames':>14}")
    for kind, n in buckets.most_common():
        print(f"  {kind:<50} {n:6d} {sole[kind]:6d} "
              f"{statistics.median(lengths[kind]):14.0f}")
    print("\n`sole` counts HANDS (two per pair) whose only demoting fault is "
          "POSITION, i.e. hands that go clean if that bucket is answered.")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
