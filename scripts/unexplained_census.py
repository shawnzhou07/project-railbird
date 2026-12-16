"""The residue of the button audit: step-0 pairs nothing explains.

`scripts/step0_census.py` split the pairs of adjacent records reading the SAME
button into five buckets and found two thirds of them were a boundary problem
(no deal observed in one of the two), which `_audit_buttons` now declines to
read as a contradiction. What it left was ~150 pairs in the "unexplained"
bucket: both records saw their own deal, both played a hand, the next seat was
occupied, median 174 frames -- and the disc still did not move. docs/stats.md
35.

This asks what is wrong INSIDE those records, because the candidates want
different repairs and all of them are visible in the notes:

  two deals in one record  the record covers two hands, so `from_deal` spans
                           both discs, never settles, and the button falls
                           back to the modal over the WHOLE record -- which is
                           the stale-read failure 877f78a fixed, reintroduced
                           for multi-deal records. Repair: boundaries, or a
                           modal taken from the last deal.
  the disc never settled   the post-deal span held no value for BUTTON_HOLD_S,
                           so the modal over the whole record stands and the
                           pre-deal frames are voting. Repair: the read.
  the right seat was seen  the seat the disc SHOULD have reached was read as
                           the button in some frame of the later record and
                           outvoted. Repair: the vote, not the detector.
  the right seat never was the expected seat is never the disc in any frame of
                           either record. The detector did not see it at all.

It also reports how many of the pairs the audit can now localise blame in -- a
step of one on the outer side of exactly one of the two -- since those cost one
hand rather than two.

    python scripts/unexplained_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import (BUTTON_HOLD_S, DEMOTES, build_hands, table_sessions,
                              _deal_indices, _frames, _lit_series,
                              _stable_buttons)


def ring_of(hand):
    return {s.seat for s in hand.seats if s.dealt_in is not False}


def played(hand):
    money = hand.commitments is not None and hand.commitments.raises > 0
    return bool(hand.board) or bool(hand.actions) or money


def sole_position(hand):
    breaks = {o.breaks for o in hand.occlusions if o.breaks in DEMOTES}
    return breaks == {"position"}


def post_deal(tables, fps):
    """What `_hand` sees of the disc after this record's own deal.

    Returns (settled, why, readable, distinct) where `settled` is whether the
    record keeps the post-deal read at all -- BOTH the tests `_hand` applies,
    the consecutive settle and the gap-tolerant unanimity -- and `why` names
    the reason it does not, since that is what says which repair is left.
    """
    deals = sorted(_deal_indices(_lit_series(tables)))
    from_deal = tables[deals[0]:] if deals else tables
    hold = _frames(BUTTON_HOLD_S, fps)
    reads = [t.dealer_seat for t in from_deal]
    seen = {b for b in _stable_buttons(reads, hold) if b is not None}
    distinct = {r for r in reads if r is not None}
    readable = len(reads) - reads.count(None)
    if (len(seen) == 1 or len(distinct) == 1) and readable >= hold:
        return True, "settled", readable, len(distinct)
    if not distinct:
        why = "the disc was never read after the deal at all"
    elif len(distinct) == 1 and readable < hold:
        why = f"one seat, but only {readable} readable frames (needs {hold})"
    elif readable < hold:
        why = f"several seats and only {readable} readable frames"
    else:
        why = f"{len(distinct)} seats read after the deal, no run of {hold}"
    return False, why, readable, len(distinct)


def settles(tables, fps):
    return post_deal(tables, fps)[0]


def main(paths, fps=8.0):
    buckets = collections.Counter()
    sole = collections.Counter()
    lengths = collections.defaultdict(list)
    localised = collections.Counter()
    unsettled = collections.Counter()
    unsettled_frames = collections.defaultdict(list)
    pairs = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            hands = build_hands(session, fps=fps)
            spans = {h.hand_no: [o for o in session.observations
                                 if h.frame_start <= o.frame <= h.frame_end]
                     for h in hands}

            def deals_in(hand):
                return sorted(_deal_indices(_lit_series(
                    [o.table for o in spans[hand.hand_no]])))

            for i, (a, b) in enumerate(zip(hands, hands[1:])):
                if a.button_seat is None or b.button_seat is None:
                    continue
                if a.button_seat != b.button_seat:
                    continue
                # Only the residue: both records saw their own deal, both
                # played, and the seat the disc should have reached was in
                # its chair. Everything else is already characterised.
                if not (deals_in(a) and deals_in(b)):
                    continue
                if not (played(a) and played(b)):
                    continue
                ring = sorted(ring_of(a) | {b.button_seat})
                if a.button_seat not in ring or len(ring) < 2:
                    continue
                nxt = ring[(ring.index(a.button_seat) + 1) % len(ring)]
                if nxt not in ring_of(b):
                    continue

                pairs += 1
                tables_a = [o.table for o in spans[a.hand_no]]
                tables_b = [o.table for o in spans[b.hand_no]]
                if len(deals_in(a)) > 1 or len(deals_in(b)) > 1:
                    kind = "two deals in one record (it covers two hands)"
                elif not settles(tables_a, fps) or not settles(tables_b, fps):
                    kind = "the disc never settled after the deal"
                    # And WHY it did not, per record, because the four
                    # reasons want four different repairs and only one of
                    # them is about the vote.
                    for t in (tables_a, tables_b):
                        ok, why, readable, _ = post_deal(t, fps)
                        if not ok:
                            unsettled[why] += 1
                            unsettled_frames[why].append(readable)
                elif nxt in {t.dealer_seat for t in tables_b}:
                    kind = "the right seat WAS read as the disc, and outvoted"
                else:
                    kind = "the right seat was never read as the disc at all"
                buckets[kind] += 1
                for h in (a, b):
                    lengths[kind].append(h.frame_end - h.frame_start + 1)
                    if sole_position(h):
                        sole[kind] += 1
                # Blame is localisable when exactly one of the two is
                # corroborated by a step of one on its OUTER side.
                before = hands[i - 1].button_seat if i else None
                after = hands[i + 2].button_seat if i + 2 < len(hands) else None
                a_ok = before is not None and before in ring and (
                    (ring.index(a.button_seat) - ring.index(before))
                    % len(ring) == 1)
                b_ok = after is not None and after in ring and (
                    (ring.index(after) - ring.index(b.button_seat))
                    % len(ring) == 1)
                if a_ok != b_ok:
                    localised[kind] += 1

    print(f"\n{pairs} step-0 pairs with no other explanation")
    if not pairs:
        return
    print(f"{'bucket':<52} {'pairs':>6} {'sole':>6} {'local':>6} "
          f"{'median frames':>14}")
    for kind, n in buckets.most_common():
        print(f"  {kind:<50} {n:6d} {sole[kind]:6d} {localised[kind]:6d} "
              f"{statistics.median(lengths[kind]):14.0f}")
    print("\n`sole` counts HANDS (two per pair) whose only demoting fault is "
          "POSITION.\n`local` counts pairs where exactly one of the two is "
          "corroborated from outside,\nso the audit now costs one hand rather "
          "than two.")
    if unsettled:
        print(f"\nWhy the post-deal span was not kept, per RECORD "
              f"({sum(unsettled.values())} records):")
        print(f"{'reason':<52} {'records':>8} {'median readable':>16}")
        for why, n in unsettled.most_common():
            print(f"  {why:<50} {n:8d} "
                  f"{statistics.median(unsettled_frames[why]):16.0f}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
