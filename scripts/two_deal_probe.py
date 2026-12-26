"""Records that cover two deals: what stopped the boundary being placed?

`unexplained_census.py` splits the button audit's residue and names "two deals
in one record" as a bucket wanting a boundary repair rather than a read repair
(docs/stats.md 38.1). It does not say WHY the boundary was not placed, and
`hand_boundaries` has exactly three ways to lose a candidate it detected:

  no empty felt     the candidate sits on a non-empty board and there is no
                    empty frame between it and the previous boundary, so it is
                    DROPPED outright -- `if not back: continue`. The docstring
                    names this and accepts the cost: "the record is then two
                    hands".
  collapsed         the candidate is the deal of the hand that began at the
                    preceding sweep, so it is folded into it. Correct by
                    construction and not a loss.
  merged            two candidates within MERGE_S become one.

A deal is not a detector firing, it is the lit-plate count rising by DEAL_RISE,
and plates cannot light mid-hand because folding is irreversible. So a DROPPED
deal is the one shape worth looking at: the boundary rule overruled a rule.

This replays the stored frame reads and counts, per record that holds more than
one deal inside its own span, which of the three it was -- and for the dropped
ones, why there was no empty felt to slide back to: a board genuinely still on
the felt, or a stretch of UNREAD frames carrying the old board forward.

    python scripts/two_deal_probe.py ~/railbird-data/out/*.notes.jsonl.gz

No video, no database, no re-parse.
"""
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from railbird import tracker
from railbird.replay import load as load_notes
from railbird.tracker import (DEAL_RISE, DEMOTES, build_hands, table_sessions,
                              _deal_indices, _lit_series, _median3)


def _believable_board(obs):
    """The board series `hand_boundaries` works on, and whether it was read."""
    believable = []
    carried = []
    for o in obs:
        n = len(o.table.board)
        was_carried = False
        if n in (1, 2) or o.table.unread:
            n = believable[-1] if believable else 0
            was_carried = True
        believable.append(n)
        carried.append(was_carried)
    return _median3(believable), carried


FPS = 8.0            # INGEST_FPS; the notes were written at it


def main(argv):
    files = [a for a in argv[1:] if not a.startswith("--")]
    if not files:
        print(__doc__)
        return 2

    kinds = collections.Counter()
    why_no_felt = collections.Counter()
    gaps = collections.defaultdict(list)
    records = 0
    two_deal = 0
    sole_button = 0
    hands_seen = 0

    for path in files:
        states, _report = load_notes(path)
        if not states:
            continue
        video_id = os.path.basename(path).split(".")[0]
        for session in table_sessions(states, video_id, fps=FPS):
            fps = FPS
            obs = session.observations
            if len(obs) < 2:
                continue
            bounds = tracker.hand_boundaries(obs, fps=fps)
            at = sorted(b.frame for b in bounds)
            board, carried = _believable_board(obs)
            lit = _lit_series([o.table for o in obs])
            # Coalesce: the dealing animation lights the plates in two steps
            # and reads as two rises a second apart. Two deals closer together
            # than MERGE_S are one deal, which is why `hand_boundaries` merges
            # candidates at that distance -- measured on the smallest twelve
            # artifacts, every "two deal" record was a pair 8 to 12 frames
            # apart with the boundary correctly placed on it.
            merge_f = tracker._frames(tracker.MERGE_S, fps)
            deals = []
            for d in sorted(_deal_indices(lit)):
                if deals and d - deals[-1] <= merge_f:
                    continue
                deals.append(d)
            index_of = {o.frame: i for i, o in enumerate(obs)}
            edges = [index_of[f] for f in at if f in index_of]

            try:
                hands = build_hands(session, fps=fps)
            except Exception:
                hands = []
            hands_seen += len(hands)
            # Which hand record each frame index belongs to.
            starts = sorted(set([0] + edges))
            for k, lo in enumerate(starts):
                hi = starts[k + 1] - 1 if k + 1 < len(starts) else len(obs) - 1
                records += 1
                inside = [d for d in deals if lo < d <= hi]
                if len(inside) < 2:
                    continue
                two_deal += 1
                gaps["frames between the two deals"].append(inside[1] - inside[0])
                # The second deal was detected. Why is there no edge at it?
                later = inside[1]
                if any(abs(e - later) <= tracker._frames(tracker.MERGE_S, fps)
                       for e in edges):
                    kinds["an edge IS within MERGE_S of the second deal"] += 1
                    continue
                if board[later] == 0:
                    kinds["empty felt at the deal, but no edge "
                          "(collapsed into the sweep)"] += 1
                    continue
                kinds["dropped: board not empty and no empty felt behind it"] += 1
                back = [j for j in range(lo, later) if board[j] == 0]
                if not back:
                    frames_carried = sum(1 for j in range(lo, later)
                                         if carried[j])
                    if frames_carried:
                        why_no_felt["no empty frame: the board was CARRIED "
                                    "over unread frames"] += 1
                        gaps["unread frames carrying the board"].append(
                            frames_carried)
                    else:
                        why_no_felt["no empty frame: the board really was "
                                    "on the felt throughout"] += 1
                else:
                    why_no_felt["empty felt existed but behind the previous "
                                "boundary"] += 1

    print(f"\n{len(files)} artifacts, {records} records, {hands_seen} hands")
    print(f"{two_deal} records hold TWO OR MORE deals inside their own span "
          f"({_pct(two_deal, records)})\n")
    if not two_deal:
        return 0
    print(f"{'what became of the second deal':<62} {'records':>8}")
    for kind, n in kinds.most_common():
        print(f"  {kind:<60} {n:8d}")
    if why_no_felt:
        print(f"\n{'why the dropped ones had no empty felt':<62} {'records':>8}")
        for kind, n in why_no_felt.most_common():
            print(f"  {kind:<60} {n:8d}")
    print()
    for label, vals in gaps.items():
        if vals:
            print(f"  {label:<48} median {statistics.median(vals):6.0f} "
                  f"max {max(vals):6d}")
    return 0


def _pct(n, d):
    return f"{100.0 * n / d:.1f}%" if d else "n/a"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
