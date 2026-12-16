"""Why 1,800 hands are flagged as cut at a session edge, and what closes it.

    python scripts/edge_census.py ~/railbird-data/out/*.notes.jsonl.gz --fps 8

Two faults, "hand begins before the observed span" and "hand ends after the
observed span", are carried by roughly one hand in seven. Each is a fact
about the TABLE SESSION rather than about the hand: a session's first record
carries the first unless it saw its own deal, its last record carries the
second unless it saw its own ending, so the census of the fault is largely a
census of how many sessions there are. This script says where those session
edges come from, which is what decides what to build:

  video edge      the session runs to the first or last frame the recording
                  has of ANY table. Only joining two FILES can close this --
                  railbird/stitch.py, already built, applied by `rebuild`.
  interior edge   the recording kept running and kept reading other tables;
                  this table alone went away. Either the user left it, or
                  the window detector lost it (a dialog, a raised window, a
                  retile). `tracker.SESSION_GAP_S` is three seconds, so the
                  second case reaches here easily.

For every interior seam -- two spans of one table, in one file, with a gap
between them -- it then asks `stitch.continues_within`, the same roster vote
and stack rule the file-boundary join uses, and reports:

  * the distribution of seam gaps,
  * the verdict at each candidate REJOIN_GAP_S, and
  * what rejoining at that limit does to the edge flags and to the clean-hand
    count, by actually rebuilding the hands both ways.

RUN 2026-12-15, 70 recordings, and it is what set REJOIN_GAP_S (see the note
on that constant and docs/stats.md 40): 2,990 sessions, 5,003 edge flags,
3,758 clean. Only 387 session edges sit at a VIDEO edge; 2,776 starts and
2,817 ends are interior, so the fault is overwhelmingly within-file
fragmentation. Rejoining at 60s closes 634 of 2,558 seams -> 2,356 sessions,
3,884 edge flags, 3,847 clean. Half of all seams (1,279) are refused by the
roster at any gap, and that is where the next tranche is.

Nothing here decodes video and nothing is written. It reads the stored notes
only, so it is the cheap layer (docs/stats.md 23).
"""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.stitch import REJOIN_GAP_S, continues_within, rejoin_within
from railbird.tracker import build_hands, table_sessions

EDGE_START = "hand begins before the observed span"
EDGE_END = "hand ends after the observed span"
# Each limit costs a full rebuild of every hand in the corpus, on top of the
# as-parsed one, so three is the default rather than the whole curve. The
# quantiles and the refusal reasons are printed whatever the limits are, and
# they are what says where to look; pass --limits to widen it afterwards.
LIMITS = [10.0, 60.0, 300.0]


def _counts(sessions, fps):
    """(hands, clean, begins-before, ends-after) over a set of sessions."""
    hands = clean = starts = ends = 0
    for s in sessions:
        for h in build_hands(s, fps=fps):
            hands += 1
            clean += h.validity == "ok"
            costs = {o.cost for o in h.occlusions if o.cost}
            starts += EDGE_START in costs
            ends += EDGE_END in costs
    return hands, clean, starts, ends


def main(paths, fps, limits):
    tot = collections.Counter()
    gaps = []
    refusals = collections.Counter()
    at_limit = {lim: collections.Counter() for lim in limits}

    for path in paths:
        states, _ = load_notes(path)
        if not states:
            print(f"{os.path.basename(path)}: no frame states", file=sys.stderr)
            continue
        video_id = os.path.basename(path).split(".")[0]
        sessions = table_sessions(states, video_id, fps=fps)
        first, last = states[0].frame_index, states[-1].frame_index

        tot["recordings"] += 1
        tot["sessions"] += len(sessions)
        for s in sessions:
            tot["at the video's first frame"] += s.frame_start <= first
            tot["at the video's last frame"] += s.frame_end >= last
            tot["interior start"] += s.frame_start > first
            tot["interior end"] += s.frame_end < last

        # Every interior seam: consecutive spans of one table in this file.
        joined_before = {lim: at_limit[lim]["joined"] for lim in limits}
        by_table = collections.defaultdict(list)
        for s in sessions:
            by_table[s.table.key()].append(s)
        for spans in by_table.values():
            spans.sort(key=lambda s: s.frame_start)
            for a, b in zip(spans, spans[1:]):
                gap = (b.frame_start - a.frame_end) / fps
                gaps.append(gap)
                ok, why = continues_within(a, b, fps=fps, max_gap_s=float("inf"))
                if not ok:
                    refusals[why.split(":")[0][:48]] += 1
                for lim in limits:
                    at_limit[lim]["seams"] += 1
                    at_limit[lim]["joined"] += bool(ok and gap <= lim)

        h, c, st, en = _counts(sessions, fps)
        tot["hands"] += h
        tot["clean"] += c
        tot["begins before"] += st
        tot["ends after"] += en

        for lim in limits:
            # No candidate in range means the rebuild is the as-parsed one.
            if not at_limit[lim]["joined"] - joined_before[lim]:
                at_limit[lim]["sessions"] += len(sessions)
                at_limit[lim]["hands"] += h
                at_limit[lim]["clean"] += c
                at_limit[lim]["edge flags"] += st + en
                continue
            joined, _ = rejoin_within(sessions, fps=fps, max_gap_s=lim)
            jh, jc, jst, jen = _counts(joined, fps)
            at_limit[lim]["sessions"] += len(joined)
            at_limit[lim]["hands"] += jh
            at_limit[lim]["clean"] += jc
            at_limit[lim]["edge flags"] += jst + jen
        print(f"{video_id}: {len(sessions)} sessions, {h} hands, {c} clean, "
              f"{st + en} edge flags", flush=True)

    print()
    print("AS PARSED")
    for k in ("recordings", "sessions", "hands", "clean",
              "begins before", "ends after"):
        print(f"  {k:28} {tot[k]:6}")
    for k in ("at the video's first frame", "at the video's last frame",
              "interior start", "interior end"):
        print(f"  {k:28} {tot[k]:6}   (sessions)")

    if gaps:
        gaps.sort()
        print(f"\nINTERIOR SEAMS  {len(gaps)}, gap in seconds")
        for q in (10, 25, 50, 75, 90, 99):
            print(f"  p{q:<3} {gaps[min(len(gaps) - 1, q * len(gaps) // 100)]:9.1f}")
        for band in (5, 10, 30, 60, 300):
            print(f"  under {band:4}s  {sum(1 for g in gaps if g <= band):6}")
        print("\n  refused by the roster or the money, however long the gap:")
        for why, n in refusals.most_common(8):
            print(f"    {n:5}  {why}")

    base_edges = tot["begins before"] + tot["ends after"]
    print(f"\nREJOIN AT EACH LIMIT   (as parsed: {tot['sessions']} sessions, "
          f"{base_edges} edge flags, {tot['clean']} clean)")
    print(f"  {'limit':>7}  {'joined':>7}/{'seams':<6} {'sessions':>8} "
          f"{'edges':>7} {'clean':>7}  {'hands':>7}")
    for lim in limits:
        a = at_limit[lim]
        print(f"  {lim:6.0f}s  {a['joined']:7}/{a['seams']:<6} "
              f"{a['sessions']:8} {a['edge flags']:7} {a['clean']:7}  "
              f"{a['hands']:7}")
    print(f"\n  REJOIN_GAP_S is {REJOIN_GAP_S:.0f}s and the rejoin is ON; "
          f"`railbird rebuild --no-rejoin` is the as-parsed row.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--limits", type=float, nargs="*", default=LIMITS)
    a = ap.parse_args()
    main(a.paths, a.fps, a.limits)
