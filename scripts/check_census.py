"""What the witnessed check is worth, measured on stored artifacts.

The one observation that blocked AFq and Bet <street> is a check on a round
NOBODY bet: the pot caption moves by zero, every seat's commitment reads zero,
and a seat that checked is indistinguishable from one whose stack was never
read (docs/stats.md 22, 26.5). `commitments.witnessed_checks` is the witness
for it -- an amber action pill, or a stack read on two or more frames that
never moved with chips still behind it -- and this says how often the frames
actually caught one.

Three numbers, and the middle one is the answer:

  1. the UNBET rounds, which are the rounds the witness is needed on at all;
  2. of the seat-rounds in them, how many are witnessed, and by which basis --
     badge, money, or both. This is the coverage;
  3. what AFq and Bet land on as a result: the actions in each denominator,
     the seat-streets scored, and the seat-streets left UNOBSERVED because the
     frames caught no check. The last is the honest cost of the gate.

Takes notes files and REBUILDS them, because the witness is written by the
money channel and an artifact parsed before it exists does not carry it. No
video is opened. Artifacts are written to a scratch directory rather than over
`out/`, so this is safe to run while an ingest is going.

    python scripts/check_census.py ~/railbird-data/out/*.notes.jsonl.gz
    python scripts/check_census.py --out /tmp/x ~/railbird-data/out/
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import ladder, paths, post, stats          # noqa: E402
from railbird.pipeline import rebuild                       # noqa: E402

STREETS = ("flop", "turn", "river")


def census(hands) -> Counter:
    c = Counter()
    for hand in hands:
        c["hands"] += 1
        ring = stats.ring(hand)
        # Per-street gaps, to see whether a refused pair of adjacent streets
        # cancels: a fall read only after the next board card lands is charged
        # to the later street, which leaves +X on one and -X on the next.
        gaps: dict[str, float | None] = {}
        pos = stats.positions(hand)
        lad = stats._ladder(hand, pos)
        order = stats.action_order(hand)
        pre = ladder.replay(hand, order, lad)
        if pre is not None:
            c["preflop replayed"] += 1
            if not any(d.kind == paths.CHECK for d in pre.decisions):
                c["preflop: no check in it"] += 1
        flags = post.flags(hand, ring, pre)
        for street in STREETS:
            sc = next((x for x in hand.street_commitments
                       if x.street == street), None)
            if sc is None:
                continue
            c["streets seen"] += 1
            # An unbet round is one whose money is zero: nobody bet, so the
            # caption difference cannot witness anybody.
            unbet = abs(sc.total) <= 0.25
            # The read rate, split by whether anybody bet. This is the mix
            # bias AFq and Bet carry: a bet is one more stack fall to get
            # right, so a street with betting reconciles far less often, and
            # the streets that survive over-represent the checked ones.
            c[("read " if sc.trusted else "refused ")
              + ("unbet" if unbet else "bet") + " streets"] += 1
            # What the street's own repair ladder is worth, and where the
            # refusals that are left actually come from. The bet/unbet split
            # above is docs/stats.md 30.3's finding; this is the ranking for
            # the work on it.
            if sc.capped_seats:
                c["rescued by the cap"] += 1
            if sc.opening_repaired is not None:
                c["rescued by the opening"] += 1
            if not sc.trusted:
                if sc.pot_target is None:
                    c["refused: no caption bounds it"] += 1
                elif sc.gap is None:
                    c["refused: nothing to check"] += 1
                elif sc.gap < 0:
                    c["refused: more money than caption"] += 1
                else:
                    c["refused: less money than caption"] += 1
                if any(s.amount > (sc.pot_target or 0.0) + 0.6
                       for s in sc.seats):
                    c["refused: a seat still over the street's pot"] += 1
                gaps[street] = sc.gap
                continue
            c["streets reconciled"] += 1
            witness = {w.seat: w.basis for w in sc.checks}
            live = [s.seat for s in hand.seats
                    if getattr(s, f"saw_{street}") is True]
            if unbet:
                c["unbet rounds"] += 1
                for seat in live:
                    c["unbet seat-rounds"] += 1
                    basis = witness.get(seat)
                    c["witnessed: " + (basis or "NOT witnessed")] += 1
            letter = post.LETTERS[street]
            for seat in live:
                row = flags.get(seat) or {}
                if row.get(f"path_{letter}_read") != 1:
                    continue
                c["seat-streets replayed"] += 1
                if row.get(f"af_{letter}_check") is None:
                    c["AFq unobserved"] += 1
                else:
                    c["AFq scored"] += 1
                    c["AFq actions"] += sum(
                        row[f"af_{letter}_{k}"] or 0
                        for k in ("agg", "call", "check", "fold"))
                    c["AFq aggressive"] += row[f"af_{letter}_agg"] or 0
                    c["AFq checks"] += row[f"af_{letter}_check"] or 0
                if row.get(f"bet_{letter}_opp") == 1:
                    c["Bet opportunities"] += 1
                    c["Bet made"] += row[f"bet_{letter}"] or 0
        for a, b in (("flop", "turn"), ("turn", "river")):
            if gaps.get(a) is not None and gaps.get(b) is not None:
                if abs(gaps[a] + gaps[b]) <= 0.6:
                    c["refused pair whose gaps cancel"] += 1
        # AFq preflop, which needs no new witness wherever the replay ran.
        lflags = ladder.flags(hand, order, lad)
        for seat in (order or []):
            row = lflags.get(seat) or {}
            if row.get("path_read") != 1:
                continue
            c["preflop seat-hands replayed"] += 1
            if row.get("af_p_check") is None:
                c["AFq preflop unobserved"] += 1
            else:
                c["AFq preflop scored"] += 1
                c["AFq preflop actions"] += sum(
                    row[f"af_p_{k}"] or 0
                    for k in ("agg", "call", "check", "fold"))
                c["AFq preflop aggressive"] += row["af_p_agg"] or 0
                c["AFq preflop checks"] += row["af_p_check"] or 0
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notes", nargs="+")
    ap.add_argument("--out", default="/tmp/railbird-check-census",
                    help="scratch directory for the rebuilt artifacts")
    args = ap.parse_args(argv)

    targets: list[Path] = []
    for raw in args.notes:
        p = Path(raw).expanduser()
        targets += sorted(p.glob("*.notes.jsonl.gz")) if p.is_dir() else [p]
    scratch = Path(args.out).expanduser()
    scratch.mkdir(parents=True, exist_ok=True)

    total = Counter()
    for n, notes in enumerate(targets, 1):
        out = scratch / (notes.name[:-len(".notes.jsonl.gz")] + ".jsonl")
        result, _report = rebuild(notes, out=out, link_players=False)
        c = census(result.hands)
        total += c
        print(f"[{n}/{len(targets)}] {notes.name[:16]}  "
              f"{c['hands']:4d} hands  "
              f"{c['unbet seat-rounds']:4d} unbet seat-rounds, "
              f"{c['unbet seat-rounds'] - c['witnessed: NOT witnessed']:4d} "
              f"witnessed", flush=True)

    print()
    for k in ("hands", "preflop replayed", "streets seen",
              "streets reconciled",
              "read bet streets", "refused bet streets",
              "read unbet streets", "refused unbet streets", "unbet rounds", "unbet seat-rounds",
              "witnessed: both", "witnessed: badge", "witnessed: money",
              "witnessed: NOT witnessed",
              "seat-streets replayed", "AFq scored", "AFq unobserved",
              "AFq actions", "AFq aggressive", "AFq checks",
              "Bet opportunities", "Bet made",
              "preflop seat-hands replayed", "AFq preflop scored",
              "AFq preflop unobserved", "AFq preflop actions",
              "AFq preflop aggressive", "AFq preflop checks"):
        print(f"  {k:32s} {total[k]:7d}")
    if total["unbet seat-rounds"]:
        seen = total["unbet seat-rounds"] - total["witnessed: NOT witnessed"]
        print(f"\n  witnessed on unbet rounds: "
              f"{100 * seen / total['unbet seat-rounds']:.1f}%")
    for kind in ("bet", "unbet"):
        read, refused = total[f"read {kind} streets"], total[f"refused {kind} streets"]
        if read + refused:
            print(f"  streets {kind + ',':6s} read: "
                  f"{100 * read / (read + refused):.1f}%  ({read}/{read + refused})")
    if total["AFq actions"]:
        print(f"  AFq postflop = {100 * total['AFq aggressive'] / total['AFq actions']:.1f}%"
              f" over {total['AFq actions']} actions")
    if total["Bet opportunities"]:
        print(f"  Bet          = {100 * total['Bet made'] / total['Bet opportunities']:.1f}%"
              f" over {total['Bet opportunities']} opportunities")
    if total["AFq preflop actions"]:
        print(f"  AFq preflop  = "
              f"{100 * total['AFq preflop aggressive'] / total['AFq preflop actions']:.1f}%"
              f" over {total['AFq preflop actions']} actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
