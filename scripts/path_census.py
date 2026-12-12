"""Coverage of the betting-round replay, over artifacts already parsed.

The two numbers docs/stats.md 16.4 asks for, in one command:

  1. how many hands the replay CLOSES on, against the hands whose preflop
     commitments reconcile -- the coverage of the whole preflop battery;
  2. how many STREETS reconcile against the difference of two pot captions,
     and how many of those replay -- the coverage of the cbet family, which
     has never been measured because the channel did not run postflop.

Plus the numerator and denominator each new flag actually collects, which is
what says whether a rate is quotable or just present -- including the two
that came off the blocked list in docs/stats.md 20, Check Raise and Float.

`refused by presence` is what the presence veto costs: streets whose replay
closed only because it folded a seat the NEXT street still showed holding
cards (`db/post._folded_a_survivor`). Those are refusals now, and this says
how many, so the veto is not paid for blind.

    python scripts/path_census.py out/*.jsonl

Reads the canonical JSONL only: no video, no database, no CV. An artifact
written by an older parser has no trajectory, and such a hand is counted
under `no trajectory` rather than as a refusal -- re-parsing is what moves it.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import ladder, paths, post, stats          # noqa: E402
from railbird.export import read_hands                        # noqa: E402

PRE_RATES = ("rfi", "p_3bet", "p_4bet", "fold_3bet", "cold_call",
             "steal_att", "steal_success", "fold_bb_steal", "fold_sb_steal",
             "squeeze",
             # The rest of the questions the same replay answers, added once
             # the first census showed the replay closing (docs/stats.md 23).
             "fold_rfi", "defend_bb", "defend_sb", "fold_4bet", "call_3bet",
             "fold_squeeze", "isolate", "over_limp",
             "p_3bet_ip", "p_3bet_oop", "p_3bet_steal",
             "pfr", "vpip", "limp")

# Amounts rather than rates: reported as a mean over the seat-hands that have
# one, since there is no denominator to put them over.
PRE_SIZES = ("open_size", "p_3bet_size", "p_3bet_mult",
             # Postflop, a percentage of the street's opening pot rather than
             # big blinds -- reported in the same block, since what it needs
             # is a mean and not a denominator.
             "bet_size_f", "bet_size_t", "bet_size_r")
POST_RATES = (tuple(f"{n}_{s}" for s in "ftr"
                    for n in ("cbet", "fold_cbet", "donk", "checkraise",
                              "fold_bet", "fold_raise", "fold_cr"))
              + ("float_t", "float_r", "probe_t", "probe_r",
                 "dcbet_t", "dcbet_r"))


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv[1:]]
    if not files:
        print(__doc__)
        return 2

    hands = [h for f in files for h in read_hands(f)]
    c: Counter[str] = Counter()
    rates: dict[str, list[int]] = {k: [0, 0] for k in PRE_RATES + POST_RATES}
    sizes: dict[str, list[float]] = {k: [] for k in PRE_SIZES}

    for h in hands:
        c["hands"] += 1
        c[f"validity:{h.validity}"] += 1
        if h.validity != "ok":
            continue
        c["clean"] += 1

        pos = stats.positions(h)
        order = stats.action_order(h)
        lad = stats._ladder(h, pos)
        c["clean, positioned"] += int(order is not None)
        c["clean, commitments reconciled"] += int(
            h.commitments is not None and h.commitments.trusted)
        if order is None or lad is None:
            c["preflop: no order or no reconciled money"] += 1
        else:
            c["preflop: gate passed"] += 1
            levels = paths.seat_levels(h, ladder.posted(h, order))
            if levels is None:
                c["preflop: no trajectory (older artifact)"] += 1
            elif ladder.replay(h, order, lad) is None:
                c["preflop: replay REFUSED"] += 1
            else:
                c["preflop: replay closed"] += 1

        # Postflop, street by street: reached, bounded by two captions,
        # reconciled, replayed.
        for street in ("flop", "turn", "river"):
            sc = next((x for x in h.street_commitments if x.street == street),
                      None)
            if sc is None:
                continue
            c[f"{street}: reached"] += 1
            c[f"{street}: bounded by captions"] += int(
                sc.pot_target is not None)
            c[f"{street}: reconciled"] += int(sc.trusted)

        ppath = ladder.replay(h, order, lad)
        pflags = post.flags(h, stats.ring(h), ppath)
        # What the presence veto costs, measured rather than assumed. A
        # replay that folds a seat the next street still shows holding cards
        # is refused (db/post._folded_a_survivor); these are the streets that
        # would otherwise have been scored on that fold.
        loose = post._folded_a_survivor
        post._folded_a_survivor = lambda *a, **k: False
        try:
            noveto = post.flags(h, stats.ring(h), ppath)
        finally:
            post._folded_a_survivor = loose
        for street, letter in (("flop", "f"), ("turn", "t"), ("river", "r")):
            read = sum(1 for v in pflags.values()
                       if v.get(f"path_{letter}_read") == 1)
            void = sum(1 for v in pflags.values()
                       if v.get(f"path_{letter}_void") == 1)
            c[f"{street}: replay closed"] += int(read > 0)
            c[f"{street}: replay REFUSED"] += int(void > 0)
            without = sum(1 for v in noveto.values()
                          if v.get(f"path_{letter}_read") == 1)
            c[f"{street}: refused by presence"] += int(read == 0 and without > 0)

        for row in stats.rows(h):
            for key in rates:
                num, den = row.get(key), row.get(f"{key}_opp")
                if num is not None and den is not None:
                    rates[key][0] += num
                    rates[key][1] += den
            for key in sizes:
                if row.get(key) is not None:
                    sizes[key].append(row[key])

    _report(c, rates, sizes)
    return 0


def _report(c: Counter, rates: dict[str, list[int]],
            sizes: dict[str, list[float]] | None = None) -> None:
    print(f"{c['hands']} hands, {c['clean']} clean\n")
    print("GATES (clean hands)")
    for k in ("clean, positioned", "clean, commitments reconciled",
              "preflop: gate passed",
              "preflop: no order or no reconciled money",
              "preflop: no trajectory (older artifact)",
              "preflop: replay closed", "preflop: replay REFUSED"):
        print(f"  {k:48} {c[k]:6}")
    print("\nSTREETS (clean hands)")
    for street in ("flop", "turn", "river"):
        row = "  ".join(
            f"{k}={c[f'{street}: {k}']}"
            for k in ("reached", "bounded by captions", "reconciled",
                      "replay closed", "replay REFUSED",
                      "refused by presence"))
        print(f"  {street:6} {row}")
    print("\nFLAGS (numerator / denominator over seat-hands)")
    for k, (num, den) in rates.items():
        pct = f"{100 * num / den:5.1f}%" if den else "    --"
        print(f"  {k:18} {num:6} / {den:6}  {pct}")
    if sizes:
        print("\nSIZES (mean over the seat-hands that have one; bb, except "
              "bet_size_*, which is a percentage of the pot)")
        for k, vals in sizes.items():
            mean = f"{sum(vals) / len(vals):6.2f}" if vals else "    --"
            print(f"  {k:18} {mean}  over {len(vals)}")
    print("\nA denominator of 0 means the gate above it never opened, not "
          "that nobody had the chance.")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
