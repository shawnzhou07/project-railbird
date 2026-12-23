"""Why a clean hand scores nothing postflop, broken down by reason.

`path_census.py` reports the postflop funnel as four counts per street --
reached, bounded, reconciled, replayed -- and that is where the diagnosis
stopped: it says a street was lost but not to what. Two thirds of the ways a
street is lost never reach `path_void` at all (`db/post.DROPS`), and the
replay's own refusals were one undivided number covering eight different
clauses (`db/paths.REFUSALS`), each wanting a different repair.

This prints both, as one ranked list per street:

    python scripts/postflop_census.py ~/railbird-data/out/*.jsonl

Reads the canonical JSONL only: no video, no database, no CV, no re-parse.
Every count is over CLEAN hands (`validity == 'ok'`), since under shawn's
rule nothing else can score anyway. `--all` counts every hand instead, which
says how much a flagged hand would be worth if it were unflagged.

The last block is the one to aim work at: `cost` is how many street-hands
each reason is worth -- fix it and that many streets become scoreable, at
most. A reason costing 40 streets is not worth the week a reason costing 900
is.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import ladder, post, stats                  # noqa: E402
from railbird.export import read_hands                       # noqa: E402

STREETS = ("flop", "turn", "river")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    every = "--all" in argv
    files = [Path(a) for a in args]
    if not files:
        print(__doc__)
        return 2

    c: Counter[str] = Counter()
    why: dict[str, Counter[str]] = {s: Counter() for s in STREETS}
    noring = 0
    hands = 0
    counted = 0

    for f in files:
        for h in read_hands(f):
            hands += 1
            if not every and h.validity != "ok":
                continue
            counted += 1
            ring = stats.ring(h)
            order = stats.action_order(h)
            lad = stats._ladder(h, stats.positions(h))
            ppath = (ladder.replay(h, order, lad)
                     if order is not None and lad is not None else None)
            c["preflop replay named an aggressor"] += int(
                ppath is not None and bool(ppath.raisers))
            trace: list[dict] = []
            post.flags(h, ring, ppath, trace)
            if trace and trace[0]["street"] is None:
                noring += 1
                continue
            for row in trace:
                why[row["street"]][row["why"] or "SCORED"] += 1

    print(f"{hands} hands, {counted} counted"
          f"{' (every validity)' if every else ' (clean only)'}\n")
    print(f"  no ring (button not corroborated) {noring:7}"
          f"   {_pct(noring, counted)}  -- no street can be replayed")
    print(f"  preflop aggressor named          "
          f"{c['preflop replay named an aggressor']:7}"
          f"   {_pct(c['preflop replay named an aggressor'], counted)}"
          f"  -- without it there is no cbet family")

    total: Counter[str] = Counter()
    for street in STREETS:
        n = sum(why[street].values())
        print(f"\n{street.upper()}  {n} street-hands reached the funnel")
        for reason, k in why[street].most_common():
            print(f"  {reason:34} {k:7}  {_pct(k, n)}")
            if reason not in ("SCORED", post.NOT_A_LOSS):
                total[reason] += k

    print("\nRANKED over all three streets -- cost is street-hands lost."
          f"\n'{post.NOT_A_LOSS}' is left out: it is not one.")
    for reason, k in total.most_common():
        print(f"  {reason:34} {k:7}")
    print("\nA reason above the replay's own clauses is lost BEFORE the "
          "replay is asked, so `path_void` never saw it.")
    return 0


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:5.1f}%" if n else "    --"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
