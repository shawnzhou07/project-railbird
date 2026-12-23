"""Can a postflop street be replayed without knowing who the button is?

35.5% of clean hands (1,531 of 4,318) score NOTHING postflop because the
button was never corroborated, and that is the largest single loss in the
postflop funnel (docs/stats.md 45). But the postflop replay does not need to
know who the BUTTON is. It needs to know where the lap STARTS, and the lap is
some rotation of the live seats -- dealt seats sorted ascending are already
clockwise (`db/stats.ring`). So the question is whether the self-check picks
the right rotation on its own.

This measures that against ground truth, which exists: on hands that DO have
a corroborated button the true rotation is known, so every rotation can be
tried and the answer compared with it. Nothing is shipped off a guess.

    python scripts/rotation_probe.py ~/railbird-data/out/*.jsonl

Reports, over every street that currently scores:

  unique + right   exactly one rotation closed, and it was the true one
  unique + WRONG   exactly one closed and it was not -- the error rate of
                   the rule, and the only number that can kill it
  ambiguous        several closed. Split by whether they AGREE on the flags
                   that would be scored: where they do, the rotation does
                   not matter and the street is still readable
  none             not even the true rotation closed (cannot happen here,
                   since the population is streets that scored)

Read-only: no video, no database, no re-parse.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import paths, post, stats                   # noqa: E402
from railbird.export import read_hands                       # noqa: E402

# The flags that do not need the preflop aggressor, and so are what a street
# read without a button could ever fill. Agreement is judged on these.
FREE = ("fold_bet", "call_bet", "raise_bet", "bet", "checkraise",
        "fold_cr", "call_cr", "raise_cr", "fold_raise")


def _rotations(live: list[int]) -> list[list[int]]:
    ring = sorted(live)
    return [ring[i:] + ring[:i] for i in range(len(ring))]


def _replay(hand, street, order, c):
    totals = {s: 0.0 for s in order}
    levels: dict[int, list[tuple[float, int]]] = {s: [] for s in order}
    for sc in c.seats:
        if sc.seat not in totals:
            return None
        totals[sc.seat] = sc.amount
        levels[sc.seat] = [(st.amount, st.frame) for st in sc.steps]
    path = paths.read(order, {s: 0.0 for s in order}, totals, levels)
    if path is not None and post._folded_a_survivor(hand, street, order, path):
        return None
    return path


def _scored(path, order, letter, checks):
    """The flags a street would fill, as a comparable dict."""
    rows = {s: {k: None for k in post.FLAGS} for s in order}
    post._score(rows, letter, order, path, None, None, None, checks)
    return {s: {k: rows[s].get(f"{k}_{letter}") for k in FREE} for s in order}


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv[1:]]
    if not files:
        print(__doc__)
        return 2

    c: Counter[str] = Counter()
    for f in files:
        for h in read_hands(f):
            if h.validity != "ok":
                continue
            ring = stats.ring(h)
            if ring is None or len(ring) < 2:
                continue
            base = ring[1:] + ring[:1]
            for street in ("flop", "turn", "river"):
                sc = post._street(h, street)
                if sc is None or not sc.trusted:
                    continue
                live = [s for s in base if post._saw(h, s, street) is True]
                if len(live) < 2:
                    continue
                truth = _replay(h, street, live, sc)
                if truth is None:
                    continue            # does not score today either
                c["streets scoring today"] += 1
                closing = [(o, p) for o in _rotations(live)
                           if (p := _replay(h, street, o, sc)) is not None]
                if not closing:
                    c["none"] += 1
                elif len(closing) == 1:
                    right = closing[0][0] == live
                    c["unique + right" if right else "unique + WRONG"] += 1
                else:
                    letter = post.LETTERS[street]
                    checks = {w.seat for w in sc.checks}
                    want = _scored(truth, live, letter, checks)
                    same = all(_scored(p, o, letter, checks) == want
                               for o, p in closing)
                    c["ambiguous, flags AGREE" if same
                      else "ambiguous, flags DIFFER"] += 1
                    c[f"ambiguous: {len(closing)} of {len(live)} rotations"] += 1

    n = c["streets scoring today"]
    print(f"{n} streets score today with a known button\n")
    for k in ("unique + right", "unique + WRONG", "ambiguous, flags AGREE",
              "ambiguous, flags DIFFER", "none"):
        print(f"  {k:26} {c[k]:6}  {100 * c[k] / n:5.1f}%" if n else k)
    print("\nAmbiguity by width")
    for k, v in sorted(c.items()):
        if k.startswith("ambiguous: "):
            print(f"  {k:34} {v:6}")
    print("\n'unique + right' plus 'ambiguous, flags AGREE' is what a "
          "buttonless street could be read on.\n'unique + WRONG' is what it "
          "would get wrong.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
