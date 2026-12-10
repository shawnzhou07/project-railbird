"""Why do commitments overshoot the pot by the size of a stack?

No video and no replay: the artifacts already hold each seat's commitment,
each seat's opening stack, and the gap the parser recorded.

    python scripts/overshoot_census.py DATA/out/*.jsonl

The hypothesis under test, from the statistics thread: an overshoot median of
191.80 BB is a BUY-IN, not a bet, so something is scoring a seat's whole stack
as a commitment -- a plate that vanishes, reads zero, or loses its leading
digits looks exactly like a seat that put everything in. If that is the cause
the fix is a refusal rather than a repair: a seat whose stack goes absent
should contribute nothing, not its balance.

Three questions, in the order that discriminates:

  1. Does the hand hold a seat whose commitment is its WHOLE opening stack?
     That is the hypothesis stated directly.
  2. Does dropping exactly one seat's commitment reconcile the hand, and is
     that seat the whole-stack one? Agreement with the pot, which is the only
     standard this module accepts.
  3. What does such a seat look like otherwise -- did it fold, was its plate
     never judged, was it the hero? A sit-out and an occluded stack line are
     different faults with different fixes.

An all-in IS a whole-stack commitment and a real one, so question 2 matters:
a genuine preflop all-in leaves the pot accounting for it, and these hands do
not reconcile.
"""
import sys, os, json, glob, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import commitments as C
from railbird.model import Hand

paths = []
for a in sys.argv[1:]:
    paths.extend(sorted(glob.glob(a)))
if not paths:
    sys.exit(__doc__)

TOL = 1.0          # BB. "its whole stack" to within a big blind.

over = whole = reconciles = named = allin_like = 0
ratios, folded, unjudged, hero, absent_stack = [], 0, 0, 0, 0
for path in paths:
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            h = Hand.from_dict(json.loads(line))
            c = h.commitments
            if (h.validity != "ok" or c is None or c.gap is None
                    or c.trusted or c.gap >= 0):
                continue
            over += 1
            stacks = {s.seat: s for s in h.seats}
            # 1. a seat in for its whole opening stack
            big = [sc for sc in c.seats
                   if stacks.get(sc.seat) is not None
                   and stacks[sc.seat].stack is not None
                   and abs(sc.amount - stacks[sc.seat].stack) <= TOL]
            if big:
                whole += 1
                for sc in big:
                    ratios.append(sc.amount / (stacks[sc.seat].stack or 1))
                    st = stacks[sc.seat]
                    folded += 1 if st.has_cards is False else 0
                    unjudged += 1 if st.has_cards is None else 0
                    hero += 1 if st.is_hero else 0
            # 2. does dropping one seat reconcile it, and is it that seat
            fits = [sc for sc in c.seats
                    if abs(c.gap + sc.amount) <= C.POT_SLACK]
            if len(fits) == 1:
                reconciles += 1
                if big and fits[0].seat in {sc.seat for sc in big}:
                    named += 1
            # 3. a seat with no commitment at all but a stack on record
            absent_stack += sum(
                1 for s in h.seats
                if s.dealt_in is True and s.stack is None)

print("%d files, %d overshooting clean hands" % (len(paths), over))
if not over:
    sys.exit(0)
print("  hold a seat in for its whole opening stack   %4d  %3.0f%%"
      % (whole, 100 * whole / over))
print("  reconcile if exactly one seat is dropped     %4d  %3.0f%%"
      % (reconciles, 100 * reconciles / over))
print("  ...and that seat is the whole-stack one      %4d  %3.0f%%"
      % (named, 100 * named / over))
if ratios:
    print("  whole-stack seats: %d, amount/stack median %.3f"
          % (len(ratios), statistics.median(ratios)))
    print("    of those: %d had folded, %d had a plate nothing judged, "
          "%d were the hero" % (folded, unjudged, hero))
print("  dealt seats with no stack on record at all   %4d" % absent_stack)
