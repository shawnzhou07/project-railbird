"""What shape is the money-vs-pot residual? Two hypotheses are already dead.

JSONL only, no video, no replay.

    python scripts/residual_census.py DATA/out/*.jsonl

The caption decimal slip is refuted (4 of 618 hands, then 0 of 351) and so is
the uncorroborated opening stack read (the overshoot median moved 199.20 ->
191.80 BB, under 4%). The overshoot census then refuted the whole-stack
hypothesis as well: the seat you must drop to balance the pot is the
whole-stack seat on 8 of 135 hands, and ZERO of those seats had a plate
nothing judged, so occlusion is not involved.

What it left is the finding this script is for: **91 of 135 overshooting hands
do not reconcile even after dropping any ONE seat**, so several seats are off
at once. That points at something systematic rather than at a misread, and a
systematic error has a shape. Five shapes are distinguishable here:

  RATIO     (base + total) / target clustering on a multiple -- a unit or
            scale error. 2x says the caption is half the money, 10x a
            decimal, 1.5x something stranger.
  OFFSET    a constant number of big blinds, whatever the pot size, which is
            dead money counted twice or missed.
  SPAN      the record holding more than one hand's action, which shows up as
            overshooting hands being LONGER and having more contributing
            seats than reconciling ones.
  FEW SEATS reconciling after dropping two or three seats rather than one,
            which says a handful of bad reads rather than a systematic error.
  ONE TOO BIG
            a seat whose amount is too large by exactly the gap, leaving a
            SANE commitment behind. Dropping a seat removes its whole amount,
            so that test only finds a seat whose true commitment was zero --
            a seat in for 200 BB that really put in 3 fails it and is still
            the whole story. This is the version of the question that does
            not assume the answer.
  STAKE     the residual differing by the table's big blind, which is a
            currency-versus-big-blinds confusion in one of the two channels.

Printed per recording as well as overall, because a fault in one capture is a
different story from a fault in the parser.
"""
import sys, os, json, glob, statistics
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import commitments as C
from railbird.model import Hand


def deciles(xs):
    xs = sorted(xs)
    if not xs:
        return ""
    return "  ".join("%.2f" % xs[min(len(xs) - 1, int(len(xs) * q / 10))]
                     for q in range(1, 10))


def drops(gap, amounts, k):
    """Can dropping k of these commitments bring the gap inside POT_SLACK?"""
    if k == 1:
        return any(abs(gap + a) <= C.POT_SLACK for a in amounts)
    if k == 2:
        return any(abs(gap + a + b) <= C.POT_SLACK
                   for i, a in enumerate(amounts)
                   for b in amounts[i + 1:])
    return any(abs(gap + a + b + c) <= C.POT_SLACK
               for i, a in enumerate(amounts)
               for j, b in enumerate(amounts[i + 1:], i + 1)
               for c in amounts[j + 1:])


def look(name, hands):
    over = [h for h in hands if h.commitments.gap < 0]
    under = [h for h in hands if h.commitments.gap > 0]
    ok = [h for h in hands if h.commitments.trusted]
    print("\n%s: %d checkable, %d reconcile, %d over, %d under"
          % (name, len(hands), len(ok), len(over), len(under)))
    if not over:
        return
    ratio, offset, seats, frames, boards, by_bb = [], [], [], [], [], {}
    k1 = k2 = k3 = 0
    exceeds = big1 = 0
    leftover = []
    for h in over:
        c = h.commitments
        base = c.pot_base if c.pot_base is not None else c.dead
        money = base + c.total
        if c.pot_target:
            ratio.append(money / c.pot_target)
        offset.append(-c.gap)
        seats.append(len(c.seats))
        frames.append(h.frame_end - h.frame_start)
        boards.append(len(h.board))
        by_bb.setdefault(h.table.bb, []).append(-c.gap)
        amounts = [s.amount for s in c.seats]
        k1 += drops(c.gap, amounts, 1)
        k2 += drops(c.gap, amounts, 2)
        k3 += drops(c.gap, amounts, 3)
        room = (c.pot_target or 0) - base
        exceeds += sum(1 for a in amounts if a > room + C.POT_SLACK)
        # One seat too big by exactly the gap, with a sane remainder.
        sane = [a + c.gap for a in amounts if -C.POT_SLACK <= a + c.gap <= room]
        if len(sane) == 1:
            big1 += 1
            leftover.append(max(0.0, sane[0]))
    print("  RATIO  money/target deciles: %s" % deciles(ratio))
    print("         median %.3f, and %d of %d land within 0.05 of 2x, %d of 10x"
          % (statistics.median(ratio),
             sum(1 for r in ratio if abs(r - 2) <= 0.05),
             len(ratio), sum(1 for r in ratio if abs(r - 10) <= 0.5)))
    print("  OFFSET overshoot deciles:    %s" % deciles(offset))
    print("  DROPS  reconcile by dropping 1: %d, 2: %d, 3: %d (of %d)"
          % (k1, k2, k3, len(over)))
    print("  SEATS  contributing, over: median %g; reconciling: median %g"
          % (statistics.median(seats),
             statistics.median([len(h.commitments.seats) for h in ok])
             if ok else 0))
    print("  SPAN   sampled frames, over: median %g; reconciling: median %g"
          % (statistics.median(frames),
             statistics.median([h.frame_end - h.frame_start for h in ok])
             if ok else 0))
    print("  BOARD  cards on the record, over: %s"
          % dict(sorted(Counter(boards).items())))
    print("  SEATS in for more than the whole pot ever held: %d" % exceeds)
    print("  ONE TOO BIG  exactly one seat is over by the gap and leaves a "
          "sane commitment: %d of %d" % (big1, len(over)))
    if leftover:
        print("               what it would have committed, deciles: %s"
              % deciles(leftover))
    for bb, xs in sorted(by_bb.items()):
        print("  STAKE  bb=%g: %d hands, overshoot median %.2f BB"
              % (bb, len(xs), statistics.median(xs)))


paths = []
for a in sys.argv[1:]:
    paths.extend(sorted(glob.glob(a)))
if not paths:
    sys.exit(__doc__)

everything = []
for path in paths:
    hands = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            h = Hand.from_dict(json.loads(line))
            c = h.commitments
            if h.validity == "ok" and c is not None and c.gap is not None:
                hands.append(h)
    everything.extend(hands)
    look(os.path.basename(path), hands)
if len(paths) > 1:
    look("ALL %d recordings" % len(paths), everything)
