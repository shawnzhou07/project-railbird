"""What pot attribution covers, and what refused it, over existing artifacts.

Needs no re-parse and no footage. `pots.attribute` reads only each seat's
opening stack and the pot caption, both of which every artifact already
carries, so a JSONL written before pots.py existed can be replayed through it:

    python scripts/pot_census.py out/*.jsonl

Prints the four numbers docs/stats.md 15.3 asks for -- coverage, the refusals
by reason, how many hands fail only on the blind-phase margin, and the
cross-check against the preflop commitment channel on hands that ended before
a flop, where the winner's net should equal everyone else's money less rake.
"""
import sys, os, collections, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import pots
from railbird.export import read_hands

paths = sys.argv[1:] or ["out/hands.jsonl"]
hands = [h for p in paths for h in read_hands(p)]
if not hands:
    sys.exit("no hands in %s" % ", ".join(paths))

# The artifact is in written order; attribution is per table session, in
# played order, because the pair has to be two hands at the SAME table.
by_session = collections.defaultdict(list)
for h in hands:
    by_session[h.table_session_id].append(h)
for hs in by_session.values():
    hs.sort(key=lambda h: h.frame_start)
    pots.attribute(hs)

ok = [h for h in hands if h.validity == "ok"]
# The last hand of a session can never be attributed: nothing paid it out in
# any record. It is not a refusal and does not belong in the denominator.
payable = [h for h in ok if h.pot_result is not None]
trusted = [h for h in payable if h.pot_result.trusted]

print("%d hands, %d ok, %d with a successor at the same table"
      % (len(hands), len(ok), len(payable)))
if not payable:
    sys.exit(0)
print("attributed: %d of %d payable (%.0f%%)"
      % (len(trusted), len(payable), 100 * len(trusted) / len(payable)))

# Grouped by the first words of the basis, since each refusal carries the
# numbers of its own hand in the rest of the string.
def reason(h):
    b = h.pot_result.basis
    for key in ("did not pair", "margin", "pot was never read",
                "top-up or a misread", "sum to"):
        if key in b:
            return key
    return b[:40]

refused = collections.Counter(reason(h) for h in payable
                              if not h.pot_result.trusted)
print("\nrefusals, by what refused them:")
for why, n in refused.most_common():
    print("  %4d  %3.0f%%  %s" % (n, 100 * n / len(payable), why))

# Pots too small to attribute: a seat DID rise, just not past the margin.
# This should be close to the share of walked and limped blinds.
small = [h for h in payable
         if not h.pot_result.trusted
         and not h.pot_result.unreadable_seats
         and any(n.net > 0 for n in h.pot_result.nets)
         and not h.pot_result.winner_seats]
print("\nhands whose only fault is the %s BB margin: %d (%.0f%%)"
      % ("~1.1", len(small), 100 * len(small) / len(payable)))
if small:
    best = sorted(max(n.net for n in h.pot_result.nets) for h in small)
    print("  largest rise in them: median %+.2f, max %+.2f BB"
          % (statistics.median(best), best[-1]))

# The one independent cross-check available with no ground truth: on a hand
# that ended before a flop, the whole pot went to one seat, so its net should
# be the dead money plus every other seat's commitment, less the rake.
pairs = []
for h in trusted:
    c = h.commitments
    if h.board or c is None or not c.trusted or len(h.pot_result.winner_seats) != 1:
        continue
    w = h.pot_result.winner_seats[0]
    expected = c.dead + sum(s.amount for s in c.seats if s.seat != w)
    pairs.append((expected, h.pot_result.net(w)))
print("\npreflop cross-check against the commitment channel: %d hands"
      % len(pairs))
if pairs:
    diffs = sorted(got - exp for exp, got in pairs)
    near = sum(1 for d in diffs if abs(d) <= 1.2)
    print("  net minus expected: median %+.2f BB, %d of %d inside 1.2 BB"
          % (statistics.median(diffs), near, len(diffs)))
    print("  worst: %+.2f / %+.2f BB" % (diffs[0], diffs[-1]))
