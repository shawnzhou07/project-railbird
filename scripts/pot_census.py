"""What pot attribution covers, and what refused it, over existing artifacts.

Needs no re-parse and no footage. `pots.attribute` reads only each seat's
opening stack and the pot caption, both of which every artifact already
carries, so a JSONL written before pots.py existed can be replayed through it:

    python scripts/pot_census.py out/*.jsonl

Prints the four numbers docs/stats.md 15.3 asks for -- coverage, the refusals
by reason, how many hands fail only on the blind-phase margin, and the
cross-check against the preflop commitment channel on hands that ended before
a flop, where the winner's net should equal everyone else's money less rake.

Measured once, 10 artifacts, 1507 hands (docs/stats.md 15.3): 181 of 656
payable attributed, and the refusals came back as two roughly equal piles --
26% a seat that did not pair, 26% nets that did not sum. So this also breaks
each pile down, since "did not pair" has four quite different causes with
four different fixes, and a sum that misses by half a blind is a read while
one that misses by fifty is a player cashing out.
"""
import sys, os, copy, collections, statistics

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

# "did not pair" was a quarter of every refusal, and the four causes behind
# it want different work: a stack that never read is a CV problem, a seat
# absent from the next hand is the table churning, and an identity that
# changed in the chair is the registry doing its job. The reason is not on
# the record -- it is a property of the PAIR -- so it is recomputed here from
# the same two hands rather than stored on every seat of every hand.
def pair_faults(cur, nxt):
    after = {s.seat: s for s in nxt.seats}
    out = []
    for s in (x for x in cur.seats if x.dealt_in is True):
        b = after.get(s.seat)
        if s.stack is None and (b is None or b.stack is None):
            out.append("stack unread in both hands")
        elif s.stack is None:
            out.append("stack unread in this hand")
        elif b is None:
            out.append("seat absent from the next hand")
        elif b.stack is None:
            out.append("stack unread in the next hand")
        elif s.player_id and b.player_id and s.player_id != b.player_id:
            out.append("a different player in the chair")
    return out


faults = collections.Counter()
for hs in by_session.values():
    for cur, nxt in zip(hs, hs[1:]):
        if (cur.validity == "ok" and cur.pot_result is not None
                and cur.pot_result.unreadable_seats):
            faults.update(pair_faults(cur, nxt))
if faults:
    print("\nseats that did not pair, by cause (seat-hands, not hands):")
    tot = sum(faults.values())
    for why, n in faults.most_common():
        print("  %4d  %3.0f%%  %s" % (n, 100 * n / tot, why))

# 56% of the pairing pile is the identity veto -- both hands resolved a
# player_id for the chair and they disagree -- which is either the table
# churning or the registry wobbling on an OCR'd name between two hands a
# minute apart. The two are told apart by what happens with the veto
# REMOVED: a real occupant change brings a stack unrelated to this pot, so
# the conservation check blows out and nothing is gained; registry noise
# leaves a stack that still conserves, so the hand attributes and the veto
# was costing coverage for nothing. Measured rather than argued, since
# whether to keep the veto turns entirely on which it is.
def edits(a, b):
    if a is None or b is None:
        return None
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


veto_only, dists = [], []
for hs in by_session.values():
    for cur, nxt in zip(hs, hs[1:]):
        pr = cur.pot_result
        if cur.validity != "ok" or pr is None or not pr.unreadable_seats:
            continue
        after = {x.seat: x for x in nxt.seats}
        dealt = [x for x in cur.seats if x.dealt_in is True]
        vetoed = [x for x in dealt
                  if (b := after.get(x.seat)) is not None
                  and x.stack is not None and b.stack is not None
                  and x.player_id and b.player_id
                  and x.player_id != b.player_id]
        if len(vetoed) != len(pr.unreadable_seats):
            continue            # something else also refused this hand
        for x in vetoed:
            d = edits(x.name_raw, after[x.seat].name_raw)
            if d is not None:
                dists.append(d)
        # Re-run the pair with the veto cleared, by blanking the ids.
        a2, b2 = copy.deepcopy(cur), copy.deepcopy(nxt)
        for x in a2.seats + b2.seats:
            x.player_id = None
        pots.attribute([a2, b2])
        veto_only.append(a2.pot_result)

if veto_only:
    got = sum(1 for r in veto_only if r.trusted)
    print("\nhands refused by the identity veto ALONE: %d (%.0f%% of payable)"
          % (len(veto_only), 100 * len(veto_only) / len(payable)))
    print("  with the veto removed: %d attribute (%.0f%%), %d still refused"
          % (got, 100 * got / len(veto_only), len(veto_only) - got))
    print("  -- a high share attributing means the registry wobbled rather "
          "than the chair changing hands, and the veto is costing coverage")
    if dists:
        print("  edit distance between the two name reads: median %d, "
              "%d of %d within 2 characters"
              % (sorted(dists)[len(dists) // 2],
                 sum(1 for d in dists if d <= 2), len(dists)))

# The sum check was the other quarter. Its size says which kind of fault it
# is: a gap inside a blind or two is a stack read, a gap of tens is a seat
# that topped up, cashed out or was replaced without the identity saying so.
gaps = sorted(sum(n.net for n in h.pot_result.nets) for h in payable
              if not h.pot_result.trusted
              and not h.pot_result.unreadable_seats
              and "sum to" in h.pot_result.basis)
if gaps:
    print("\nnets that did not sum: %d hands" % len(gaps))
    print("  gap median %+.2f BB, quartiles %+.2f / %+.2f, range %+.2f..%+.2f"
          % (statistics.median(gaps), gaps[len(gaps) // 4],
             gaps[3 * len(gaps) // 4], gaps[0], gaps[-1]))
    print("  %d inside 2 BB (a read), %d beyond 20 BB (a stack that moved "
          "between hands)"
          % (sum(1 for g in gaps if abs(g) <= 2),
             sum(1 for g in gaps if abs(g) > 20)))
    # The first run's median gap was +4.05 BB, which is suspiciously close to
    # a hand's dead money -- sb + bb + an ante per dealt seat, 3.3 BB at a
    # nine-handed 0.25/0.50 (0.10) table. If the gap is really the dead money
    # then the stack reads sit on a knowable side of the posts and the offset
    # can be taken out; if it is not, it is read noise and cannot. The
    # distinction is one ratio, so it is printed rather than assumed.
    rel = []
    for h in payable:
        pr, t = h.pot_result, h.table
        if (pr.trusted or pr.unreadable_seats or "sum to" not in pr.basis
                or not t.bb):
            continue
        n = sum(1 for x in h.seats if x.dealt_in is True)
        dead = (t.sb + t.bb + n * (t.ante or 0.0)) / t.bb
        if dead:
            rel.append(sum(x.net for x in pr.nets) / dead)
    if rel:
        rel.sort()
        print("  gap as a multiple of the hand's dead money: median %+.2f, "
              "%d of %d inside 0.8..1.2"
              % (rel[len(rel) // 2],
                 sum(1 for r in rel if 0.8 <= r <= 1.2), len(rel)))

# Does attribution fail on the same hands the preflop money fails on? The
# commitment channel reconciles per-seat chips against the pot caption and
# fails on two thirds of seat-rows; if these two gates are the same chip-label
# read, the rates here will differ sharply.
def reconciled(h):
    return h.commitments is not None and h.commitments.trusted


recon = [h for h in payable if reconciled(h)]
other = [h for h in payable if not reconciled(h)]
if recon and other:
    print("\nagainst the commitment channel's own gate:")
    for label, group in (("commitments reconciled", recon),
                         ("they did not", other)):
        got = sum(1 for h in group if h.pot_result.trusted)
        print("  %-24s %4d of %4d attributed (%.0f%%)"
              % (label, got, len(group), 100 * got / len(group)))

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
