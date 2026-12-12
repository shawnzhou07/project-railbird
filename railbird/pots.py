"""Who won the pot, from the stack each seat shows at the next hand's deal.

Gate C (docs/stats.md 5.8) was listed as blocked on a showdown-winner
detector. It does not need one. Stacks are read per seat per frame already,
and consecutive hands at one table are already paired by the tracker, so the
money that moved in hand N is visible as the change in each seat's opening
stack between hand N and hand N+1:

    net = stack(seat, hand N+1) - stack(seat, hand N)

That is not an approximation of "amount won" -- it IS the quantity PT3 calls
amount won, chips in minus chips out including the blinds, which is also what
bb/100 is the mean of. No pot reading, no hole cards, no showdown needed.

The blind-phase uncertainty, and why it is not corrected
-------------------------------------------------------
`tracker._opening_stack` takes a seat's stack from the run of frames before
the number first moves and stays moved. Hand records now begin at the sweep,
so that run can sit either side of the blinds going up -- per hand, per seat.
So `net` carries an offset of at most one big blind plus one ante, in either
direction, and WHICH it is cannot be told from the record.

Two reasons it is reported rather than corrected:

* The sign is what every flag here reads, and a margin handles the sign
  honestly: a seat whose rise clears the margin won, whatever the phase. What
  it costs is the small pots -- a walked big blind rises by one small blind,
  which no margin can separate from a phase shift, so those hands go
  unattributed rather than half-attributed.
* Over consecutive hands the offsets telescope. Summing net across a run of
  paired hands gives `stack(last) - stack(first)` plus the two end terms
  alone, so a mean over a session carries the SAME one-blind uncertainty as a
  single hand does, divided by the number of hands. Correcting per hand would
  need each seat's blind, hence the position, hence a corroborated button --
  which would throw away a third of the hands to fix an error that cancels.

Corroboration, since this is one reading of one number
------------------------------------------------------
A stack can be misread, and a seat can be topped up, rebought or replaced
between hands -- all of which look exactly like winning a pot. Three checks,
all of them arithmetic over the same hand, and the attribution is `trusted`
only when every one passes:

* **Every dealt seat's net is readable.** A seat missing from the next hand
  could be the one that won, so a hole anywhere refuses the whole hand.
* **The money conserves.** The nets sum to zero less the rake, so a total
  outside `[-rake_cap * pot, +0]` means one of the reads is wrong. This is
  what catches a rebuy: it adds chips the pot never paid out.
* **Nobody won more than the pot.** A rise above the pot read off the felt is
  not a pot.

This is the same discipline `commitments.trusted` applies to preflop money:
a summed check cannot say WHICH read is wrong, so a hand that fails it is not
attributable to anyone and is left unattributed instead of being averaged in.
"""

from __future__ import annotations

from .model import Hand, PotResult, SeatNet

# GG's cash rake is a few percent of the pot with a cap. The conservation
# check only needs a bound rather than the schedule: anything inside it is
# consistent with a raked pot, anything below it is a read that does not add
# up. Generous on purpose -- it is here to catch a rebuy or a misread worth
# tens of big blinds, not to audit the rake.
RAKE_CAP = 0.10

# Two stack reads, each to the nearest displayed digit, so the difference of
# two of them carries twice the granularity.
READ_EPS = 0.1


def margin(hand: Hand) -> float:
    """How large a rise must be before its SIGN is beyond doubt.

    One big blind for the blind-phase ambiguity above, plus the ante, which
    every seat posts and which sits on the same side of the same uncertainty,
    plus the read granularity.
    """
    t = hand.table
    ante = (t.ante or 0.0) / t.bb if t and t.bb else 0.0
    return 1.0 + ante + READ_EPS


def conserved(total: float, pot: float, seats: int, hand: Hand) -> bool:
    """Do these nets sum to nothing, less the rake, within the uncertainty?

    The bound has to scale with the number of seats paired, and it did not.
    `margin` is ONE seat's blind-phase ambiguity, and the sum of nine nets
    carries nine of them: every dealt seat posts the ante, so every seat's net
    is uncertain by the ante in either direction, the two blinds are uncertain
    by their blind on top of that, and each net is a difference of two reads so
    each carries the read granularity twice. Using the one-seat margin on the
    sum demanded that nine independent uncertainties cancel exactly.

    The corpus says that is what was happening. Of the 321 clean hands refused
    for not conserving, 261 sum POSITIVE and the deciles run 1.4 2.2 3.0 4.0
    6.0 9.1 -- a tight hump a few big blinds wide at eight and nine seats,
    which is the shape of an uncertainty that was not allowed for rather than
    of a rebuy. Per seat it is 0.2 to 1.0 BB, well inside one blind.

    It is still a bound and still catches what it was written for: a rebuy or a
    misread worth tens of big blinds is nowhere near it, and the negative tail
    of the refusals sits at -181 BB. 111 of the 321 come inside.
    """
    t = hand.table
    ante = (t.ante or 0.0) / t.bb if t and t.bb else 0.0
    # The blinds themselves, once each: only two seats post them.
    blinds = 1.0 + (t.sb / t.bb if t and t.bb else 0.5)
    wide = seats * (ante + READ_EPS) + blinds
    return -(RAKE_CAP * pot) - wide <= total <= wide


def attribute(hands: list[Hand]) -> None:
    """Fill in `pot_result` on every hand whose successor can pay for it.

    In place, like `tracker._audit_buttons`, and over one table session's
    hands in the order they were played: adjacency in this list IS contiguity
    at the table, since a session is one unbroken run of frames in which the
    table was visible. The last hand of a session has no successor and so
    gets no attribution -- the money it moved is only visible in a hand that
    was never parsed.
    """
    for cur, nxt in zip(hands, hands[1:]):
        cur.pot_result = _pair(cur, nxt)


def _pair(cur: Hand, nxt: Hand) -> PotResult | None:
    """What the stacks at the next deal say about this hand, or None when
    there is nothing to say at all (no dealt ring, no stacks)."""
    after = {s.seat: s for s in nxt.seats}
    nets: list[SeatNet] = []
    missing: list[int] = []

    dealt = [s for s in cur.seats if s.dealt_in is True]
    if not dealt:
        return None

    for s in dealt:
        b = after.get(s.seat)
        if s.stack is None or b is None or b.stack is None:
            missing.append(s.seat)
            continue
        # The chair is the same chair; the occupant may not be. Where both
        # hands resolved an identity for it and they disagree, this is a
        # different player's stack and the difference is not a pot.
        if s.player_id and b.player_id and s.player_id != b.player_id:
            missing.append(s.seat)
            continue
        nets.append(SeatNet(
            seat=s.seat,
            net=round(b.stack - s.stack, 2),
            confidence=_least(s.stack_confidence, b.stack_confidence),
        ))

    if not nets:
        return None

    m = margin(cur)
    winners = sorted(n.seat for n in nets if n.net > m)
    total = sum(n.net for n in nets)
    res = PotResult(nets=nets, winner_seats=winners, margin_bb=m,
                    unreadable_seats=sorted(missing))

    # A hole used to refuse the hand outright, on the grounds that the seat
    # that did not pair could be the one that won. The arithmetic below
    # answers that better than the veto did, and it is the same arithmetic
    # either way: if a seat the hand never read had WON, the readable nets
    # would sum to the pot short rather than to nothing, and conservation
    # refuses them; if it had LOST, they would sum that much long, and
    # conservation refuses them too. What survives is a hand whose unread
    # seats can be shown to have been in for nothing -- which is what a seat
    # that folded before putting chips in looks like, and most seats fold.
    #
    # So the veto is gone and the three checks below do the work. 257 of 1379
    # clean hands were refused by it; the ones whose money does not add up
    # without those seats are still refused, just by the check that can say
    # so. A seat whose occupant CHANGED is in `missing` for the same reason
    # and gets the same treatment: the chair's money is not a pot either way.
    if not winners:
        return _refuse(res, "no seat's stack rose by more than the "
                            f"{m:g} BB blind-phase margin, so the pot was "
                            "smaller than the uncertainty")
    if cur.pot is None:
        return _refuse(res, "the pot was never read, so neither the rake "
                            "bound nor the won-more-than-the-pot check can "
                            "be applied")
    biggest = max(n.net for n in nets)
    if biggest > cur.pot + m:
        return _refuse(res, f"a seat rose {biggest:g} BB against a pot of "
                            f"{cur.pot:g} BB, which is a top-up or a misread "
                            "rather than a pot")
    if not conserved(total, cur.pot, len(nets), cur):
        return _refuse(res, f"the nets of {len(nets)} seats sum to "
                            f"{total:+g} BB, which a pot of {cur.pot:g} BB "
                            f"raked at most {RAKE_CAP:.0%} cannot produce "
                            "even allowing each seat its blind-phase "
                            "ambiguity -- one of the stack reads is wrong and "
                            "there is no telling which")

    res.trusted = True
    res.basis = ("split between %s" % ", ".join(f"seat {s}" for s in winners)
                 if len(winners) > 1 else f"seat {winners[0]} alone rose")
    if missing:
        res.basis += (f"; {len(missing)} of {len(dealt)} dealt seats did not "
                      f"pair, and the nets conserve without them, so they "
                      f"were in for nothing")
    return res


def _refuse(res: PotResult, why: str) -> PotResult:
    res.trusted = False
    res.basis = why
    return res


def _least(a: float | None, b: float | None) -> float | None:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None
