"""Preflop ladder flags: RFI and 3Bet, from money that is already read.

Both were listed as blocked on ATTRIBUTION in battery.py, and the reason was
right about the hard case and wrong about the family. What blocks a per-player
3bet% is not knowing HOW MANY raises there were -- the stack channel reads
that and reconciles it against an independently-read pot caption
(railbird/commitments.py) -- it is knowing WHOSE each raise was, and only when
a rung is shared.

The amounts are TOTAL commitments, not stack falls
--------------------------------------------------
Everything here reads `db/stats._ladder`, which adds back the blind each seat
posted: the stack channel measures a commitment as a FALL in the stack and the
blinds are already up when the preflop span opens, so a big blind calling an
open to 3 falls only 2. Working in falls puts that seat on a rung of its own,
and a rung of its own is what every rule below reads as a raise. Totals need
the blinds located, which needs the position -- which these flags need anyway
for the betting order.

Only the TOP rung can name its raiser
-------------------------------------
The commitments are each seat's FINAL preflop total, so the ladder only shows
a rung that somebody was left standing on. Open to 3, get 3bet to 10, call:
the 3 is gone, and the hand is indistinguishable from an open to 10 that was
called. The consequence is sharper than it looks and it is what this module is
built around:

    on a rung below the top, being alone proves nothing. The raiser may have
    moved up to the rung above, which leaves a lone CALLER sitting there
    looking exactly like a raiser.

(That is also a live false-positive path in `db/stats._pfr`, which takes any
seat alone on any voluntary rung as a raiser. Noted, not changed here: it is
not this change's to make and it only ever over-counts PFR, never the
opportunity.)

On the top rung the same reasoning is sound in reverse -- nobody matched it,
so nobody called it, so whoever is there raised it. Which leaves two bases for
naming a raiser, and they are not the same kind of claim:

    alone     one seat on the rung. A rule of poker, as certain as the
              amounts behind it.
    earliest  several matched and this one's stack settled first. Timing, and
              weak: measured against the badge channel it names the opener
              right 11 times in 13 and the 3bettor 2 times in 4.

(`commitments._who_raised` draws the same distinction, but over the stack
falls and so over the wrong rungs for the blinds; the levels are rebuilt from
totals here instead.)

Which gives exactly two shapes of hand that can be read, and no others:

* **One voluntary rung.** The top rung IS the open, so the opener is named --
  soundly if alone, by timing if the open was called. RFI and a 3bet
  opportunity for the whole audience, with nobody having taken it.
* **Two voluntary rungs, top rung unshared.** The 3bettor is named soundly.
  The opener cannot have moved above the open rung, because the rung above is
  occupied by one seat and that seat is the 3bettor -- so the opener is on the
  open rung after all, and is named there by the same two bases.

A two-rung hand whose top rung is SHARED yields nothing: the 3bettor is a coin
flip between the seats on it, and the opener may be any of them or any seat on
the rung below. Both flags are refused on it rather than guessed.

Timing is accepted for the opener and refused for the 3bettor
-------------------------------------------------------------
The opener at 11 in 13 mostly buys the DENOMINATOR -- where the open was is
what says who faced it -- and refusing it as well leaves only the opens nobody
called, which is not a sample of anything. Every seat-hand resting on it
carries `open_from_timing`, shown as a count beside the rate the way
`pfr_from_money` and `vpip_inferred` already are. The 3bettor is a numerator,
2 in 4 is a coin flip, and a 3bet credited to the wrong seat is worse than
none; where it cannot be named the hand is VOIDED for 3bet rather than scored
as zeroes, which would deny a 3bet that demonstrably happened.

The bias that is left, and why it is reported rather than hidden
---------------------------------------------------------------
A voided hand takes one numerator and only its own handful of denominators
out of the sample, and 3bets are scarce while opportunities are not -- so
voiding understates 3bet% by considerably more than it shrinks the sample.
**3Bet% here is a LOWER BOUND, and the size of the gap is knowable**, which
is why every seat of a voided hand carries `p_3bet_void`: the page can then
say how many of the 3bets it saw it could not attribute, instead of implying
there were none.

What is deliberately NOT here
-----------------------------
**Fold to PF 3Bet, which this scaffolding reaches and which must not ship.**
A 3bet is only attributable when its rung is unshared, and an unshared 3bet
rung means nobody matched it -- so every seat that faced it folded, and the
stat would read 100% on every hand it can be computed from. It is an artefact
of which hands survive attribution rather than a fact about anyone, and it
stays blocked with that as the reason.

4Bet+, steal and cold-call are out for a different reason: the lap walk below
is exact for the first two laps -- the deal, and the response to the open --
and a 4bet opens a third, where a seat can face two raises before acting and
the final amounts stop saying which it folded to. So every flag here refuses
outright on a hand with three or more voluntary rungs.
"""

from __future__ import annotations

from .. import commitments as cm
from .. import model as m

# Amounts are big blinds read off stacks, and the rung tolerance is what the
# rest of the money channel already treats as the same amount. It is also why
# a short call cannot be told from a matched one in here.
TOL = cm.RUNG_TOL

FLAGS = ("rfi", "rfi_opp",
         "p_3bet", "p_3bet_opp",
         "open_from_timing", "p_3bet_void")


def _blank(hand: m.Hand) -> dict[int, dict]:
    return {s.seat: {k: None for k in FLAGS} for s in hand.seats}


def _voluntary(totals: dict[int, float]) -> list[list[float]]:
    """The commitment levels above one big blind, lowest first.

    Rebuilt from TOTAL commitments rather than taken from
    `commitments.raises`, which counts levels in stack falls and so splits a
    blind off onto a level of its own.
    """
    return [lv for lv in cm.rungs(sorted(totals.values()))
            if lv[0] > 1.0 + TOL]


def _on(totals: dict[int, float], level: list[float]) -> list[int]:
    return [s for s, t in totals.items()
            if any(abs(t - v) <= 1e-9 for v in level)]


def _raiser(hand: m.Hand, seats: list[int]) -> tuple[int | None, bool]:
    """Who put a rung up, and whether that rests on timing.

    One seat on the rung is a rule. Several, and the only separator is which
    stack settled first -- `settled_frame`, the same basis
    `commitments._who_raised` uses, and two seats settling in one frame
    returns nobody rather than picking.
    """
    if len(seats) == 1:
        return seats[0], False
    c = hand.commitments
    stamped = [(x.settled_frame, x.seat) for x in (c.seats if c else [])
               if x.seat in seats and x.settled_frame is not None]
    if not stamped:
        return None, False
    first = min(f for f, _ in stamped)
    earliest = [s for f, s in stamped if f == first]
    if len(earliest) != 1:
        return None, False
    return earliest[0], True


def _read_ladder(hand: m.Hand, totals: dict[int, float]
                 ) -> tuple[int | None, bool, int | None, int]:
    """(opener, opener rests on timing, 3bettor, voluntary rungs).

    See the module docstring: everything below the top rung is unreadable, so
    a hand is read only where the top rung IS the open, or where it is an
    unshared 3bet, which pins the opener to the rung beneath it.
    """
    above = _voluntary(totals)
    n = len(above)
    if n == 1:
        seat, timed = _raiser(hand, _on(totals, above[0]))
        return seat, timed, None, n
    if n == 2:
        top = _on(totals, above[1])
        if len(top) == 1:
            seat, timed = _raiser(hand, _on(totals, above[0]))
            return seat, timed, top[0], n
    return None, False, None, n


def flags(hand: m.Hand, order: list[int] | None,
          lad: dict | None) -> dict[int, dict]:
    """Ladder flags per seat. Pure; every value is 1, 0 or None.

    `order` is the preflop betting order and `lad` the total-commitment ladder,
    both from `db/stats` -- passed in rather than imported, since stats.py has
    them already and they are what the rest of the flag row is built on too.

    None everywhere unless all of these hold, and none can stand in for
    another:

      * the betting order is known, which needs a button its neighbouring
        hands corroborate (`db/stats.ring`);
      * the commitments reconciled with the pot caption, since a summed check
        that fails cannot say which seat is wrong (`db/stats._ladder`);
      * the hand holds at most two voluntary rungs -- see the module
        docstring on the third lap.
    """
    out = _blank(hand)
    if order is None or lad is None:
        return out
    bb = hand.table.bb or 0
    if not bb:
        return out
    totals = {s: t for s, t in lad["totals"].items() if s in set(order)}
    if len(totals) != len(order):
        return out

    opener, by_timing, three, raises = _read_ladder(hand, totals)
    if raises > 2:
        return out

    # What each seat was made to post, so that money in by choice can be told
    # from money in the blind. The totals include it; the antes do not appear
    # at all, since they are `commitments.dead` rather than anyone's
    # commitment.
    posted = {s: 0.0 for s in order}
    posted[order[-2]] = hand.table.sb / bb
    posted[order[-1]] = 1.0
    entered = {s: totals[s] > posted[s] + TOL for s in order}

    _rfi(out, order, entered, opener, raises)
    _three_bet(out, order, entered, opener, three, raises)

    # Nothing could be read of this hand's ladder beyond the fact that a
    # 3bet is in it. Carried on every seat, because its whole job is to say
    # how big the hole in the rate beside it is.
    void = int(raises == 2 and three is None)
    marked = [k for k in FLAGS if k not in ("p_3bet_void", "open_from_timing")]
    for seat in order:
        out[seat]["p_3bet_void"] = void
        if any(out[seat][k] is not None for k in marked):
            out[seat]["open_from_timing"] = int(by_timing)
    return out


def _rfi(out, order, entered, opener, raises) -> None:
    """Raise first in: raised with nobody in the pot ahead of them.

    The opportunity is "unopened when it was my turn", and a seat ahead of
    the opener cannot have cold-called the open -- its first turn came before
    the open existed -- so any chips in front of it got there by limping. A
    limp opens nothing but it does close the first-in window, since a raise
    over limpers is not a raise first in, so the window ends at the first
    voluntary chip either way.

    KNOWN UNDERCOUNT, and it is this module's only wrong answer rather than
    absent one. A limper that later calls the raise is on the raiser's rung,
    and so is an opener that got 3bet and called -- those two hands have
    identical final amounts (see the test of the same name). The limped
    reading is the one taken, so an opener in that spot is scored 0 instead of
    1. It cannot be gated away, because the two readings are the same numbers.
    """
    if raises and opener is None:
        return                          # an open happened; whose, unknown
    for seat in order:
        out[seat]["rfi_opp"] = 1
        out[seat]["rfi"] = 1 if seat == opener else 0
        if seat == opener or entered[seat]:
            break   # behind a raise, or behind a limp, it is not first in


def _after(order: list[int], seat: int) -> list[int]:
    """Turn order starting after `seat`: the rest of the lap, then the front.

    Preflop that is literally what happens. The open is made at some point in
    the lap and the action carries on clockwise from there, which brings it
    round to the seats that limped in ahead of the raiser and are owed a
    second turn.
    """
    i = order.index(seat)
    return order[i + 1:] + order[:i]


def _three_bet(out, order, entered, opener, three, raises) -> None:
    """A raise of a raise. The opportunity is the open's whole audience.

    Everyone who gets a turn after the open faced exactly one raise, and that
    is the PT3 denominator. A seat whose commitment never left zero is in it
    too -- folding to the open is declining a 3bet, not missing the chance --
    and that is the half of the denominator a tracker reading only witnessed
    actions loses. A hand with one raise therefore scores a zero for the whole
    audience: a fact about the ladder, not a miss.
    """
    if not raises or opener is None:
        return
    if raises > 1 and three is None:
        return                  # voided; see the module docstring
    io = order.index(opener)
    for seat in _after(order, opener):
        # A seat yet to act always gets a turn; a seat ahead of the raiser
        # only gets a second one if it limped in.
        if order.index(seat) < io and not entered[seat]:
            continue
        out[seat]["p_3bet_opp"] = 1
        out[seat]["p_3bet"] = 1 if seat == three else 0
        if seat == three:
            break               # behind the 3bet, the next raise is a 4bet
