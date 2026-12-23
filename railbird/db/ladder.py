"""Preflop ladder flags, from money that is already read.

TWO READINGS, AND THE REPLAY IS THE PREFERRED ONE
-------------------------------------------------
Everything below the first section was written when `commitments` kept only
each seat's FINAL preflop total, and it is still what runs on an artifact
parsed back then. It is now the fallback. The channel keeps each seat's
TRAJECTORY -- the levels it passed through and the frame it reached each --
and `db/paths.py` replays the betting round from them, which names the raiser
of every rung from the turn order rather than from the top rung alone. Where
the replay closes, these flags come from it and the whole preflop battery is
computable: RFI, 3Bet proper (including a 3bet that was CALLED), 4Bet+, Fold
to 3Bet, Cold Call and the steal family. Where it does not -- an older
artifact, or a hand whose story will not close -- the reading below runs
instead and the extra flags stay None. `path_read` says which of the two a
seat-hand rests on, and `path_void` counts the hands the replay refused.

The rest of this docstring describes the FALLBACK.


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

(That was also a live false-positive path in `db/stats._pfr`, which took any
seat alone on any voluntary rung as a raiser. It now requires the top rung,
for the reason below.)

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
**Fold to PF 3Bet, out of the FALLBACK and shipped from the replay.** On the
final-totals reading a 3bet is only attributable when its rung is unshared,
and an unshared 3bet rung means nobody matched it -- so every seat that faced
it folded, and the stat would have read 100% on every hand it could be
computed from. That is an artefact of which hands survive attribution rather
than a fact about anyone, and it is why the flag is not filled here. The
replay attributes a 3bet that was CALLED as readily as one that was not, so
the survivorship is gone and `fold_3bet` is computed there.

4Bet+, steal and cold-call are out of the FALLBACK for a different reason:
the lap walk below is exact for the first two laps -- the deal, and the
response to the open -- and a 4bet opens a third, where a seat can face two
raises before acting and the final amounts stop saying which it folded to. So
every flag in the fallback refuses outright on a hand with three or more
voluntary rungs. The replay has no such limit: it walks as many laps as the
trajectories took, which is why those three ship from it.
"""

from __future__ import annotations

from .. import commitments as cm
from .. import model as m
from . import paths

# Amounts are big blinds read off stacks, and the rung tolerance is what the
# rest of the money channel already treats as the same amount. It is also why
# a short call cannot be told from a matched one in here.
TOL = cm.RUNG_TOL

# The flag row this module fills. The first six are available from either
# reading; everything after `p_3bet_void` needs the replay, which needs a
# trajectory, so they are None on an artifact parsed before one was kept.
FLAGS = ("rfi", "rfi_opp",
         "p_3bet", "p_3bet_opp",
         # A DIMENSION, not a flag: the OPENER's position on a seat-hand that
         # faced an open. It is what splits PT4's 3Bet VS Position, which
         # asks the same 3bets again grouped by who opened rather than by who
         # 3bet. See `_three_bet`.
         "p_3bet_vs",
         "open_from_timing", "p_3bet_void",
         "p_4bet", "p_4bet_opp",
         "fold_3bet", "fold_3bet_opp",
         "cold_call", "cold_call_opp",
         "steal_att", "steal_att_opp",
         "fold_bb_steal", "fold_bb_steal_opp",
         "fold_sb_steal", "fold_sb_steal_opp",
         "steal_success", "steal_success_opp",
         "squeeze", "squeeze_opp",
         # The other answers to questions the replay already asks. Every one
         # of them is one decision's shape off the same walk -- no new
         # evidence, no new gate -- and they are the widest denominators the
         # battery was missing (docs/stats.md 23).
         "fold_rfi", "fold_rfi_opp",
         "defend_bb", "defend_bb_opp",
         "defend_sb", "defend_sb_opp",
         "fold_4bet", "fold_4bet_opp",
         "isolate", "isolate_opp",
         "over_limp", "over_limp_opp",
         "fold_squeeze", "fold_squeeze_opp",
         "call_3bet", "call_3bet_opp",
         "p_3bet_ip", "p_3bet_ip_opp",
         "p_3bet_oop", "p_3bet_oop_opp",
         "p_3bet_steal", "p_3bet_steal_opp",
         # What a limper did when the pot got raised behind it: fold, call or
         # raise, three answers sharing limp_fold_opp. See `_limp_answers`.
         "limp_fold", "limp_fold_opp",
         "limp_call", "limp_raise",
         # Amounts rather than flags, which is why they are not 1/0: the
         # trajectory already holds what every rung was TO, so the sizing
         # family is arithmetic over it and needs nothing else.
         "open_size", "p_3bet_size", "p_3bet_mult",
         "af_p_agg", "af_p_call", "af_p_check", "af_p_fold",
         "path_read", "path_void")

# Flags only the replay can fill, kept as a set so the fallback can state
# plainly that it does not fill them rather than quietly writing zeroes.
PATH_ONLY = ("p_4bet", "p_4bet_opp", "fold_3bet", "fold_3bet_opp",
             "cold_call", "cold_call_opp", "steal_att", "steal_att_opp",
             "fold_bb_steal", "fold_bb_steal_opp",
             "fold_sb_steal", "fold_sb_steal_opp",
             "steal_success", "steal_success_opp",
             "squeeze", "squeeze_opp",
             "fold_rfi", "fold_rfi_opp",
             "defend_bb", "defend_bb_opp",
             "defend_sb", "defend_sb_opp",
             "fold_4bet", "fold_4bet_opp",
             "isolate", "isolate_opp",
             "over_limp", "over_limp_opp",
             "fold_squeeze", "fold_squeeze_opp",
             "call_3bet", "call_3bet_opp",
             "p_3bet_ip", "p_3bet_ip_opp",
             "p_3bet_oop", "p_3bet_oop_opp",
             "p_3bet_steal", "p_3bet_steal_opp",
             "limp_fold", "limp_fold_opp",
             "limp_call", "limp_raise",
             "open_size", "p_3bet_size", "p_3bet_mult",
             "af_p_agg", "af_p_call", "af_p_check", "af_p_fold")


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
          lad: dict | None, pos: dict[int, int | None] | None = None
          ) -> dict[int, dict]:
    """Ladder flags per seat. Pure; every flag is 1, 0 or None, and the three
    SIZES are big blinds or a multiple of one -- see FLAGS.

    `order` is the preflop betting order and `lad` the total-commitment ladder,
    both from `db/stats` -- passed in rather than imported, since stats.py has
    them already and they are what the rest of the flag row is built on too.
    `pos` is the same module's seat -> position map, needed by one column
    alone (`p_3bet_vs`) and passed the same way rather than re-derived here,
    so the blind pinning is written down in one place.

    None everywhere unless both of these hold, and neither can stand in for
    the other:

      * the betting order is known, which needs a button its neighbouring
        hands corroborate (`db/stats.ring`);
      * the commitments reconciled with the pot caption, since a summed check
        that fails cannot say which seat is wrong (`db/stats._ladder`).

    Then the replay is tried first (`db/paths`), and the final-totals reading
    is what runs when there is no trajectory to replay or the replay refuses
    the hand.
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

    # What each seat was made to post, so that money in by choice can be told
    # from money in the blind. The totals include it; the antes do not appear
    # at all, since they are `commitments.dead` rather than anyone's
    # commitment.
    posted = {s: 0.0 for s in order}
    posted[order[-2]] = hand.table.sb / bb
    posted[order[-1]] = 1.0

    levels = paths.seat_levels(hand, posted)
    if levels is not None:
        path = paths.read(order, posted, totals, levels)
        if path is not None:
            _from_path(out, order, path, _witness(hand), pos)
            return out
        # A trajectory was there and the story would not close. That is a
        # fact about the hand worth recording: it is the difference between
        # "no 3bet happened" and "something happened that could not be read".
        _legacy(out, hand, order, totals, posted, pos)
        for seat in order:
            out[seat]["path_void"] = 1
        return out

    _legacy(out, hand, order, totals, posted, pos)
    return out


def posted(hand: m.Hand, order: list[int]) -> dict[int, float]:
    """What each seat was made to put in before the first lap, in big blinds.

    The blinds are derived from the betting order rather than read off the
    felt: the last two seats to act on the first lap ARE the small and big
    blind, which is what makes them findable at all.
    """
    bb = hand.table.bb or 0
    out = {s: 0.0 for s in order}
    if bb:
        out[order[-2]] = hand.table.sb / bb
        out[order[-1]] = 1.0
    return out


def replay(hand: m.Hand, order: list[int] | None,
           lad: dict | None) -> paths.Path | None:
    """The preflop betting round, replayed, or None.

    Exposed because the POSTFLOP flags need the preflop aggressor and it is
    the last raiser of this path -- recomputing it from the amounts would be a
    second answer to a question already answered here.
    """
    if order is None or lad is None or not (hand.table.bb or 0):
        return None
    totals = {s: t for s, t in lad["totals"].items() if s in set(order)}
    if len(totals) != len(order):
        return None
    levels = paths.seat_levels(hand, posted(hand, order))
    if levels is None:
        return None
    return paths.read(order, posted(hand, order), totals, levels)


def _legacy(out: dict[int, dict], hand: m.Hand, order: list[int],
            totals: dict[int, float], posted: dict[int, float],
            pos: dict[int, int | None] | None = None) -> None:
    """The final-totals reading: RFI and 3Bet only, on two hand shapes.

    Everything the module docstring says about the top rung applies here and
    only here. Kept because an artifact parsed before the trajectory existed
    still has to produce the two stats it already produced -- the alternative
    is every number on the page dropping to zero until the corpus is
    re-parsed.
    """
    opener, by_timing, three, raises = _read_ladder(hand, totals)
    if raises > 2:
        return
    entered = {s: totals[s] > posted[s] + TOL for s in order}

    _rfi(out, order, entered, opener, raises)
    _three_bet(out, order, entered, opener, three, raises, pos)

    # Nothing could be read of this hand's ladder beyond the fact that a
    # 3bet is in it. Carried on every seat, because its whole job is to say
    # how big the hole in the rate beside it is.
    void = int(raises == 2 and three is None)
    marked = [k for k in FLAGS
              if k not in ("p_3bet_void", "open_from_timing", "p_3bet_vs",
                           "path_read", "path_void", *PATH_ONLY)]
    for seat in order:
        out[seat]["p_3bet_void"] = void
        out[seat]["path_read"] = 0
        if any(out[seat][k] is not None for k in marked):
            out[seat]["open_from_timing"] = int(by_timing)


# ----------------------------------------------------------- the replay

# Seats that can steal: the two seats before the button and the small blind.
# The big blind cannot -- there is nothing left to raise first in against --
# and anything earlier than the cutoff is an open rather than a steal.
def _steal_seats(order: list[int]) -> set[int]:
    btn, sb = order[-3], order[-2]
    co = order[-4] if len(order) >= 4 else None
    return {s for s in (co, btn, sb) if s is not None}


def _witness(hand: m.Hand) -> set[int]:
    """Seats SEEN taking no preflop action. See commitments.witnessed_checks.

    Preflop needs this far less often than a postflop street does, and the
    reason is the blinds: the pot caption the commitments reconcile against is
    an ABSOLUTE reading of a non-zero pot rather than a difference of two
    captions, so a big blind that in fact raised and went unread would leave
    the sum short of the caption and the hand would never reconcile. Every
    preflop check is therefore witnessed by arithmetic -- except in a WALK,
    where nobody entered voluntarily, the caption is just the dead money and
    the big blind's check is as invisible as a check on an unbet street. That
    one hand shape is what this is for.
    """
    c = hand.commitments
    return {w.seat for w in c.checks} if c is not None else set()


def _from_path(out: dict[int, dict], order: list[int],
               path: paths.Path, witness: set[int] | None = None,
               pos: dict[int, int | None] | None = None) -> None:
    """Every preflop flag, read off a replayed betting round.

    Each flag below is one decision's shape. That is the point of the replay:
    `raises_standing` is how many raises a seat was facing when it was ASKED,
    which is the denominator every one of these stats needs and which no
    amount of looking at final totals can recover. Nothing here is a
    heuristic -- the only inference in the whole family happens inside
    `paths.read`, and it refuses the hand rather than guessing.
    """
    bb_seat, sb_seat, btn = order[-1], order[-2], order[-3]
    stealers = _steal_seats(order)
    opener = path.raisers[0] if path.raisers else None
    # Did anybody put money in by choice. That is what makes the pot caption
    # bound the round above the dead money, and so what witnesses a check.
    _entered = bool(path.raisers) or any(d.kind == paths.CALL
                                         for d in path.decisions)
    # A steal attempt is a first-in open from a stealing seat, which is the
    # same decision RFI scores -- so it is read off that decision, not
    # reconstructed from the amounts.
    steal_by = None
    for seat in order:
        out[seat]["path_read"] = 1
        out[seat]["path_void"] = 0
        # Timing names nobody here: the raiser of every rung comes from the
        # turn order. Reported as 0 rather than None so the count beside the
        # rate keeps meaning what it says.
        out[seat]["open_from_timing"] = 0
        out[seat]["p_3bet_void"] = 0
        # AF's two terms. Zero, not None: a seat that was asked and never
        # raised contributes a real zero to the numerator, and a seat that
        # never called contributes a real zero to the denominator. See
        # `db/post._af` for why these counts are exact rather than seen.
        out[seat]["af_p_agg"] = 0
        out[seat]["af_p_call"] = 0
        out[seat]["af_p_fold"] = 0
        # AFq's fourth term. A preflop check happens in one place -- the big
        # blind with nobody having raised -- and the caption witnesses it
        # wherever anybody entered the pot voluntarily. In a walk nothing
        # does, so the count is None there unless the frames saw the check,
        # and AFq goes unobserved for that seat-hand rather than counting a
        # check nobody watched. See `_witness`.
        out[seat]["af_p_check"] = 0 if _entered or seat in (witness or set()) \
            else None

    # How many seats have called since the standing raise was made. A raise
    # over an open that somebody has already called is a squeeze, which is a
    # different decision from a plain 3bet -- there is dead money in it and
    # two players to get through -- so it is counted separately rather than
    # folded into the 3bet rate.
    called_since = 0
    # Which RUNGS were squeezes, by index -- the open is rung 0, a 3bet rung
    # 1. A seat asked with two raises standing is answering rung 1, so this is
    # what lets "fold to a squeeze" be told from "fold to a 3bet": the price
    # is the same and the decision is not.
    squeezed: set[int] = set()
    for d in path.decisions:
        row = out[d.seat]
        if d.raises_standing == 1 and called_since:
            _mark(row, "squeeze", d.kind == paths.RAISE)
            if d.kind == paths.RAISE:
                squeezed.add(d.raises_standing)
        if d.kind == paths.CALL:
            called_since += 1
            row["af_p_call"] += 1
        elif d.kind == paths.RAISE:
            called_since = 0
            row["af_p_agg"] += 1
        elif d.kind == paths.FOLD:
            row["af_p_fold"] += 1
        elif d.kind == paths.CHECK and row["af_p_check"] is not None:
            row["af_p_check"] += 1
        first_in = (d.turn == 0 and d.raises_standing == 0
                    and d.entered_before == 0 and d.seat != bb_seat)
        if first_in:
            _mark(row, "rfi", d.kind == paths.RAISE)
            if d.seat in stealers:
                _mark(row, "steal_att", d.kind == paths.RAISE)
                if d.kind == paths.RAISE:
                    steal_by = d.seat
        # 3Bet: raising over exactly one raise. The opportunity is every seat
        # that got a turn while a single raise stood, folds included -- the
        # half of the denominator a witnessed-action tracker loses.
        if d.raises_standing == 1:
            _mark(row, "p_3bet", d.kind == paths.RAISE)
            # Who opened, as a position: PT4's 3Bet VS Position groups the
            # same 3bets by this instead of by the 3bettor's own seat. The
            # opener is `path.raisers[0]`, already named by the replay.
            row["p_3bet_vs"] = (pos or {}).get(opener)
        # 4Bet+: raising over a 3bet or more. Lumped as PT4 lumps it, since a
        # 5bet is the same decision one rung up and splitting it costs the
        # sample without adding a question.
        if d.raises_standing >= 2:
            _mark(row, "p_4bet", d.kind == paths.RAISE)
        # Fold to a 3bet, which is a question only about the seat that OPENED:
        # it raised, got raised back, and had to answer. A seat that merely
        # called the open and then faced the 3bet is a cold-caller facing a
        # squeeze, which is a different stat and is not this one.
        if d.raises_standing == 2 and path.raise_index(d.seat) == 0:
            _mark(row, "fold_3bet", d.kind == paths.FOLD)
        # Cold call: calling a raise with nothing in yet. The blinds are
        # excluded -- their money is posted rather than invested, and calling
        # a raise out of the blind is a different decision at a different
        # price, which is what `fold_pf_raise` is about.
        if (d.raises_standing >= 1 and d.invested_before <= TOL
                and d.seat not in (sb_seat, bb_seat)):
            _mark(row, "cold_call", d.kind == paths.CALL)
        # Fold to an open: the same decision cold call scores, answered the
        # other way. Widest denominator in the family, since most seats
        # dealt a hand face exactly this.
        if (d.raises_standing == 1 and d.invested_before <= TOL
                and d.seat not in (sb_seat, bb_seat)):
            _mark(row, "fold_rfi", d.kind == paths.FOLD)
        # Blind defence against ANY open rather than against a steal only.
        # The steal pair asks about late position; this asks what the blind
        # does with its own money, which is the version regs quote, and its
        # denominator is wider by every open from early position.
        if (d.turn == 0 and d.raises_standing == 1
                and d.seat in (sb_seat, bb_seat)):
            _mark(row, "defend_bb" if d.seat == bb_seat else "defend_sb",
                  d.kind != paths.FOLD)
        # Raise over limpers, and limp behind them: one decision, two
        # answers, and neither is RFI -- the first-in window shut when the
        # first limper entered. The replay separates them from an open for
        # free, which is why RFI's window closing is not a loss.
        if (d.turn == 0 and d.raises_standing == 0 and d.entered_before > 0
                and d.seat not in (sb_seat, bb_seat)):
            _mark(row, "isolate", d.kind == paths.RAISE)
            _mark(row, "over_limp", d.kind == paths.CALL)
        # The 3bettor answering a 4bet, which is the same shape as the opener
        # answering a 3bet one rung up.
        if d.raises_standing == 3 and path.raise_index(d.seat) == 1:
            _mark(row, "fold_4bet", d.kind == paths.FOLD)
        # Facing a 3bet and calling it. Asked of every seat rather than of
        # the opener alone, so it is not the complement of Fold to 3Bet.
        if d.raises_standing == 2:
            _mark(row, "call_3bet", d.kind == paths.CALL)
        # Facing a squeeze having already put chips in: the cold caller that
        # got raised off its call. Not the opener, which is Fold to 3Bet.
        if (d.raises_standing == 2 and 1 in squeezed
                and d.invested_before > TOL
                and path.raise_index(d.seat) != 0):
            _mark(row, "fold_squeeze", d.kind == paths.FOLD)
        # 3Bet split by whether this seat will act after the opener once the
        # flop comes down. One bit off the order the replay already walked,
        # and the one positional split that does not need a position bucket.
        if d.raises_standing == 1 and opener is not None:
            _mark(row, "p_3bet_ip" if _in_position(order, d.seat, opener)
                  else "p_3bet_oop", d.kind == paths.RAISE)
        # 3Bet against a STEAL rather than against any open. The same
        # decision as the row above, restricted to the opens made first-in
        # from the cutoff, the button or the small blind -- which the replay
        # has already named by the time any seat answers it, since the steal
        # IS the raise that put `raises_standing` at one. A raise over an
        # open that somebody has already called counts here too: the open
        # being a steal is a fact about the opener and does not stop being
        # one when a caller comes along, and the squeeze column is where
        # that shape is told apart.
        if d.raises_standing == 1 and steal_by is not None and d.seat != steal_by:
            _mark(row, "p_3bet_steal", d.kind == paths.RAISE)

    _limp_answers(out, path, (sb_seat, bb_seat))

    # What the rungs were TO. Pure arithmetic over the trajectory: no new
    # gate, no new attribution, and the only family in the battery that is
    # an amount rather than a rate.
    if path.raisers:
        out[path.raisers[0]]["open_size"] = round(path.levels[0], 3)
    if len(path.raisers) > 1 and path.levels[0] > 0:
        row = out[path.raisers[1]]
        row["p_3bet_size"] = round(path.levels[1], 3)
        row["p_3bet_mult"] = round(path.levels[1] / path.levels[0], 3)

    if steal_by is None:
        return
    # Facing a steal: the blind was asked with the steal standing and nobody
    # else had come along. A cold caller in between makes it a multiway pot
    # rather than a blind defending its own blind, so the opportunity is
    # withheld rather than counted.
    for seat, key, from_seats in ((bb_seat, "fold_bb_steal", stealers),
                                  (sb_seat, "fold_sb_steal", {btn} | ({order[-4]} if len(order) >= 4 else set()))):
        if steal_by not in from_seats or steal_by == seat:
            continue
        d = _facing_steal(path, seat, steal_by)
        if d is not None:
            _mark(out[seat], key, d.kind == paths.FOLD)
    # Steal success: the stealer took it down there and then. Everyone else
    # folding is the only outcome that counts, which the replay knows exactly.
    _mark(out[steal_by], "steal_success", path.live == [steal_by])


def _limp_answers(out: dict[int, dict], path: paths.Path,
                  blinds: tuple[int, int]) -> None:
    """Limp-fold, limp-call and limp-raise: what a limper did when it got
    raised behind.

    A limp on its own says little -- most limps are never punished and the
    seat is never asked a second question. What separates a passive player
    from a trapper is the answer to the raise, and that answer is a decision
    the replay already walked: the seat's first turn was a CALL with no raise
    standing (which is what a limp IS, open-limp and over-limp alike), and a
    later turn of the same seat faced a raise.

    Fold, call and raise share `limp_fold_opp`: three answers to one question,
    summing to the opportunity. Only the FIRST such turn is scored, because a
    limper raised, calling, and then facing a 4bet has been asked twice and the
    second question is Fold to 3Bet's shape, not this one.

    The blinds are excluded, as they are from `isolate` and `over_limp`: their
    chips are posted rather than limped in, and a blind calling a raise out of
    dead money is `fold_pf_raise` and the defend pair.

    One undercount is inherited and not papered over: two stack falls by one
    seat between samples merge into a single level, so a limp that later
    called a raise can read as an open and vanish from this denominator. That
    is the same loss `_rfi` carries (`paths` docstring), and it biases toward
    too FEW opportunities rather than toward a wrong answer.
    """
    for seat in {d.seat for d in path.decisions}:
        if seat in blinds:
            continue
        mine = path.by_seat(seat)
        if not mine or mine[0].kind != paths.CALL:
            continue
        if mine[0].raises_standing != 0:
            continue                     # called a raise: not a limp
        later = next((d for d in mine[1:] if d.raises_standing >= 1), None)
        if later is None:
            continue                     # the limp was never raised
        row = out[seat]
        _mark(row, "limp_fold", later.kind == paths.FOLD)
        row["limp_call"] = int(later.kind == paths.CALL)
        row["limp_raise"] = int(later.kind == paths.RAISE)


def _in_position(order: list[int], seat: int, other: int) -> bool:
    """Will `seat` act after `other` once the flop comes down.

    Preflop order runs UTG first and the blinds last; postflop it is the same
    ring rotated so the small blind leads and the button closes. So the
    postflop seat of an order index is `(i + 2) % n`, and position is the
    comparison of two of those -- no geometry, no new read.
    """
    n = len(order)
    return ((order.index(seat) + 2) % n) > ((order.index(other) + 2) % n)


def _facing_steal(path: paths.Path, seat: int, steal_by: int):
    """This blind's turn against the steal, if it got one uncontested."""
    seen_steal = False
    for d in path.decisions:
        if d.seat == steal_by and d.kind == paths.RAISE:
            seen_steal = True
            continue
        if not seen_steal:
            continue
        if d.seat == seat:
            return d if d.raises_standing == 1 else None
        if d.kind in (paths.CALL, paths.RAISE):
            return None             # somebody else came in first
    return None


def _mark(row: dict, key: str, did: bool) -> None:
    """Score one opportunity, never unscoring one already seen.

    A seat can get two turns in a round, so `did` is an OR over them: a seat
    that calls an open and then 3bets when the action comes back around did
    3bet, and the earlier call must not overwrite it with a zero.
    """
    row[f"{key}_opp"] = 1
    row[key] = 1 if did or row.get(key) == 1 else 0


def _rfi(out, order, entered, opener, raises) -> None:
    """Raise first in: raised with nobody in the pot ahead of them.

    The opportunity is "unopened when it was my turn", and a seat ahead of
    the opener cannot have cold-called the open -- its first turn came before
    the open existed -- so any chips in front of it got there by limping. A
    limp opens nothing but it does close the first-in window, since a raise
    over limpers is not a raise first in, so the window ends at the first
    voluntary chip either way.

    KNOWN UNDERCOUNT, FIXED WHERE IT CAN BE AND MEASURED WHERE IT CANNOT
    --------------------------------------------------------------------
    Two hands the final amounts cannot tell apart:

        seat 3 limps, seat 6 raises to 10, seat 3 calls
        seat 3 opens to 3, seat 6 3bets to 10, seat 3 calls

    Both leave 3 and 6 on 10 and nothing on 3, so both read as ONE voluntary
    rung with two seats on it, and the limped reading is the one taken -- so
    an opener in that spot is scored 0 instead of 1.

    The fix is the REPLAY, not a gate here: the trajectory shows the open and
    the 3bet as two levels of one seat, so `_from_path` reads the two hands
    apart and this function never runs on them. Refusing the shape here
    instead was tried and is worse than the undercount: the same shape is
    every ordinary open-and-called hand, and refusing it leaves only the opens
    nobody called, which is not a sample of anything (the open rests on timing
    at 11 right in 13, and every seat-hand resting on it already carries
    `open_from_timing`). So this reading keeps its known undercount, bounded
    and counted, and the hands that matter move to the replay as they are
    re-parsed.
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


def _three_bet(out, order, entered, opener, three, raises,
               pos=None) -> None:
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
        # Who opened, as a position: the grouping PT4 calls 3Bet VS Position.
        # It costs nothing -- the opener is already named here, and naming it
        # is what the opportunity above rests on.
        out[seat]["p_3bet_vs"] = (pos or {}).get(opener)
        if seat == three:
            break               # behind the 3bet, the next raise is a 4bet
