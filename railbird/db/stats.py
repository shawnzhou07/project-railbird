"""One row of stat flags per player per hand -- PT3's flag model.

See docs/stats.md. The shape is PokerTracker 3's: every statistic is a pure
aggregate over flags computed ONCE per hand per player at load time, never a
query over raw actions. Two reasons, both load-bearing here:

* **Opportunity flags keep the denominator honest.** Every rate is `did /
  could have`, and `could have` is the half that is easy to get subtly wrong
  and impossible to reconstruct from a summary afterwards. Computing both in
  the same pass over the same hand is what stops them drifting apart.
* **It survives re-parsing**, which this project does constantly. A re-parse
  rebuilds these flags with no migration and every number moves with the CV.
  Stats written as SQL over raw `actions` would change silently with every CV
  change, with no way to see which change moved which number.

`None` is a THIRD value and stays one
-------------------------------------
PT3 has no notion of an unobservable hand, because a text hand history is
complete by construction. railbird's are not: a street can be occluded, a
plate unlit for reasons the pixels do not explain. Coercing that to 0 is the
exact bias CLAUDE.md warns about -- an unobserved 3-bet spot counted as "had
the chance and declined" is a different claim about the player. So every flag
is 1, 0 or None, and every aggregate must filter `IS NOT NULL` on BOTH
numerator and denominator and report what it dropped.

What is filled in, and what is deliberately left None
-----------------------------------------------------
Presence (`saw_*`) comes from tracker.py and needs no action order, which is
why it is available now while most of the battery is not. The action flags are
filled only where `actions` -- a LOWER BOUND on what happened, not a
transcript -- can support them:

    vpip, pfr          filled, and vpip is partly INFERRED; see _vpip
    limp               filled, from the TOTAL preflop commitment; see _limp
    fold_pf            filled from presence, like fold_[f/t/r]
    fold_pf_raise      filled for the two BLINDS only; see _fold_pf_raise
    fold_[f/t/r]       filled from presence, not from a seen fold; see _folds
    wtsd               filled; presence only
    cnt_*              filled, and a lower bound by construction
    rfi, 3bet, fold to 3bet
                       filled on the hands where the money reconciles and the
                       rung that names a raiser is unshared; see db/ladder.py
                       for what that costs and the bias it leaves behind
    4bet+, cbet, steal, donk, float, check-raise
                       NOT filled, and no column exists for them yet. All
                       need who acted in WHAT ORDER, or who was the previous
                       street's aggressor. A column of zeros would read as
                       "never did it" rather than "never watched".
    won_hand, won_sd, won_wsf, amount_won
                       filled where the hand's stacks conserve across the
                       boundary into the next hand: Gate C, from the money
                       rather than from a showdown detector. See
                       railbird/pots.py for what the attribution rests on and
                       the blind-phase margin it cannot see past.
    amount_blind, rake
                       columns exist, always None. The blind each seat posted
                       needs its position, so it is available on strictly
                       fewer hands than amount_won is and nothing asks for it
                       yet; the rake is not rendered anywhere on the felt.
"""

from __future__ import annotations

from .. import commitments
from .. import model as m
from . import ladder
from . import post

# PT3 pins the blinds so position compares across table sizes: everyone else
# is counted as seats off the button.
BB_POSITION = 8
SB_POSITION = 9

STREETS = {"preflop": "p", "flop": "f", "turn": "t", "river": "r"}
KINDS = ("bet", "raise", "call", "fold", "check")

# An all-in IS a bet or a raise, but which one it was is not recorded, so it
# cannot be added to either count without inventing the distinction. It is
# counted under its own name and left out of both.
VOLUNTARY = ("call", "bet", "raise", "allin")
AGGRESSIVE = ("bet", "raise", "allin")

COLUMNS = (
    "hand_id", "seat", "player_id",
    "position", "n_dealt", "n_board",
    "saw_flop", "saw_turn", "saw_river", "saw_showdown",
    "vpip", "vpip_opp", "vpip_inferred", "pfr", "pfr_opp", "pfr_from_money",
    "committed_pf",
    "limp", "limp_opp",
    "fold_pf", "fold_pf_opp",
    "fold_pf_raise", "fold_pf_raise_opp",
    *ladder.FLAGS,
    *post.FLAGS,
    "fold_flop", "fold_flop_opp",
    "fold_turn", "fold_turn_opp",
    "fold_river", "fold_river_opp",
    "wtsd", "wtsd_opp",
    *[f"cnt_{s}_{k}" for s in STREETS.values() for k in KINDS],
    "won_hand", "won_hand_opp",
    "won_sd", "won_sd_opp",
    "won_wsf", "won_wsf_opp",
    "amount_won", "amount_blind", "rake",
)


def ring(hand: m.Hand) -> list[int] | None:
    """The dealt seats, button first, clockwise -- or None if the button is
    not trustworthy. Every positional stat and every betting-order walk hangs
    off this one list.

    Seat indices are ring positions clockwise from the hero's bottom-centre
    chair (frame.assign_seat_indices), and action also proceeds clockwise, so
    the dealt seats sorted ascending from the button ARE the order of action.
    No modular arithmetic on max_seats is needed or wanted: an empty chair is
    not a position, so the ring is the DEALT seats -- at a 9-max table with
    three sitting out the cutoff is not seat `button - 1` (docs/stats.md 4).

    Returns None unless the button is known AND is itself one of the dealt
    seats. A wrong button shifts every position in the hand by
    one, which moves hands between position buckets rather than blurring
    them, so a button that cannot be trusted yields no positions at all.

    That rate is now measured, and it is high. The button advances exactly one
    occupied seat per hand, so consecutive hands at one table audit each other
    with no ground truth needed: across two videos, 66 of 92 adjacent pairs
    step by exactly one, 15 do not move at all -- which no two real
    consecutive hands do -- and 11 jump further. tracker._audit_buttons flags
    the hand its neighbours contradict and this refuses to position it.
    """
    dealt = sorted(s.seat for s in hand.seats if s.dealt_in is True)
    if hand.button_seat is None or hand.button_seat not in dealt:
        return None
    # The neighbouring hands say this button is in the wrong chair; see
    # tracker._audit_buttons. It cannot say WHICH of the two is wrong, so
    # neither is positioned.
    if any(o.breaks == "position" for o in hand.occlusions):
        return None
    # Heads-up collapses the blinds onto the button and PT3's numbering for it
    # is not something to guess at. The corpus is 9-max; leave it unknown.
    if len(dealt) < 3:
        return None
    # A dealt ring bigger than the table has chairs is a seat-geometry misread,
    # not a big game: 16 hands in this corpus came back with 13 and 14 players
    # dealt at a nine-seat table. Positions off such a ring are meaningless,
    # and the encoding makes them actively dangerous -- PT3 pins the blinds at
    # 8 and 9, so a ring of 11 or more produces a non-blind seat numbered 8
    # that is indistinguishable from the big blind.
    if hand.max_seats and len(dealt) > hand.max_seats:
        return None
    # Backstop for a table whose chair count never read. The largest non-blind
    # position a ring of n produces is n - 3, so it collides with the big
    # blind's pinned 8 only from eleven dealt up. This said `> BB_POSITION`
    # and refused every FULL RING -- 62 of 108 hands on two videos, all of
    # them nine dealt at nine-max tables, which is the single commonest hand
    # there is. Nine dealt tops out at the cutoff+3 = 6.
    if len(dealt) > BB_POSITION + 2:
        return None
    b = dealt.index(hand.button_seat)
    return dealt[b:] + dealt[:b]        # button first, then clockwise


def action_order(hand: m.Hand) -> list[int] | None:
    """The seats in the order they act PREFLOP, or None where `ring` refuses.

    The lap starts under the gun -- the seat after the big blind -- and ends
    with the blinds, who act last on the first lap because their money is
    already up: UTG ... CO, BTN, SB, BB. Three-handed that degenerates to
    BTN, SB, BB, which is right: the button is under the gun.

    Only the FIRST lap. A seat's later turns are a rotation of this list
    starting after whoever raised, which is what db/ladder.py walks.
    """
    r = ring(hand)
    return None if r is None else r[3:] + r[:3]


def positions(hand: m.Hand) -> dict[int, int | None]:
    """Seats off the button per seat, blinds pinned to 8 and 9.

    See `ring` for which hands get a position at all and why a doubtful
    button yields none rather than a guess.
    """
    out: dict[int, int | None] = {s.seat: None for s in hand.seats}
    r = ring(hand)
    if r is None:
        return out
    ring_ = r
    n = len(ring_)
    for i, seat in enumerate(ring_):
        if i == 0:
            out[seat] = 0               # button
        elif i == 1:
            out[seat] = SB_POSITION
        elif i == 2:
            out[seat] = BB_POSITION
        else:
            out[seat] = n - i           # ...cutoff is 1, one before the button
    return out


# The stack channel measures each seat's preflop commitment as a FALL in its
# stack over the preflop span, and the blinds are already posted in the first
# frame of that span: `commitments.reconstruct` carries sb + bb + every ante
# as `dead` and reconciles `dead + sum(amounts)` against the pot caption,
# which only adds up if a blind's own posted money is outside its `amount`.
# (Verified by arithmetic, not by eye: see test_commitments' 9.3 BB hand --
# dead 3.3 plus an open to 3 and a call of 3.)
#
# So an `amount` is a TOTAL commitment for everyone except the two blinds,
# whose total is one blind higher. That matters more than it sounds: a big
# blind calling an open to 3 shows an amount of 2, which sits on a rung of
# its own, and a rung of its own is what the PFR rule reads as a raise. Every
# flag below therefore works in TOTAL commitments, which need the blinds
# located, which needs the position -- so they are all silent on a hand whose
# button was not corroborated, the same hands `positions` already refuses.
BLINDS = (BB_POSITION, SB_POSITION)


def _posted(hand: m.Hand, position: int | None) -> float | None:
    """What this seat put in before the deal, in big blinds."""
    if position is None:
        return None
    if position == BB_POSITION:
        return 1.0
    if position == SB_POSITION:
        if not hand.table or not hand.table.bb:
            return None
        return hand.table.sb / hand.table.bb
    return 0.0


def _ladder(hand: m.Hand, pos: dict[int, int | None]) -> dict | None:
    """Total preflop commitment per dealt seat, and the top rung, or None.

    None unless the commitments reconciled with the pot AND the positions are
    known, because either one missing makes the levels unreadable rather than
    merely noisy: an unreconciled hand has one wrong amount and no way to say
    which, and an unknown blind is a seat whose total is understated by a
    blind, which moves it to a rung of its own.
    """
    c = hand.commitments
    if c is None or not c.trusted:
        return None
    totals: dict[int, float] = {}
    for s in hand.seats:
        if s.dealt_in is not True:
            continue
        posted = _posted(hand, pos.get(s.seat))
        if posted is None:
            return None
        totals[s.seat] = (c.amount(s.seat) or 0.0) + posted
    if not totals:
        return None
    top = max(totals.values())
    return {
        "totals": totals,
        "top": top,
        # A top rung at the big blind is a limped or walked pot: nobody raised.
        "raised": top > 1.0 + commitments.RUNG_TOL,
    }


def _alone(totals: dict[int, float], level: float) -> bool:
    return sum(1 for t in totals.values()
               if abs(t - level) <= commitments.RUNG_TOL) == 1


def _limp(lad: dict | None, seat: int, position: int | None) -> tuple[int | None, int | None]:
    """(limp, opportunity): entered the pot for exactly one big blind.

    A voluntary call of the big blind and nothing more. It needs no action
    order and no attribution: the minimum opening raise is two big blinds, so
    a non-blind whose whole preflop commitment is one big blind called it.
    Nor does it need the pot to have stayed unraised -- a limper who later
    folds to a raise still limped, and their total is still one big blind,
    which is why the denominator is every non-blind seat dealt in rather than
    only the hands nobody raised. Conditioning on what happened AFTER them
    would be a denominator chosen by the future.

    The two blinds have no limp: posting is not voluntary and completing from
    the small blind is a different decision with a different price.
    """
    if lad is None or position is None or position in BLINDS:
        return None, None
    total = lad["totals"].get(seat)
    if total is None:
        return None, None
    return int(abs(total - 1.0) <= commitments.RUNG_TOL), 1


def _fold_pf_raise(lad: dict | None, seat: int,
                   position: int | None) -> tuple[int | None, int | None]:
    """(folded, opportunity): a blind that did not match a preflop raise.

    Restricted to the two blinds on purpose. Whether a seat FACED a raise is
    an order question everywhere else -- a seat with nothing in may have
    folded before the raise was made -- but the blinds act after every other
    seat in the first betting round, so a voluntary rung above the big blind
    existed by the time they were asked, with one exception: the blind that
    put that rung up itself. That exception is excluded below, and it uses the
    one attribution rule this project trusts (`db/stats._pfr`): a seat ALONE
    on a rung cannot have been matching it.

    The fold is read off the money rather than off presence -- a seat whose
    total is short of the top rung did not continue -- so it is available on
    hands that ended before a flop, which the presence-derived folds are not.
    Like them it cannot tell a fold from a disconnect, and it also cannot tell
    one from an all-in for less than the standing bet, which is rare at these
    stakes and is counted as a fold.
    """
    if lad is None or position is None or position not in BLINDS:
        return None, None
    total = lad["totals"].get(seat)
    if total is None or not lad["raised"]:
        return None, None
    # This blind made the only raise in the hand, so it never faced one.
    if (abs(total - lad["top"]) <= commitments.RUNG_TOL
            and _alone(lad["totals"], total)
            and _voluntary_rungs(lad) == 1):
        return None, None
    return int(total < lad["top"] - commitments.RUNG_TOL), 1


def _voluntary_rungs(lad: dict) -> int:
    """How many distinct commitment levels sit above the big blind."""
    levels = commitments.rungs(sorted(lad["totals"].values()))
    return sum(1 for lv in levels if lv[0] > 1.0 + commitments.RUNG_TOL)


def _counts(hand: m.Hand, seat: int) -> dict[str, int]:
    """How many of each action kind this seat was SEEN taking, per street.

    A lower bound, always. The chip label a bet is read from is unreadable on
    roughly 60% of lit seat-frames, and checks leave no label at all, so these
    counts are "caught doing" and not "did". That is why no aggression ratio
    is computed from them here: the under-detection is not uniform across
    kinds -- checks fare worst -- so a ratio over them is biased, not merely
    noisy.
    """
    out = {f"cnt_{p}_{k}": 0 for p in STREETS.values() for k in KINDS}
    for a in hand.actions:
        if a.seat != seat:
            continue
        p = STREETS.get(a.street)
        if p is None or a.kind not in KINDS:
            continue
        out[f"cnt_{p}_{a.kind}"] += 1
    return out


def _acted(hand: m.Hand, seat: int, street: str, kinds: tuple[str, ...]) -> bool:
    return any(a.seat == seat and a.street == street and a.kind in kinds
               for a in hand.actions)


def _vpip(hand: m.Hand, s: m.Seat, position: int | None) -> tuple[int, int]:
    """(vpip, inferred) for a seat known to be dealt in.

    Two sources, and the second is a rule of poker rather than a heuristic:

    1. A voluntary preflop action was recorded. Direct, and a lower bound --
       measured on this corpus, 43% of seat-hands with a flop action have no
       voluntary preflop action recorded at all.
    2. The seat held cards when the flop came down. Nobody sees a flop without
       matching the bet, with exactly one exception: the big blind, who checks
       in an unraised pot and has paid nothing voluntarily. So saw_flop with a
       known position other than the big blind IS money in by choice, whatever
       the CV caught.

    Rule 2 is reported separately (`vpip_inferred`) rather than folded in
    silently, because it is a different kind of evidence from a read action
    and a reader should be able to see how much of the number rests on it.
    It needs position, so it only fires on hands with a trustworthy button.
    """
    if _acted(hand, s.seat, "preflop", VOLUNTARY):
        return 1, 0
    if s.saw_flop is True and position is not None and position != BB_POSITION:
        return 1, 1
    return 0, 0


def _pfr(hand: m.Hand, seat: int, lad: dict | None,
         path=None) -> tuple[int, int]:
    """(pfr, from_money) for a seat known to be dealt in.

    PFR used to rest entirely on reading a raise off the felt, with no rule of
    poker behind it the way VPIP has the flop rule -- so every raise the badge
    detector missed was simply gone, and the bet label is unreadable on
    roughly 60% of lit seat-frames.

    The commitment channel supplies the missing rule, and it is about company
    rather than timing:

        a seat ALONE on a voluntary rung above the big blind raised

    because a caller always has company -- the seat it called sits on the same
    rung. An unshared rung therefore cannot be a call. The converse is NOT
    available: a seat sharing a rung may be the raiser or a caller, and timing
    cannot separate them (attribution per rung measured 44-65% against the
    badge channel, which is not good enough to use). So this only ever ADDS a
    raise and never denies one, which makes PFR a better lower bound rather
    than a different number.

    MEASURED, three videos, over hands whose commitments reconcile with the
    pot: the rule finds 85 raises, of which the badge channel had already seen
    57 and MISSED 28. So badges were catching 67% of the recoverable raises
    and PFR rises by 49% where this applies.

    Only consulted on a hand whose commitments reconciled against an
    independently-read pot caption; `from_money` is reported separately for
    the same reason `vpip_inferred` is, so a reader can see how much of the
    number rests on arithmetic rather than on a witnessed action.

    One known exception is left in rather than papered over: an all-in for
    LESS than the standing bet sits alone on its own rung without being a
    raise. It is rare at these stakes and it is counted.

    CHANGED AGAIN 2026-12-10: the betting-round replay (db/paths.py) is
    consulted first and supersedes the rung rule wherever it speaks, because
    it names the raiser of every rung from the turn order rather than naming
    only the one rung whose occupant cannot have been calling. The rung rule
    stays for the hands with no trajectory to replay.

    CHANGED 2026-12-10, twice. The rule is now "alone on the TOP rung": a
    seat alone BELOW it is as likely a caller the next raise left behind as a
    raiser, because a rung whose raiser moved up off it does not survive into
    the final totals at all. Found by db/ladder.py, which needed the same
    attribution and could only make it sound at the top.

    And the rung is now read off the TOTAL commitment (see
    `_ladder`) where it used to be read off the stack FALL, and the two differ
    by one blind for the two blind seats. A big blind calling an open to 3
    falls 2, which was alone on a rung of its own and so was counted here as a
    raise -- a false positive, in the commonest preflop spot there is. The
    cost of the repair is coverage: totals need the blinds located, which
    needs the position, so the rule now goes quiet on a hand whose button its
    neighbours did not corroborate. Accuracy over coverage, as `positions`
    already chooses.
    """
    if _acted(hand, seat, "preflop", AGGRESSIVE):
        return 1, 0
    # The replay names the raiser of EVERY rung, not just the top one, so it
    # settles the case the rung rule below has to decline: an opener that got
    # 3bet and called shares the top rung with the 3bettor, and used to score
    # 0 here while scoring RFI 1 two columns over. A seat credited with a
    # 3bet and not with a raise was the same contradiction.
    if path is not None and seat in path.raisers:
        return 1, 1
    if lad is None:
        return 0, 0
    total = lad["totals"].get(seat)
    if total is None or total <= 1.0 + commitments.RUNG_TOL:
        return 0, 0
    # Only the TOP rung can name its raiser. A commitment is a seat's FINAL
    # preflop total, so a rung whose raiser moved up off it is gone from the
    # totals altogether -- open to 3, get 3bet to 10, call, and the 3 never
    # existed. What is left alone BELOW the top is therefore just as likely a
    # caller the raise left behind: the seat that called the open to 3 and
    # folded to the 3bet sits alone on 3 without having raised anything.
    # Nobody matched the top rung, so nobody called it, so whoever is alone
    # on it raised it -- and that is the only rung where the argument holds.
    if total < lad["top"] - commitments.RUNG_TOL:
        return 0, 0
    return (1, 1) if _alone(lad["totals"], total) else (0, 0)


def _committed(hand: m.Hand, seat: int) -> float | None:
    """What this seat put in preflop, in big blinds, or None.

    None whenever the hand's commitments did not reconcile with the pot: a
    summed check cannot say WHICH seat is wrong, so a number from a hand that
    failed it is not attributable to anyone.
    """
    c = hand.commitments
    if c is None or not c.trusted:
        return None
    return c.amount(seat) or 0.0


def _won(hand: m.Hand, s: m.Seat) -> dict[str, int | float | None]:
    """Did this seat win the pot, and what did the hand pay it.

    All four numbers come off one quantity -- the change in this seat's
    opening stack between this hand and the next one at the table -- and all
    four are None unless the whole hand's nets conserved against the pot
    caption (railbird/pots.py). A hand that failed that check has one wrong
    stack read and no way to say which seat it belongs to, so nobody in it is
    scored, exactly as `_committed` declines an unreconciled commitment.

    `won_hand` is the sign of the net rather than a detected showdown, and
    the margin it must clear is a whole big blind (see pots.margin), so a
    walked blind or a pot smaller than the blind-phase ambiguity is refused
    for the whole hand rather than counted as a loss here.

    W$SD and W$WSF are the same flag against narrower denominators -- PT3's
    are "of the showdowns seen" and "of the flops seen" -- so they are None
    where the presence they condition on was not observed, never 0. A seat
    that reached neither has no opportunity for either, which is not the same
    as having lost one.
    """
    blank: dict[str, int | float | None] = {
        "won_hand": None, "won_hand_opp": None,
        "won_sd": None, "won_sd_opp": None,
        "won_wsf": None, "won_wsf_opp": None,
        "amount_won": None,
    }
    pr = hand.pot_result
    if pr is None or not pr.trusted:
        return blank
    net = pr.net(s.seat)
    if net is None:
        return blank
    won = int(s.seat in pr.winner_seats)
    return {
        "won_hand": won, "won_hand_opp": 1,
        "won_sd": won if s.saw_showdown else None,
        "won_sd_opp": 1 if s.saw_showdown else None,
        "won_wsf": won if s.saw_flop else None,
        "won_wsf_opp": 1 if s.saw_flop else None,
        "amount_won": net,
    }


def _folds(s: m.Seat, n_board: int) -> dict[str, int | None]:
    """Fold [F/T/R] from PRESENCE, which is not quite the same stat.

    "In on the flop, gone by the turn" is a fold in all but name -- it cannot
    distinguish a fold from a disconnect or a sit-out, and docs/stats.md
    requires it be labelled as derived from presence wherever it is shown.

    The opportunity is gated on the board actually REACHING the next street.
    Without that gate a hand that simply ended on the flop would score every
    remaining player as having folded it, which is the whole field.
    """
    out: dict[str, int | None] = {}
    for name, here, nxt, reached in (("flop", s.saw_flop, s.saw_turn, 4),
                                     ("turn", s.saw_turn, s.saw_river, 5),
                                     ("river", s.saw_river, s.saw_showdown, 5)):
        # The river's "next street" is the showdown, which the river board
        # already reached; the other two need one more card than they show.
        if n_board < reached or here is None or nxt is None:
            out[name], out[f"{name}_opp"] = None, None
        else:
            out[name] = int(bool(here) and not nxt)
            out[f"{name}_opp"] = int(bool(here))
    return out


def _fold_pf(s: m.Seat, n_board: int) -> dict[str, int | None]:
    """Folded preflop, from PRESENCE -- dealt a hand, gone before the flop.

    The same shape as `_folds` and with the same caveat: it cannot tell a fold
    from a disconnect or a sit-out, and the opportunity is gated on the board
    actually reaching a flop, without which every player in a hand that ended
    preflop would score as having folded it.

    It is not the complement of VPIP and is worth having beside it. A big
    blind who checks a limped pot has VPIP 0 and folded nothing, VPIP counts a
    raise that the badge channel missed as 0 where this counts the flop it
    reached, and this is unavailable on the hands VPIP is most sure of -- the
    ones that ended preflop. Two different witnesses to the same question.
    """
    if n_board < 3 or s.saw_flop is None:
        return {"fold_pf": None, "fold_pf_opp": None}
    return {"fold_pf": int(not s.saw_flop), "fold_pf_opp": 1}


def rows(hand: m.Hand) -> list[dict]:
    """One flag row per seat in one hand. Pure; no database involved."""
    pos = positions(hand)
    lad = _ladder(hand, pos)
    order = action_order(hand)
    lflags = ladder.flags(hand, order, lad, pos)
    # The preflop round, replayed once and used twice: the preflop battery
    # reads its rungs and the postflop one needs its last raiser, who is the
    # aggressor the flop inherits.
    ppath = ladder.replay(hand, order, lad)
    pflags = post.flags(hand, ring(hand), ppath)
    n_dealt = sum(1 for s in hand.seats if s.dealt_in is True)
    n_board = len(hand.board)
    out = []
    for s in hand.seats:
        p = pos.get(s.seat)
        dealt = s.dealt_in is True
        folds = _folds(s, n_board)
        vpip, inferred = _vpip(hand, s, p) if dealt else (None, None)
        pfr, from_money = (_pfr(hand, s.seat, lad, ppath) if dealt
                           else (None, None))
        limp, limp_opp = _limp(lad, s.seat, p) if dealt else (None, None)
        fold_raise, fold_raise_opp = (
            _fold_pf_raise(lad, s.seat, p) if dealt else (None, None))
        r = {
            "hand_id": hand.hand_id, "seat": s.seat, "player_id": s.player_id,
            "position": p,
            "n_dealt": n_dealt or None,
            "n_board": n_board,
            "saw_flop": _b(s.saw_flop), "saw_turn": _b(s.saw_turn),
            "saw_river": _b(s.saw_river), "saw_showdown": _b(s.saw_showdown),
            # Denominator is every hand DEALT, not every opportunity -- PT3's
            # VPIP and PFR are per hand. A seat waiting for the blinds was
            # never asked to act, so it is None rather than 0.
            "vpip": vpip, "vpip_opp": 1 if dealt else None,
            "vpip_inferred": inferred,
            "pfr": pfr, "pfr_opp": 1 if dealt else None,
            "pfr_from_money": from_money,
            # What this seat actually put in preflop, in big blinds, from the
            # stack channel and only where the pot agreed. A quantity rather
            # than a flag, and the only per-player number here that was
            # checked against an independent reading.
            "committed_pf": _committed(hand, s.seat) if dealt else None,
            # Entered for exactly one big blind. Needs no order and no
            # attribution -- the minimum open is two.
            "limp": limp, "limp_opp": limp_opp,
            # A blind that did not match a raise it is known to have faced.
            "fold_pf_raise": fold_raise,
            "fold_pf_raise_opp": fold_raise_opp,
            "fold_flop": folds["flop"], "fold_flop_opp": folds["flop_opp"],
            "fold_turn": folds["turn"], "fold_turn_opp": folds["turn_opp"],
            "fold_river": folds["river"], "fold_river_opp": folds["river_opp"],
            # WTSD is showdowns over FLOPS SEEN, not over hands dealt.
            "wtsd": _b(s.saw_showdown),
            "wtsd_opp": _b(s.saw_flop),
            # Gate C, from the stacks at the next hand's deal rather than
            # from a showdown detector: see _won and railbird/pots.py. The
            # blind each seat posted needs its position and nothing asks for
            # it yet; the rake is nowhere on the felt.
            "amount_blind": None, "rake": None,
        }
        r.update(_won(hand, s) if dealt
                 else {k: None for k in ("won_hand", "won_hand_opp", "won_sd",
                                         "won_sd_opp", "won_wsf", "won_wsf_opp",
                                         "amount_won")})
        r.update(_fold_pf(s, n_board))
        r.update(_counts(hand, s.seat))
        # Preflop ladder flags: RFI, 3bet and fold to 3bet, read off the money
        # channel and the rules of betting order. db/ladder.py says what each
        # one rests on; a seat never dealt in carries none of them.
        r.update(lflags[s.seat] if dealt else {k: None for k in ladder.FLAGS})
        # Postflop: continuation bets, folds to them and donk bets, off the
        # per-street money channel. db/post.py says what each rests on.
        r.update(pflags[s.seat] if dealt else {k: None for k in post.FLAGS})
        out.append(r)
    return out


def _b(v: bool | None) -> int | None:
    return None if v is None else int(v)
