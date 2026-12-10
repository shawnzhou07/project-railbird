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
    amount_won/blind/rake
                       columns exist, always None: there is no pot
                       attribution anywhere in this system (Gate C).
"""

from __future__ import annotations

from .. import commitments
from .. import model as m
from . import ladder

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
    *ladder.FLAGS,
    "fold_flop", "fold_flop_opp",
    "fold_turn", "fold_turn_opp",
    "fold_river", "fold_river_opp",
    "wtsd", "wtsd_opp",
    *[f"cnt_{s}_{k}" for s in STREETS.values() for k in KINDS],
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


def _pfr(hand: m.Hand, seat: int) -> tuple[int, int]:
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
    """
    if _acted(hand, seat, "preflop", AGGRESSIVE):
        return 1, 0
    c = hand.commitments
    if c is None or not c.trusted:
        return 0, 0
    mine = next((x for x in c.seats if x.seat == seat), None)
    if mine is None or mine.amount <= 1.0 + commitments.RUNG_TOL:
        return 0, 0
    alone = sum(1 for x in c.seats if x.rung == mine.rung) == 1
    return (1, 1) if alone else (0, 0)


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


def rows(hand: m.Hand) -> list[dict]:
    """One flag row per seat in one hand. Pure; no database involved."""
    pos = positions(hand)
    lad = ladder.flags(hand, action_order(hand))
    n_dealt = sum(1 for s in hand.seats if s.dealt_in is True)
    n_board = len(hand.board)
    out = []
    for s in hand.seats:
        p = pos.get(s.seat)
        dealt = s.dealt_in is True
        folds = _folds(s, n_board)
        vpip, inferred = _vpip(hand, s, p) if dealt else (None, None)
        pfr, from_money = _pfr(hand, s.seat) if dealt else (None, None)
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
            "fold_flop": folds["flop"], "fold_flop_opp": folds["flop_opp"],
            "fold_turn": folds["turn"], "fold_turn_opp": folds["turn_opp"],
            "fold_river": folds["river"], "fold_river_opp": folds["river_opp"],
            # WTSD is showdowns over FLOPS SEEN, not over hands dealt.
            "wtsd": _b(s.saw_showdown),
            "wtsd_opp": _b(s.saw_flop),
            # Gate C does not exist: there is no per-player amount won
            # anywhere in this system, and no detector for one. The columns
            # are here so the absence is visible in the schema rather than
            # being a thing nobody wrote down.
            "amount_won": None, "amount_blind": None, "rake": None,
        }
        r.update(_counts(hand, s.seat))
        # Preflop ladder flags: RFI, 3bet and fold to 3bet, read off the money
        # channel and the rules of betting order. db/ladder.py says what each
        # one rests on; a seat never dealt in carries none of them.
        r.update(lad[s.seat] if dealt else {k: None for k in ladder.FLAGS})
        out.append(r)
    return out


def _b(v: bool | None) -> int | None:
    return None if v is None else int(v)
