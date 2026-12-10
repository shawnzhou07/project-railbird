"""Pot shape: one row per HAND, and the only stats here that need no player.

Everything in `db/stats.py` is a judgement about a person, so it needs the
seat named, which needs identity resolution, which rests on OCR of 30px text.
Pot shape asks a different kind of question -- what sort of pot was this, how
big did it get, how often did a flop come down -- and the answers are
properties of the HAND. So they need no `player_id`, no registry and no
attribution of a raise to anybody (docs/stats.md 11.2, item 1).

Two tiers of coverage, and the split is the point
-------------------------------------------------
**Board and presence** (`reached_flop`, `reached_showdown`, `n_flop`,
`n_showdown`) come from the board length and the same per-seat presence that
`saw_flop` already uses. Nothing gates them: every clean hand gets them, which
makes them the widest-coverage statistics in the project.

**The shape itself** (`shape`, `raises`, `n_limpers`) comes from the preflop
commitment ladder, and it inherits that channel's two gates -- the stacks must
have reconciled with the pot caption, and the button must have been
corroborated. The button is needed for a reason worth stating, because
docs/stats.md 11.2 said this tier needed no button and that was written before
the blind offset was found: the stack channel measures a commitment as a FALL,
and the blinds are already posted when the preflop span opens, so a big blind
that called an open to 3 falls only 2 and sits on a rung of its own. Counting
rungs off falls therefore reports a 3bet pot every time a blind called an open,
which is the commonest hand there is. Rungs are counted off TOTAL commitments
instead (`db/stats._ladder`), and totals need the blinds located, which needs
the position.

A hand with no shape carries the REASON it has none (`unshaped_reason`) rather
than being dropped, so the share of hands each gate costs is a number on the
page instead of a silence. Same discipline as the `None` third value in
`db/stats.py`: an unreadable hand and an absent one mean different things.

What is deliberately not here
-----------------------------
Who raised. Nothing in this module names a seat, which is exactly why it is
available on hands the rest of the battery refuses. `db/ladder.py` is where
attribution is attempted, and it is far narrower.
"""

from __future__ import annotations

from .. import commitments
from .. import model as m
from . import stats as stats_mod

# The shapes, in the order a reader thinks about them. The keys are stored in
# `hand_shape.shape`; the labels and the order live in db/battery.py.
WALK = "walk"
LIMPED = "limped"
SINGLE_RAISED = "single_raised"
THREE_BET = "three_bet"
FOUR_BET_PLUS = "four_bet_plus"

SHAPES = (WALK, LIMPED, SINGLE_RAISED, THREE_BET, FOUR_BET_PLUS)

# Why a hand has no shape. These are the gates of the money channel, named
# apart so the page can say which one is costing what.
NO_COMMITMENTS = "the stack channel could not run on this hand"
POT_DISAGREED = "the per-seat commitments did not reconcile with the pot caption"
NO_BUTTON = "the button was not corroborated, so the blinds could not be located"

COLUMNS = (
    "hand_id", "n_dealt", "n_board",
    "reached_flop", "reached_turn", "reached_river", "reached_showdown",
    "n_flop", "n_showdown",
    "shape", "raises", "n_limpers", "unshaped_reason",
    "pot_bb",
)


def _presence(hand: m.Hand, attr: str) -> int | None:
    """How many seats held cards on that street, or None if any is unknown.

    A count with one seat missing is not a smaller count, it is a wrong one --
    "three-way flop" and "three that we could see" are different claims -- so
    an unjudged plate on a dealt seat voids the count for the whole hand.
    """
    n = 0
    for s in hand.seats:
        if s.dealt_in is not True:
            continue
        v = getattr(s, attr)
        if v is None:
            return None
        n += int(bool(v))
    return n


def _showdown(hand: m.Hand, n_board: int) -> int | None:
    """Did this hand reach a showdown: river out, and two seats still in.

    A hand that never reached the river is a 0 and not an unknown, however
    unreadable its plates were -- the board is the witness, and no showdown
    happens without a river. Only once the river IS out does the answer rest
    on presence, and then an unjudged plate makes it unknown rather than 0.
    """
    if n_board < 5:
        return 0
    n = _presence(hand, "saw_showdown")
    return None if n is None else int(n >= 2)


def _shape(hand: m.Hand) -> dict:
    """The preflop shape of this pot, or the reason it has none.

    Rungs are counted off TOTAL commitments, which is what `db/stats._ladder`
    builds and why this needs the button -- see the module docstring.
    """
    c = hand.commitments
    if c is None:
        return {"shape": None, "raises": None, "n_limpers": None,
                "unshaped_reason": NO_COMMITMENTS}
    if not c.trusted:
        return {"shape": None, "raises": None, "n_limpers": None,
                "unshaped_reason": POT_DISAGREED}
    pos = stats_mod.positions(hand)
    lad = stats_mod._ladder(hand, pos)
    if lad is None:
        return {"shape": None, "raises": None, "n_limpers": None,
                "unshaped_reason": NO_BUTTON}

    raises = stats_mod._voluntary_rungs(lad)
    # A limp is a non-blind seat whose whole preflop total is one big blind:
    # the smallest legal open is two, so it called. Same rule as
    # `db/stats._limp`, counted here over the hand rather than per seat.
    limpers = sum(
        1 for seat, total in lad["totals"].items()
        if pos.get(seat) not in stats_mod.BLINDS
        and abs(total - 1.0) <= commitments.RUNG_TOL)

    if raises >= 3:
        shape = FOUR_BET_PLUS
    elif raises == 2:
        shape = THREE_BET
    elif raises == 1:
        shape = SINGLE_RAISED
    else:
        # Nobody raised. A limped pot and a walk are both unraised and are not
        # the same hand: one had company, the other is the big blind being
        # handed the blinds.
        shape = LIMPED if limpers else WALK
    return {"shape": shape, "raises": raises, "n_limpers": limpers,
            "unshaped_reason": None}


def row(hand: m.Hand) -> dict:
    """One `hand_shape` row. Pure; no database involved."""
    n_board = len(hand.board)
    out = {
        "hand_id": hand.hand_id,
        "n_dealt": sum(1 for s in hand.seats if s.dealt_in is True) or None,
        "n_board": n_board,
        # Off the BOARD, which is read from the felt and carried forward as
        # the fullest reading in the hand (tracker.py): a street that came
        # down is a card that is there, not an action anybody had to witness.
        "reached_flop": int(n_board >= 3),
        "reached_turn": int(n_board >= 4),
        "reached_river": int(n_board >= 5),
        # A showdown is the river having come down AND two seats still holding
        # cards at the end -- one seat left is a river bet that took the pot,
        # which is not a showdown. The first half is the board and is certain;
        # the second is presence and can be unknown, in which case so is this.
        "reached_showdown": _showdown(hand, n_board),
        "n_flop": _presence(hand, "saw_flop") if n_board >= 3 else None,
        "n_showdown": _presence(hand, "saw_showdown") if n_board >= 5 else None,
        # The largest pot caption read during the hand, in big blinds
        # (frame.plan_pot reads GG's own "Total Pot" and divides by the big
        # blind). It is one OCR read of one pill, not a reconciled number, and
        # the page says so.
        "pot_bb": hand.pot,
    }
    out.update(_shape(hand))
    return out
