"""Postflop flags: continuation bets, folds to them, and donk bets.

The ~40 stats battery.py listed as blocked on AGGRESSOR were all waiting on
the same two missing things, and neither was a detector:

  * **per-street money.** `commitments` ran on the preflop span only, for no
    reason but scope. The board length gives the street boundaries, so the
    same arithmetic runs on the flop, turn and river
    (`commitments.reconstruct_streets`), and postflop it is simpler rather
    than harder: a street opens with nobody owing anything, so a stack fall IS
    a commitment and no blind has to be located first.
  * **who was the previous street's aggressor.** That is the last raiser of
    the previous street's replay, and the preflop one is already computed for
    the preflop battery (`db/ladder.replay`).

Put together, each street is a betting round replayed exactly as preflop is
(`db/paths.py`), with the standing bet opening at zero instead of at one big
blind -- so a BET is a raise over nothing and a CHECK is a seat with no level
left and nothing owed. `raises_standing` then answers the postflop questions
the same way it answers the preflop ones: 0 means nobody has bet yet, 1 means
facing a bet.

The three shipped here are the ones whose definition needs only the aggressor
and the order:

    CBet          the previous street's aggressor bets this street first
    Fold to CBet  a seat folding to that bet, and Call / Raise beside it --
                  the three answers to one question, sharing its denominator
    Donk          the first seat to act bets into the aggressor instead

Deliberately not here yet: raise-cbet, check-raise, float, and the aggression
ratios. Each one needs a CHECK to be positively observed rather than inferred
from "no money and nothing owed", and a seat that was simply never read looks
identical to one that checked. The replay's self-check catches that when the
money disagrees and cannot when the money agrees, so those stay blocked.

THE CARRY RULE, stated because it is a choice
---------------------------------------------
A street where nobody bets leaves the aggressor where it was: if the flop is
checked through, the preflop raiser is still the aggressor on the turn. That
is the usual tracker convention and it is what makes "CBet Turn" mean what
players mean by it. The alternative -- no aggressor after a checked street --
would delete the stat on exactly the hands it is most asked about.

NOT MEASURED ON FOOTAGE. Same caveat as db/paths.py: there is no corpus in
this container, so the coverage these flags reach is unknown. What is known
is the gate: a street is read only where its commitments reconciled against
the DIFFERENCE of two pot captions, which is a narrower check than the
preflop one and may well be met less often.
"""

from __future__ import annotations

from .. import model as m
from . import paths

# Street -> the suffix its columns carry, matching `stats.STREETS`.
LETTERS = {"flop": "f", "turn": "t", "river": "r"}
SAW = {"flop": "saw_flop", "turn": "saw_turn", "river": "saw_river"}

FLAGS = tuple(
    f"{name}_{letter}{suffix}"
    for letter in LETTERS.values()
    for name, suffix in (("cbet", ""), ("cbet", "_opp"),
                         ("fold_cbet", ""), ("fold_cbet", "_opp"),
                         ("call_cbet", ""), ("raise_cbet", ""),
                         ("donk", ""), ("donk", "_opp"))
) + tuple(f"path_{letter}_{k}" for letter in LETTERS.values()
          for k in ("read", "void"))


def _blank(hand: m.Hand) -> dict[int, dict]:
    return {s.seat: {k: None for k in FLAGS} for s in hand.seats}


def flags(hand: m.Hand, ring: list[int] | None,
          preflop: paths.Path | None) -> dict[int, dict]:
    """Postflop flags per seat. Pure; every value is 1, 0 or None.

    `ring` is the dealt seats button-first (`db/stats.ring`) and `preflop` the
    replayed preflop round, which names the aggressor the flop inherits.

    None everywhere unless the button is corroborated -- a replay is a walk
    over the betting order and postflop that order is the ring starting at the
    small blind. The preflop path is needed too: with no named preflop
    aggressor there is no such thing as a continuation bet, so the flop's
    flags are withheld rather than scored against a guess.
    """
    out = _blank(hand)
    if ring is None or len(ring) < 2:
        return out
    aggressor = preflop.raisers[-1] if (preflop and preflop.raisers) else None
    # Small blind first, button last -- the postflop order is the ring rotated
    # by one, which is the whole difference from the preflop lap.
    base = ring[1:] + ring[:1]

    for street in ("flop", "turn", "river"):
        c = _street(hand, street)
        if c is None or not c.trusted:
            continue
        live = [s for s in base if _saw(hand, s, street) is True]
        if len(live) < 2:
            continue
        letter = LETTERS[street]
        totals = {s: 0.0 for s in live}
        levels: dict[int, list[tuple[float, int]]] = {s: [] for s in live}
        for sc in c.seats:
            if sc.seat not in totals:
                # Money from a seat the presence flags say was gone. One of
                # the two reads is wrong and there is no way to say which, so
                # the street is not read at all.
                totals = {}
                break
            totals[sc.seat] = sc.amount
            levels[sc.seat] = [(st.amount, st.frame) for st in sc.steps]
        if not totals:
            continue
        path = paths.read(live, {s: 0.0 for s in live}, totals, levels)
        if path is None:
            for seat in live:
                out[seat][f"path_{letter}_void"] = 1
            # The aggressor cannot be carried through a street that was not
            # read: whoever bet last on it is exactly what is unknown.
            aggressor = None
            continue
        for seat in live:
            out[seat][f"path_{letter}_read"] = 1
            out[seat][f"path_{letter}_void"] = 0
        _score(out, letter, live, path, aggressor)
        # Carry: the last raiser of this street, or the standing aggressor
        # where nobody bet. See the module docstring.
        if path.raisers:
            aggressor = path.raisers[-1]
    return out


def _street(hand: m.Hand, street: str):
    for c in hand.street_commitments:
        if c.street == street:
            return c
    return None


def _saw(hand: m.Hand, seat: int, street: str) -> bool | None:
    for s in hand.seats:
        if s.seat == seat:
            return getattr(s, SAW[street])
    return None


def _score(out: dict[int, dict], letter: str, live: list[int],
           path: paths.Path, aggressor: int | None) -> None:
    """The three flags, each one decision's shape.

    Nothing here is a heuristic. A continuation bet is the aggressor's first
    turn with nobody having bet; a fold to it is a turn facing that bet; a
    donk is the first seat to act betting into an aggressor that is still to
    come. The replay supplies all three and refuses the street rather than
    guessing at any of them.
    """
    first = path.decisions[0] if path.decisions else None
    bettor = path.raisers[0] if path.raisers else None

    for d in path.decisions:
        row = out[d.seat]
        if (aggressor is not None and d.seat == aggressor
                and d.turn == 0 and d.raises_standing == 0):
            _mark(row, f"cbet_{letter}", d.kind == paths.RAISE)
        # Facing the aggressor's bet, and only it: a fold to a donk bet or to
        # a raise of the cbet is a different question, and lumping them would
        # put three decisions in one denominator.
        if (d.raises_standing == 1 and bettor == aggressor
                and d.seat != aggressor):
            # Fold, call and raise share one denominator on purpose: they are
            # the three answers to the same question and they sum to the
            # opportunity, so a reader can see where the rest of the mass
            # went instead of being shown one share of it.
            _mark(row, f"fold_cbet_{letter}", d.kind == paths.FOLD)
            row[f"call_cbet_{letter}"] = int(
                d.kind == paths.CALL or row.get(f"call_cbet_{letter}") == 1)
            row[f"raise_cbet_{letter}"] = int(
                d.kind == paths.RAISE or row.get(f"raise_cbet_{letter}") == 1)
    # Donk: the FIRST seat to act, betting into an aggressor still to come.
    # Restricted to the first actor because that is what the stat names; a
    # later seat betting before the aggressor is a lead in a multiway pot and
    # is not counted here.
    if (first is not None and aggressor is not None
            and first.seat != aggressor and aggressor in live
            and first.raises_standing == 0):
        _mark(out[first.seat], f"donk_{letter}", first.kind == paths.RAISE)


def _mark(row: dict, key: str, did: bool) -> None:
    row[f"{key}_opp"] = 1
    row[key] = 1 if did or row.get(key) == 1 else 0
