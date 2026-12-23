"""Postflop flags: continuation bets, folds to them, donks, check-raises, floats.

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

    Fold to Bet   the same three answers against ANY bettor, and Fold to
                  Raise beside them. Wider than the cbet family on two
                  counts: no preflop aggressor has to be named, so a street
                  can be scored on a hand whose preflop money never
                  reconciled. See `_any_bet`.

    Check-Raise   checked with nobody having bet, then faced a bet and
                  raised it -- fold and call on the same denominator
    Float T/R     called a bet last street, then bet this one after the seat
                  whose bet it called had already acted, and so had checked

The last two were on the blocked list for needing a CHECK to be positively
observed rather than inferred from "no money and nothing owed", since a seat
that was never read looks identical to one that checked. That reason does not
hold for them, and the argument is in `_check_raise`: the walk contains only
seats whose plate was SEEN holding cards on this street, the street is read
only where its money reconciled against two pot captions, and `_closes`
refuses any story leaving a live seat short of the final bet. Both stats
require a bet on the street by definition, so neither ever rests on the one
check that cannot be seen -- a check on a street NOBODY bet, where the final
level is zero and the self-check has nothing to bite on.

The aggression FREQUENCIES do rest on exactly that check, and stay blocked.
AF, (bets + raises) / calls, does not -- it is on the blocked list for a
different reason (COUNTS_BIAS) and is not touched here.

One false reading the self-check cannot see on its own, now closed: a seat
whose stack was never read has an empty trajectory, so facing a bet the
replay FOLDS it, and every chip is then accounted for. Presence is the
independent witness -- `_folded_a_survivor` refuses a street whose replay
folded a seat the NEXT street still shows holding cards.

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
                         ("donk", ""), ("donk", "_opp"),
                         ("fold_donk", ""), ("fold_donk", "_opp"),
                         ("call_donk", ""), ("raise_donk", ""),
                         ("checkraise", ""), ("checkraise", "_opp"),
                         ("fold_bet", ""), ("fold_bet", "_opp"),
                         ("call_bet", ""), ("raise_bet", ""),
                         ("fold_raise", ""), ("fold_raise", "_opp"),
                         ("fold_raise_cbet", ""), ("fold_raise_cbet", "_opp"),
                         ("fold_cr", ""), ("fold_cr", "_opp"),
                         ("call_cr", ""), ("raise_cr", ""),
                         ("bet", ""), ("bet", "_opp"))
) + tuple(f"af_{letter}_{k}" for letter in LETTERS.values()
          for k in ("agg", "call", "check", "fold")
) + tuple(f"bet_size_{letter}" for letter in LETTERS.values()
) + tuple(f"{name}_{letter}{suffix}" for letter in ("t", "r")
          for name in ("float", "probe", "dcbet", "barrel", "fold_float")
          for suffix in ("", "_opp")) + tuple(
    f"path_{letter}_{k}" for letter in LETTERS.values()
    for k in ("read", "void"))


# The ways a street is lost BEFORE the replay is even asked. Four of the five
# leave no mark on the record at all: `path_<letter>_void` is written only
# where `paths.read` was called and refused.
DROPS = ("no ring", "hand ended before this street",
         "street played, no money channel", "money refused",
         "fewer than two seats seen", "money from an absent seat")

# The one entry of DROPS that is not a defect: a hand that ended on the turn
# never had a river to lose.
NOT_A_LOSS = "hand ended before this street"


def _trace(trace: list[dict] | None, street: str | None, why: str) -> None:
    if trace is not None:
        trace.append({"street": street, "why": why})


def _blank(hand: m.Hand) -> dict[int, dict]:
    return {s.seat: {k: None for k in FLAGS} for s in hand.seats}


def flags(hand: m.Hand, ring: list[int] | None,
          preflop: paths.Path | None,
          trace: list[dict] | None = None) -> dict[int, dict]:
    """Postflop flags per seat. Pure; every value is 1, 0 or None.

    `ring` is the dealt seats button-first (`db/stats.ring`) and `preflop` the
    replayed preflop round, which names the aggressor the flop inherits.

    None everywhere unless the button is corroborated -- a replay is a walk
    over the betting order and postflop that order is the ring starting at the
    small blind. The preflop path is needed too: with no named preflop
    aggressor there is no such thing as a continuation bet, so the flop's
    flags are withheld rather than scored against a guess.

    `trace`, when a list is passed, collects one row per street saying how far
    that street got and what stopped it (`why`, one of `DROPS` or a
    `paths.REFUSALS` name, '' where it was scored). Nothing in the record
    depends on it: `path_<letter>_void` says a street was refused but not by
    what, and four of the ways a street is lost never reach that column at
    all, so there was no way to rank the repairs. Diagnostics only --
    scripts/postflop_census.py is the caller.
    """
    out = _blank(hand)
    buttonless = ring is None or len(ring) < 2
    if buttonless:
        # The button is not known, so WHERE THE LAP STARTS is not known --
        # but the seats clockwise are (`db/stats.ring`), so the order is one
        # of a handful of rotations of them, and `_invariant` asks whether
        # the answer depends on which. See its docstring for the measurement
        # that made this the rule rather than unique closure.
        base = sorted(s.seat for s in hand.seats if s.dealt_in is True)
        if len(base) < 2:
            _trace(trace, None, "no ring")
            return out
        aggressor = None
    else:
        aggressor = (preflop.raisers[-1]
                     if (preflop and preflop.raisers) else None)
        # Small blind first, button last -- the postflop order is the ring
        # rotated by one, which is the whole difference from the preflop lap.
        base = ring[1:] + ring[:1]
    # The previous street's replay, for the float -- None where that street
    # was never read, which withholds the float rather than guessing at what
    # the seat did last street.
    prev: paths.Path | None = None
    # The letter of the last street that was READ, for the barrel: a double
    # barrel is this street's continuation bet made by the seat that made the
    # last one, so it needs the previous street's own cbet column.
    prev_letter: str | None = None

    for street in ("flop", "turn", "river"):
        c = _street(hand, street)
        if c is None:
            # No money channel for this street. Two very different facts:
            # a hand that ended earlier owes nothing, while a street the
            # presence flags say was PLAYED and the channel never ran on is
            # a street lost to the board read.
            played = any(_saw(hand, s.seat, street) is True for s in hand.seats)
            _trace(trace, street,
                   "street played, no money channel" if played
                   else "hand ended before this street")
            continue
        if not c.trusted:
            _trace(trace, street, "money refused")
            continue
        live = [s for s in base if _saw(hand, s, street) is True]
        if len(live) < 2:
            _trace(trace, street, "fewer than two seats seen")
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
            _trace(trace, street, "money from an absent seat")
            continue
        witness = {w.seat for w in c.checks}
        path = None
        if buttonless:
            rows, why = _invariant(hand, street, letter, live, totals, levels,
                                   c.pot_base, witness)
            ok = rows is not None
        else:
            rows = None
            path, why = _replay(hand, street, live, totals, levels)
            ok = path is not None
        if not ok:
            _trace(trace, street, why)
            for seat in live:
                out[seat][f"path_{letter}_void"] = 1
            # The aggressor cannot be carried through a street that was not
            # read: whoever bet last on it is exactly what is unknown. Nor can
            # the float, which asks what this seat did on the street before.
            aggressor = None
            prev = None
            prev_letter = None
            continue
        _trace(trace, street, "")
        for seat in live:
            out[seat][f"path_{letter}_read"] = 1
            out[seat][f"path_{letter}_void"] = 0
        if buttonless:
            # Every rotation agreed on these, so they are the answer whoever
            # had the button. The path columns are set above and are not the
            # rotations' to withhold: the street WAS replayed.
            for seat in live:
                rows[seat][f"path_{letter}_read"] = 1
                rows[seat][f"path_{letter}_void"] = 0
            # Nothing is carried to the next street: the float, the barrel and
            # the aggressor all ask WHO did something last street, and that is
            # exactly what a rotation-invariant reading does not claim to
            # know.
            for seat in live:
                out[seat].update(rows[seat])
            continue
        _score(out, letter, live, path, aggressor, prev, c.pot_base, witness)
        _barrel(out, letter, prev_letter, live)
        prev = path
        prev_letter = letter
        # Carry: the last raiser of this street, or the standing aggressor
        # where nobody bet. See the module docstring.
        if path.raisers:
            aggressor = path.raisers[-1]
    return out


def _replay(hand: m.Hand, street: str, order: list[int],
            totals: dict[int, float], levels
            ) -> tuple[paths.Path | None, str]:
    """One replay of one street, with the presence veto applied."""
    path, why = paths.read_why(order, {s: 0.0 for s in order}, totals, levels)
    if path is not None and _folded_a_survivor(hand, street, order, path):
        # A seat with no money and nothing owed reads as a CHECK; with money
        # owed it reads as a FOLD. So a seat whose stack was never read is
        # quietly folded by the replay, and `_closes` is happy because a fold
        # explains everything. The presence channel is the independent
        # witness: if the next street still shows that seat holding cards, the
        # replay's story is wrong, and the street is refused rather than
        # scored on a fold nobody saw.
        return None, "folded a survivor"
    return path, why


def _invariant(hand: m.Hand, street: str, letter: str, live: list[int],
               totals: dict[int, float], levels, pot_base, witness: set[int]
               ) -> tuple[dict[int, dict] | None, str]:
    """This street's flags where they do not depend on the unknown button.

    MEASURED, and it is the second answer rather than the first
    (docs/stats.md 49). The first was unique closure: try every rotation of
    the live seats and accept the street where exactly one of them closes.
    That is REFUTED -- over 1,208 streets that score with a known button,
    `unique` came back ZERO in both directions. Every rotation closes every
    time, and the reason is structural: postflop every seat starts owing
    nothing, so any starting seat tells a legal story, and `_deferring` reads
    who acted first off the FRAMES rather than off the order.

    What the same run did show is that 54.9% of those streets come out with
    the SAME flags whichever rotation is taken. On those the button is not a
    missing input at all -- it cannot change the answer -- so the street is
    read, and on the rest nothing is scored.

    Agreement is asked COLUMN BY COLUMN rather than over the whole row. A
    column every rotation fills the same way is one the button cannot change;
    one that differs is withheld. All-or-nothing was tried first and is worse
    for no gain in honesty: an ordinary bet-and-call disagrees only on
    `af_<street>_check`, because the seat that did not bet either checked
    first or was never asked before the bet, and voiding the street over that
    throws away the fold and call columns it does agree on.
    """
    ring = sorted(live)
    agreed: dict[int, dict] | None = None
    why = ""
    for i in range(len(ring)):
        order = ring[i:] + ring[:i]
        path, this_why = _replay(hand, street, order, totals, levels)
        if path is None:
            why = why or this_why
            continue
        rows = {s: {k: None for k in FLAGS} for s in order}
        _score(rows, letter, order, path, None, None, pot_base, witness)
        if agreed is None:
            agreed = rows
            continue
        for seat, row in agreed.items():
            other = rows[seat]
            for k, v in row.items():
                if other[k] != v:
                    row[k] = None
    if agreed is None:
        return None, why or "no decisions"
    if all(v is None for row in agreed.values() for v in row.values()):
        return None, "rotations disagree"
    return agreed, ""


def _barrel(out: dict[int, dict], letter: str, prev_letter: str | None,
            live: list[int]) -> None:
    """Barrelling: continuation-betting again, having continuation-bet the
    street before.

    Not a slice of CBet <street> and the difference is the question asked. CBet
    Turn counts the standing aggressor betting the turn however the flop went,
    including the flop it checked through -- a shape the delayed continuation
    bet already separates out. This asks only of the seat that FIRED the last
    street: having bet once, how often does it fire again. That is the double
    barrel players mean, and on the river the triple.

    Both halves come from columns this street and the last one already filled,
    so there is no new evidence and no new gate: the opportunity is a seat with
    a continuation-bet opportunity on this street that cbet the previous one,
    and the numerator is whether it bet. Withheld entirely where the previous
    street was not read -- `prev_letter` is None then -- because whether it
    fired is exactly what is unknown.
    """
    if prev_letter is None:
        return
    for seat in live:
        row = out[seat]
        if row.get(f"cbet_{prev_letter}") != 1:
            continue
        if row.get(f"cbet_{letter}_opp") != 1:
            continue
        _mark(row, f"barrel_{letter}", row.get(f"cbet_{letter}") == 1)


NEXT = {"flop": "turn", "turn": "river"}


def _folded_a_survivor(hand: m.Hand, street: str, live: list[int],
                       path: paths.Path) -> bool:
    """Did the replay fold a seat the next street still saw holding cards."""
    after = NEXT.get(street)
    if after is None:
        return False
    out = set(live) - set(path.live)
    return any(_saw(hand, seat, after) is True for seat in out)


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
           path: paths.Path, aggressor: int | None,
           prev: paths.Path | None = None,
           pot_base: float | None = None,
           witness: set[int] | None = None) -> None:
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
        if first.kind == paths.RAISE:
            _vs_donk(out, letter, path, first.seat)

    _raised_cbet(out, letter, path, aggressor)
    _any_bet(out, letter, path)
    _af(out, letter, path, witness or set())
    _bet(out, letter, path, witness or set())
    _check_raise(out, letter, path)
    _sizing(out, letter, path, pot_base)
    if letter in ("t", "r") and prev is not None:
        _float(out, letter, path, prev)
        # Probe and delayed continuation bet are the two halves of what
        # happens after a street NOBODY bet, which is why they are scored
        # together and only where the previous street was read: whether it
        # was checked through is the question both of them ask.
        if not prev.raisers:
            _after_a_checked_street(out, letter, path, aggressor)


def _raised_cbet(out: dict[int, dict], letter: str, path: paths.Path,
                 aggressor: int | None) -> None:
    """The continuation bettor's answer to a raise of its OWN bet.

    PT4's "Fold to Raise After CBet", and narrower than our Fold to Raise,
    which counts facing a raise from anyone for any reason -- after calling a
    donk bet, in a limped pot, as the fourth bet of a street. This one is the
    seat that took the betting lead being told by one player that the lead is
    not wanted, which is the read a player acts on.

    Only the FIRST raise over the cbet is scored. A cbettor that called a
    raise and then faced a re-raise has been asked twice, and ORing the two
    answers into one flag would record a fold it did not make to the raise
    this stat names.
    """
    if aggressor is None or out[aggressor].get(f"cbet_{letter}") != 1:
        return
    at = next((i for i, d in enumerate(path.decisions)
               if d.seat != aggressor and d.raises_standing == 1
               and d.kind == paths.RAISE), None)
    if at is None:
        return
    answer = next((d for d in path.decisions[at + 1:] if d.seat == aggressor),
                  None)
    if answer is None:
        return                           # all-in, or the replay ended there
    _mark(out[aggressor], f"fold_raise_cbet_{letter}",
          answer.kind == paths.FOLD)


def _vs_donk(out: dict[int, dict], letter: str, path: paths.Path,
             donker: int) -> None:
    """The answers to a donk bet, which is its own question.

    Facing a donk is not facing a continuation bet and not a slice of Fold to
    Bet: the seat was bet into by a player who is out of position and who did
    not have the betting lead, and -- for the preflop aggressor, the seat this
    is most asked of -- it is a bet made in front of the continuation bet it
    was about to make. `_any_bet` lumps that in with being bet into by the
    aggressor, which is the opposite situation.

    The opportunity is every seat asked with the donk standing as the only
    raise, the donker excluded; fold, call and raise share it, as they do in
    the cbet family, because they are the three answers to one question and
    they sum to the opportunity.

    Restricted to the donker's own bet by `raises_standing == 1` with the
    donker as the opening raiser: once somebody raises it, the next seat is
    answering that raise instead, which is Fold to Raise.
    """
    if not path.raisers or path.raisers[0] != donker:
        return
    for d in path.decisions:
        if d.raises_standing != 1 or d.seat == donker:
            continue
        row = out[d.seat]
        _mark(row, f"fold_donk_{letter}", d.kind == paths.FOLD)
        row[f"call_donk_{letter}"] = int(
            d.kind == paths.CALL or row.get(f"call_donk_{letter}") == 1)
        row[f"raise_donk_{letter}"] = int(
            d.kind == paths.RAISE or row.get(f"raise_donk_{letter}") == 1)


def _any_bet(out: dict[int, dict], letter: str, path: paths.Path) -> None:
    """Facing a bet, and facing a raise, whoever made it.

    These were blocked on ORDER, which stopped being the reason when the
    replay landed: `raises_standing` on a decision IS the order, and it is
    the same field the cbet family already reads.

    They are not the cbet family with a wider name. A continuation bet needs
    the PREFLOP aggressor named, so it inherits both preflop money gates and
    the whole preflop ladder; this asks only that THIS street's money
    reconciled and its own round replayed, which is a gate the flop can pass
    on a hand whose preflop never reconciled. So the denominator is wider on
    two counts -- more hands, and every bettor rather than one -- and it is
    what PT3 calls Fold to Flop Bet beside Fold to Flop CBet.

    Fold, call and raise share one denominator, as they do for the cbet: they
    are the three answers to one question and they sum to the opportunity.
    Facing a RAISE is a different question with its own denominator, since a
    seat that called a bet and then faced a raise has been asked twice.
    """
    for d in path.decisions:
        row = out[d.seat]
        if d.raises_standing == 1:
            _mark(row, f"fold_bet_{letter}", d.kind == paths.FOLD)
            row[f"call_bet_{letter}"] = int(
                d.kind == paths.CALL or row.get(f"call_bet_{letter}") == 1)
            row[f"raise_bet_{letter}"] = int(
                d.kind == paths.RAISE or row.get(f"raise_bet_{letter}") == 1)
        elif d.raises_standing >= 2:
            _mark(row, f"fold_raise_{letter}", d.kind == paths.FOLD)


def _witnessed(path: paths.Path, seat: int, witness: set[int]) -> bool:
    """May this seat's CHECKS on this street be counted.

    Two cases, and the difference between them is the whole of what used to
    block the aggression frequencies:

      * **somebody bet.** Then the street's money is a non-zero quantity that
        reconciled against the difference of two pot captions, and a seat seen
        holding cards whose own total came out at zero put nothing in -- a
        missed call or a missed bet would have broken the sum and the street
        would never have been read. The check is witnessed by arithmetic, as
        `_check_raise` argues at length.
      * **nobody bet.** Then the caption difference is zero and every seat
        reads zero whether it was watched or not, so the arithmetic witnesses
        nothing. The check has to have been SEEN, which is what
        `commitments.witnessed_checks` records: an amber action pill over the
        seat, or a stack read repeatedly and never moving with chips still
        behind it. A seat the frames did not catch is NOT counted, and the
        stat is withheld for it rather than scored as a passive action.
    """
    return bool(path.raisers) or seat in witness


def _af(out: dict[int, dict], letter: str, path: paths.Path,
        witness: set[int]) -> None:
    """AF's two terms and AFq's other two, counted off the replay.

    AF is (bets + raises) / calls. It was blocked as COUNTS_BIAS, and that
    reason was about the badge channel: `cnt_<x>_bet` and friends count what
    was SEEN, a chip label is legible on about 13% of lit seat-frames, and
    bets, raises and calls are not under-detected at the same rate -- so the
    ratio was skewed by an unknown factor rather than merely noisy.

    Inside a street the replay read, those counts are not a lower bound. The
    street is read only where the seats' falls reconciled against the
    difference of two pot captions and `_closes` accounted for every chip, so
    a missed bet or a missed call makes the money not add up and the street is
    refused. Every call and every raise in a street that passed is therefore
    witnessed, and the ratio over them is exact arithmetic.

    AFq divides by the CHECKS and the FOLDS as well, so it also needs the one
    action the arithmetic cannot witness -- a check on a street nobody bet.
    That is now a question with an answer rather than a block: `_witnessed`
    says whether this seat's checks on this street were seen, and where they
    were not, `af_<x>_check` is None and AFq goes unobserved for that
    seat-street instead of being scored with a term missing. A denominator
    short by exactly the unread seats would bias AFq upward on every player,
    which is worse than not having it.

    The counts are 0 rather than None for a seat in a read street: a seat
    that was asked and did neither contributes a real zero, and dropping it to
    None would quietly shrink the denominator of a per-player total.
    """
    for seat in {d.seat for d in path.decisions}:
        row = out[seat]
        row[f"af_{letter}_agg"] = 0
        row[f"af_{letter}_call"] = 0
        row[f"af_{letter}_fold"] = 0
        # None, not 0, where this seat's checks were not witnessed: the count
        # is unknown rather than zero, and NULL is what takes AFq out of the
        # numerator and the denominator together.
        row[f"af_{letter}_check"] = (
            0 if _witnessed(path, seat, witness) else None)
    for d in path.decisions:
        row = out[d.seat]
        if d.kind == paths.RAISE:
            row[f"af_{letter}_agg"] += 1
        elif d.kind == paths.CALL:
            row[f"af_{letter}_call"] += 1
        elif d.kind == paths.FOLD:
            row[f"af_{letter}_fold"] += 1
        elif d.kind == paths.CHECK and row[f"af_{letter}_check"] is not None:
            row[f"af_{letter}_check"] += 1


def _bet(out: dict[int, dict], letter: str, path: paths.Path,
         witness: set[int]) -> None:
    """Bet <street>: asked with nobody having bet, and betting.

    The opportunity is a seat's FIRST turn on a street where no bet stands,
    which postflop leaves exactly two moves -- bet, or check -- so the rate is
    "how often does this player take the betting lead when it is offered".
    It subsumes nothing: CBet needs the previous street's aggressor named,
    Donk needs the aggressor still to come, Probe and Delayed CBet need the
    previous street read. This needs only this street.

    It was blocked for the same reason AFq was, and only for the ZEROES: a
    seat that bet is witnessed by its own money, while a seat that did not bet
    is a seat that checked, and on a street nobody bet that check is the
    unwitnessable one. So the 1s were always sound and the 0s were not, which
    is the shape of error that would have made the rate read far too high.
    The opportunity is withheld where the check was not seen -- never the bet.
    """
    for d in path.decisions:
        if d.turn != 0 or d.raises_standing != 0:
            continue                    # not an open street when asked
        row = out[d.seat]
        if d.kind == paths.RAISE:
            _mark(row, f"bet_{letter}", True)
        elif d.kind == paths.CHECK and _witnessed(path, d.seat, witness):
            _mark(row, f"bet_{letter}", False)


def _check_raise(out: dict[int, dict], letter: str, path: paths.Path) -> None:
    """Checked, then faced a bet, then put it up.

    This and the float were listed as blocked because they need a CHECK to be
    POSITIVELY observed rather than read off "no money and nothing owed", and
    a seat that was simply never read looks the same. That reason does not
    survive contact with how `flags` assembles a street, and the argument is
    worth writing down because the two stats rest entirely on it:

      * the seats in the replay are `live`, which is the seats whose plate was
        SEEN holding cards on this street -- a seat whose presence is unknown
        is not in the walk at all, and a seat with money but no presence voids
        the street outright;
      * the street is read only where `commitments.trusted`, i.e. where the
        seats' falls reconciled against the difference of two pot captions, so
        a seat whose bet was missed cannot pass -- the money would not add up;
      * `_closes` then refuses any replay leaving a live seat short of the
        final bet.

    So a CHECK inside a closed, trusted street belongs to a seat that was seen
    holding cards while the money says it put nothing in. That is a witnessed
    check. What is NOT witnessed is a check on a street NOBODY bet: there the
    final level is zero, nothing is left owing, and the self-check has nothing
    to bite on -- which is why the aggression FREQUENCIES stay blocked while
    these two ship. A check-raise needs a bet by definition, so it never
    depends on the case that cannot be seen.

    Fold and call sit beside the raise on one denominator, as with the cbet:
    they are the three answers to the same question.
    """
    for seat in {d.seat for d in path.decisions}:
        mine = path.by_seat(seat)
        if not mine or mine[0].kind != paths.CHECK:
            continue
        if mine[0].raises_standing != 0:
            continue                     # checked behind a bet is not a check
        later = [d for d in mine[1:] if d.raises_standing >= 1]
        if not later:
            continue                     # checked and the street ended there
        d = later[0]
        row = out[seat]
        _mark(row, f"checkraise_{letter}", d.kind == paths.RAISE)
        if d.kind == paths.RAISE:
            _fold_to_it(out, letter, path, d)


def _fold_to_it(out: dict[int, dict], letter: str, path: paths.Path,
                raise_at: paths.Decision) -> None:
    """The bettor's answer to being check-raised.

    Its own question and not a slice of Fold to Raise: a seat that bet a
    street nobody had bet and got raised by a seat that had CHECKED to it was
    just told its bet was unwelcome by a player who could have bet itself,
    which is the read players act on. Fold to Raise lumps that in with being
    raised after a donk bet or a three-bet pot.

    The seat answering is the one whose bet this raise went over --
    `raises_standing` counts the raises that stood when this seat was asked,
    so the raise it answered is the one below it on the list -- and the answer
    is that seat's next turn. There may be none, when it is all-in or the
    replay ended, and then no opportunity is recorded.
    """
    bettor = path.raisers[raise_at.raises_standing - 1]
    at = next((i for i, d in enumerate(path.decisions) if d is raise_at), None)
    if at is None:
        return
    answer = next((d for d in path.decisions[at + 1:] if d.seat == bettor),
                  None)
    if answer is None:
        return
    row = out[bettor]
    _mark(row, f"fold_cr_{letter}", answer.kind == paths.FOLD)
    # Call and raise share fold_cr_<x>_opp, as they do under the cbet: the
    # three answers to one question, summing to the opportunity.
    row[f"call_cr_{letter}"] = int(
        answer.kind == paths.CALL or row.get(f"call_cr_{letter}") == 1)
    row[f"raise_cr_{letter}"] = int(
        answer.kind == paths.RAISE or row.get(f"raise_cr_{letter}") == 1)


def _sizing(out: dict[int, dict], letter: str, path: paths.Path,
            pot_base: float | None) -> None:
    """The opening bet as a percentage of the pot it was made into.

    Arithmetic over two numbers that were already read, and the only reason
    it was not available before is that the street's opening caption was used
    to bound the street and then thrown away (`commitments.reconstruct_
    streets` now keeps it as `pot_base`).

    Scored for the FIRST bet of the street only, and that is what makes the
    denominator exact rather than modelled: a seat asked with no raise
    standing is facing a pot that holds the earlier streets and nothing else,
    so the pot before the bet IS the opening caption. A raise later in the
    street would need the chips put in since, which the replay knows, but a
    raise-sizing is a different stat and is not claimed here.
    """
    if not pot_base or pot_base <= 0:
        return
    bet = next((d for d in path.decisions
                if d.kind == paths.RAISE and d.raises_standing == 0), None)
    if bet is None:
        return
    out[bet.seat][f"bet_size_{letter}"] = round(100 * bet.to_level / pot_base, 1)


def _after_a_checked_street(out: dict[int, dict], letter: str,
                            path: paths.Path, aggressor: int | None) -> None:
    """Probe and delayed continuation bet: who bets after a checked street.

    Called only where the PREVIOUS street was read and nobody bet on it, which
    is the condition both stats are about. That condition is why they are not
    slices of CBet and Bet: what players want to know is what a player does
    when the betting stopped -- the aggressor that passed up its continuation
    bet and comes back on the next street, and the seat that takes the pot at
    once it was declined.

        delayed cbet   the standing aggressor, asked with nobody having bet,
                       bets this street after checking the last one
        probe          any other seat doing the same

    Together they partition the seats asked at `raises_standing == 0`, so the
    two denominators sum to the street's openers and neither double-counts the
    other. Both need the aggressor NAMED, which the probe does too -- without
    one there is no declined continuation bet to probe at, only a street
    nobody bet, and the opportunity is withheld rather than scored loosely.

    Position is deliberately not part of either. PT4's probe is a bet after
    the previous street's aggressor declined, whichever side of it the bettor
    sits, and the one place this family does need the order -- that nobody has
    bet yet when the seat is asked -- is already in `raises_standing`.
    """
    if aggressor is None:
        return
    for seat in {d.seat for d in path.decisions}:
        first = next((d for d in path.decisions
                      if d.seat == seat and d.raises_standing == 0), None)
        if first is None:
            continue                     # only ever asked facing a bet
        key = "dcbet" if seat == aggressor else "probe"
        _mark(out[seat], f"{key}_{letter}", first.kind == paths.RAISE)


def _float(out: dict[int, dict], letter: str, path: paths.Path,
           prev: paths.Path) -> None:
    """Called last street's bet, then bet this one once its bettor checked.

    Stated exactly, because "float" is used loosely: the seat CALLED a bet on
    the previous street, and on this one it is asked with nobody having bet
    yet, after the seat whose bet it called has already acted. That last
    clause is what makes it a float and not a lead -- a seat asked at
    `raises_standing == 0` is facing nothing, so every seat that acted ahead of
    it this street checked, the previous street's bettor among them.

    A seat asked BEFORE that bettor is betting into it, which is the lead-out
    this stat is not about; no opportunity is recorded there, rather than one
    scored loosely. The denominator is therefore smaller than PT3's, which
    does not ask who checked first, and the number is not comparable with it.
    """
    if not prev.raisers:
        return
    for seat in {d.seat for d in path.decisions}:
        called = [d for d in prev.by_seat(seat)
                  if d.kind == paths.CALL and d.raises_standing >= 1]
        if not called:
            continue
        bettor = prev.raisers[0]
        if bettor == seat:
            continue
        # By POSITION in the round, not by value: two of a seat's turns can
        # compare equal as dataclasses, so `index` would find the wrong one.
        at = next((i for i, d in enumerate(path.decisions)
                   if d.seat == seat and d.raises_standing == 0), None)
        if at is None:
            continue
        if bettor not in {d.seat for d in path.decisions[:at]}:
            continue
        _mark(out[seat], f"float_{letter}", path.decisions[at].kind == paths.RAISE)
        if path.decisions[at].kind == paths.RAISE:
            _vs_float(out, letter, path, seat, at)


def _vs_float(out: dict[int, dict], letter: str, path: paths.Path,
              floater: int, at: int) -> None:
    """Folding to somebody else's float bet.

    PT4's "Fold to Flop Float Bet" is the answer to a float of the FLOP bet,
    which lands on the turn, so it is this flag on the turn -- the same
    one-street shift the float itself carries (`_float`).

    The opportunity is every seat asked after the float with the float as the
    only standing raise. Once somebody raises it, `raises_standing` is 2 and
    the next seat is answering that raise instead, which is Fold to Raise.
    """
    for d in path.decisions[at + 1:]:
        if d.seat != floater and d.raises_standing == 1:
            _mark(out[d.seat], f"fold_float_{letter}", d.kind == paths.FOLD)


def _mark(row: dict, key: str, did: bool) -> None:
    row[f"{key}_opp"] = 1
    row[key] = 1 if did or row.get(key) == 1 else 0
