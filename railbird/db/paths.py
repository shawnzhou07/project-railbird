"""Replay a betting round from the seats' commitment trajectories.

What this is for
----------------
`db/ladder.py` could name a raiser on exactly one rung -- the top one -- and
the reason was a representation rather than a detector: `commitments` kept
each seat's FINAL preflop total, so a rung whose raiser moved up off it was
gone, and with it the only evidence of who put it there. Open to 3, get 3bet
to 10, call: the totals are {10, 10} and that hand is indistinguishable from
an open to 10 that was called (docs/stats.md 11.1).

`commitments.trajectory` now keeps the LEVELS each seat passed through and the
frame it reached each one. That is the whole betting path, and it turns
attribution from a timing guess into a replay.

Attribution comes from the TURN ORDER, not from the frames
----------------------------------------------------------
The replay below walks the betting order and moves each seat along its own
trajectory. A seat raises when its next level is above the standing bet, calls
when its next level matches it, and folds when it has no level left to reach.
That is enough to name every raiser with no frame comparison at all, because
a caller cannot reach a level before the raise that set it exists: the seat
that acts first and arrives at 3 opened it, and the seat that arrives at 3
after that called.

This matters because the frame basis is weak and was measured to be weak --
`settled_frame` names the 3bettor right 2 times in 4 (db/ladder.py). The
frames are still used, but only as a VETO: a raise the replay credits to a
seat is refused if another seat was seen at that same level in an earlier
frame, which is the signature of two falls merging between samples.

The self-check is what makes it trustworthy
-------------------------------------------
A replay can be wrong in a way a single rule cannot: it produces a whole
story, so the story has to close. `read` returns None unless

  * every level of every seat's trajectory was consumed by a decision -- a
    leftover level means a fall the betting order cannot explain;
  * every live seat ends matched to the final bet, and every folded seat
    ends on the level it stopped at, within the rung tolerance;
  * the standing bet never goes down, and no seat's total exceeds its own
    final commitment.

A hand that fails any of those is REFUSED rather than scored, and the count of
refusals is reported (`path_void`), because a hand voided for being unreadable
and a hand with nothing in it are different facts.

What it cannot do
-----------------
It inherits the sampling limit of the channel underneath it. Two falls by one
seat between two samples merge into one level, so a limp that later called a
raise can read as an open -- the known undercount `_rfi` already carried. It
also refuses an all-in for less than the standing bet, because that seat's
money cannot be explained by calling or folding and the self-check catches it.
Neither is papered over: both end as refusals or as the documented undercount,
never as a guess.

NOT MEASURED ON FOOTAGE. The replay is pinned by tests built from hand shapes,
not by a corpus: there is no footage in this container. Every rate derived
from it should be read as unverified until `scripts/flag_census.py` has been
run over real frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .. import commitments as cm
from .. import model as m

TOL = cm.RUNG_TOL

# How a decision was reached, for the record. Every one of them is a replay
# step; this says what the seat did.
RAISE, CALL, CHECK, FOLD = "raise", "call", "check", "fold"

# Every way `read_why` can refuse a round, in the order the replay reaches
# them. Each one is a different repair, which is why they are named apart.
REFUSALS = ("nonterminating", "all-in for less", "no decisions",
            "level unconsumed", "chips unplaced", "live seat left owing",
            "levels not ascending", "frames contradict")


@dataclass
class Decision:
    """One seat's one turn in the round, and what it was facing.

    `raises_standing` is how many voluntary raises had been made when this
    seat was asked -- 0 before anyone opens, 1 facing an open, 2 facing a
    3bet. It is the denominator half of the whole preflop battery, and it
    comes from the rules of order rather than from any observation.

    `entered_before` is how many seats had put chips in voluntarily ahead of
    this turn, which is what separates "raise first in" from a raise over
    limpers, and a cold call from a limp-call.
    """

    seat: int
    kind: str
    to_level: float
    facing: float                 # the standing bet when asked
    raises_standing: int
    entered_before: int
    turn: int                     # 0 for this seat's first turn in the round
    invested_before: float        # voluntary chips in before this turn


@dataclass
class Path:
    """A replayed betting round: every decision, in the order they happened."""

    decisions: list[Decision] = field(default_factory=list)
    raisers: list[int] = field(default_factory=list)   # by rung, open first
    levels: list[float] = field(default_factory=list)  # what each raise was to
    live: list[int] = field(default_factory=list)      # still in at the end
    final_level: float = 1.0

    def by_seat(self, seat: int) -> list[Decision]:
        return [d for d in self.decisions if d.seat == seat]

    def raise_index(self, seat: int) -> int | None:
        """Which rung this seat put up, 0 for the open, or None."""
        return self.raisers.index(seat) if seat in self.raisers else None


def seat_levels(hand: m.Hand, posted: dict[int, float]) -> dict[int, list[tuple[float, int]]] | None:
    """Each seat's trajectory as TOTAL levels with the frame it reached each.

    None when the record carries no trajectory at all, which is every artifact
    parsed before it was kept -- the caller then falls back to the final-total
    reading in db/ladder.py rather than losing the hand.

    The blind each seat posted is added back for the same reason
    `db/stats._ladder` adds it to the totals: the channel measures a FALL and
    the blinds were already up when the span opened, so a big blind that calls
    an open to 3 shows a fall of 2.
    """
    c = hand.commitments
    if c is None:
        return None
    seen = False
    out: dict[int, list[tuple[float, int]]] = {}
    for s in c.seats:
        if s.seat not in posted:
            continue
        if s.steps:
            seen = True
        out[s.seat] = [(round(posted[s.seat] + st.amount, 4), st.frame)
                       for st in s.steps]
    if not seen:
        return None
    for seat in posted:
        out.setdefault(seat, [])
    return out


def read(order: list[int], posted: dict[int, float], totals: dict[int, float],
         levels: dict[int, list[tuple[float, int]]]) -> Path | None:
    """Replay the round, or None if the story does not close.

    `order` is the betting order for the first lap, `posted` what each seat
    was made to put in before it, `totals` each seat's final commitment and
    `levels` its trajectory. Pure arithmetic over those four.
    """
    return read_why(order, posted, totals, levels)[0]


def read_why(order: list[int], posted: dict[int, float],
             totals: dict[int, float],
             levels: dict[int, list[tuple[float, int]]]
             ) -> tuple[Path | None, str]:
    """`read`, plus the name of the rule that refused it ('' when it closed).

    A refusal is one fact today -- `path_void` -- and that is too coarse to
    aim work at: "the replay refuses as many streets as the money channel
    does" says nothing about WHICH of the self-check's clauses is doing the
    refusing, and they want different fixes. The names are the clauses
    themselves (`REFUSALS`); nothing downstream changes, since `read` still
    answers Path or None.
    """
    live = set(order)
    committed = dict(posted)
    facing = max(posted.values(), default=0.0)
    used = {s: 0 for s in order}
    turns = {s: 0 for s in order}
    # A blind is not a voluntary entry: it is money the seat was made to post,
    # which is why a big blind that checks has VPIP 0 everywhere else too.
    entered = {s: False for s in order}
    path = Path()
    queue = list(order)
    guard = 0

    while queue:
        guard += 1
        if guard > 8 * len(order) + 8:
            return None, "nonterminating"
        seat = queue.pop(0)
        if seat not in live:
            continue
        own = levels.get(seat, [])
        nxt, at = (own[used[seat]] if used[seat] < len(own) else (None, None))
        before = sum(1 for s in order if entered[s])
        kind, to = _decide(nxt, facing, committed[seat],
                           deferring=_deferring(levels, seat, at))
        if kind is None:
            # Money this seat cannot have put in: a level below the standing
            # bet and above what it has in, i.e. an all-in for less.
            return None, "all-in for less"
        path.decisions.append(Decision(
            seat=seat, kind=kind, to_level=to, facing=facing,
            raises_standing=len(path.raisers), entered_before=before,
            turn=turns[seat],
            invested_before=max(0.0, committed[seat] - posted.get(seat, 0.0))))
        turns[seat] += 1
        if kind == FOLD:
            live.discard(seat)
            continue
        if kind in (CALL, RAISE):
            used[seat] += 1
            committed[seat] = to
            entered[seat] = True
        if kind == RAISE:
            path.raisers.append(seat)
            path.levels.append(to)
            facing = to
            queue = [s for s in _after(order, seat) if s in live]

    path.live = sorted(live)
    path.final_level = facing
    why = _why_not_closed(path, order, live, committed, totals, used, levels)
    return (None, why) if why else (path, "")


def _deferring(levels, seat: int, at: int | None) -> bool:
    """Was somebody else's money on the felt before this seat's next level.

    This is what lets a CHECK be read at all. Postflop a seat asked with
    nothing owed has two moves that leave identical final amounts: bet now,
    or check and call the bet that follows. The money cannot separate them --
    the frames can, and this is the one place they are load-bearing rather
    than a veto:

        if another seat was already seen putting chips in before this seat
        reached its next level, this seat was RESPONDING, so its own first
        turn was a check.

    Without it the commonest postflop shape in poker -- a bet in position,
    called out of position -- would be credited to the out-of-position seat,
    contradicted by the frames two steps later, and the street refused. With
    it the same frames read a check, a bet and a call; a check-raise reads as
    one too, since the raiser's level is reached after the bettor's.
    """
    if at is None:
        return False
    return any(f < at for other, own in levels.items() if other != seat
               for _lv, f in own)


def _decide(nxt: float | None, facing: float, committed: float,
            *, deferring: bool = False) -> tuple[str | None, float]:
    """What a seat with this next level does when asked.

    The cases are forced: a level above the standing bet is a raise, a level
    at it is a call, no level left with the bet already matched is a check,
    and no level left with money owed is a fold. The one judgement is
    `deferring` -- see `_deferring` -- which turns a would-be bet into a
    check where the frames say somebody else moved first. What is left is a
    level BELOW the standing bet and above what this seat has in: an all-in
    for less, which this replay cannot represent and refuses (None).
    """
    if nxt is not None and nxt > facing + TOL:
        if deferring and committed >= facing - TOL:
            return CHECK, committed     # responding later, not acting now
        return RAISE, nxt
    if nxt is not None and abs(nxt - facing) <= TOL:
        return (CHECK, committed) if abs(committed - facing) <= TOL else (CALL, nxt)
    if nxt is not None and nxt > committed + TOL:
        return None, 0.0
    if committed >= facing - TOL:
        return CHECK, committed
    return FOLD, committed


def _closes(path: Path, order, live, committed, totals, used, levels) -> bool:
    """Did the replay account for every chip and every level."""
    return not _why_not_closed(path, order, live, committed, totals, used,
                               levels)


def _why_not_closed(path: Path, order, live, committed, totals, used,
                    levels) -> str:
    """Which clause of the self-check refused this replay, '' if none did.

    This is the gate the whole module rests on. A replay produces a story
    rather than a single number, so the story has to be checked against the
    two independent things it claims to explain: each seat's own trajectory
    (every level consumed) and each seat's final commitment (every chip
    landed).
    """
    if not path.decisions:
        return "no decisions"
    for seat in order:
        if used[seat] != len(levels.get(seat, [])):
            return "level unconsumed"   # a fall the order cannot explain
        if abs(committed[seat] - totals.get(seat, 0.0)) > TOL:
            return "chips unplaced"     # chips the replay did not place
    # Nobody may be left owing money, and the levels must ascend.
    if any(committed[s] < path.final_level - TOL for s in live):
        return "live seat left owing"
    if any(b <= a for a, b in zip(path.levels, path.levels[1:])):
        return "levels not ascending"
    return "" if _frames_agree(path, levels) else "frames contradict"


def _frames_agree(path: Path, levels) -> bool:
    """Veto a credited raise that somebody else reached earlier.

    The replay names raisers from the turn order and needs no frames, but the
    frames can still CONTRADICT it: if the seat credited with the raise to 3
    was seen at 3 in a later frame than another seat, then two of its own
    falls merged between samples and it was the caller. That is the one
    failure mode the order cannot see, so it is checked rather than assumed.
    """
    for seat, level in zip(path.raisers, path.levels):
        mine = [f for lv, f in levels.get(seat, []) if abs(lv - level) <= TOL]
        if not mine:
            return False
        first = min(mine)
        for other, own in levels.items():
            if other == seat:
                continue
            if any(abs(lv - level) <= TOL and f < first for lv, f in own):
                return False
    return True


def _after(order: list[int], seat: int) -> list[int]:
    """Turn order starting after `seat`: the rest of the lap, then the front.

    A raise reopens the action to everyone still in, starting clockwise from
    the raiser -- which brings it back round to the seats that already acted
    ahead of it.
    """
    i = order.index(seat)
    return order[i + 1:] + order[:i]
