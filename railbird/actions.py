"""Reconstruct a hand's actions from what persists on the felt.

The honest constraint first: at 1fps this is a LOWER BOUND on the action, not
a transcript. Two actions inside one sampling interval are seen as one state
change, and the order of simultaneous changes across seats is not observed at
all. Every action produced here says so in its confidence, and `gaps()` reports
how much of the hand went unobserved so a caller can judge the rest.

What it reads, in order of how much it can be trusted:

1. Committed chips. Each seat's bet sits on the felt for the whole street, so a
   rise from one frame to the next is direct evidence that the seat acted, and
   the amount is the bet size. This is the backbone -- 370 labels were read
   across the 60-frame slice against 37 action pills.
2. The plate going dim. GG dims a seat once it is out of the hand, measured as
   a clean split (live peaks at V 253, folded at V 154). A live->dim transition
   is a fold, and it agreed with every one of the 17 "Fold" pills read.
3. The seat's own stack falling. The same fact as (1) read off a different
   pixel region, and the reason it is here is availability: measured over
   6411 preflop seat-frames where the seat held cards, a chip label was read
   in 13.3% of them and the stack in 99.9%. The stack is the largest text on
   the plate; the chip label is small white text out on the felt. A drop says
   a seat committed and by how much, but not what it was called, so the kind
   is inferred exactly as in (1).

   It is believed only once two consecutive reads agree, which is the same
   discipline the button and the hole cards already use, because one misread
   digit turns 67.1 BB into 7.1 and would invent a 60 BB raise.
4. The action pill. Transient -- caught in 22 of 60 frames -- so it cannot
   carry the reconstruction, but it is the ONLY evidence of a check, which
   moves no chips and does not dim the plate.

Blinds are not read at all -- they are DERIVED. They are forced, so the rules
fix them from the button and the stakes, both of which are known without
touching a pixel: the button was read in 230 of 230 core hands, and in 184 of
those it sat inside the dealt-in ring, which is all it takes to name the small
and big blind.

That matters because witnessing them barely worked. Measured over the same
230 hands, posts read from chips came to 0.28 per hand against a true 2.00 --
roughly nine in ten were never seen, equally at 1 fps and at 8, so it was
never a sampling problem. Everything downstream inherited it: with no big
blind on the books `to_match` stayed at 0, so an opening raise came back as a
`bet` (18-31 of them per 600s span, an action preflop poker does not contain)
and VPIP and PFR keyed on the wrong kind.

The derived post is then CROSS-CHECKED against the chips rather than trusted:
a seat whose first chip label equals its derived blind confirms it and the
confidence rises; a seat whose first label is smaller contradicts it and the
hand says so in a gap. Confirmation is not expected often -- the chips are
the thing that was missing -- but a contradiction means the button or the ring
was wrong, and that has to be visible rather than averaged away.

What this does NOT model: antes, dead and missed blinds, a player posting out
of turn after sitting down, and heads-up, where the button IS the small blind.
A ring of fewer than three seats is left alone for that reason.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from .model import Action, Street, TableId

BOARD_STREET: list[tuple[int, Street]] = [
    (0, "preflop"), (3, "flop"), (4, "turn"), (5, "river"),
]

# A reading is only believed when it is confirmed, so confidences here say what
# backed the action rather than how sharp the pixels were.
CONF_CHIPS_AND_PILL = 0.9      # the amount moved and GG named the action
CONF_CHIPS = 0.7               # the amount moved; the kind is inferred
CONF_DIM = 0.7                 # the plate went dim
CONF_PILL_ONLY = 0.5           # only the transient label, no persistent change
# A check nobody saw, deduced from the street closing with this seat still in
# and owing nothing. Rated ABOVE the pill it replaces: the pill is a transient
# label caught in 22 frames of 60, while this is a rule over persistent state.
CONF_ELIMINATION = 0.75
# A call nobody saw, deduced the same way but resting on one more thing: that
# `to_match` is the right amount. Rated below the check for exactly that, and
# below the stack witness too, since no pixel showed this money move.
CONF_ELIM_CALL = 0.55
CONF_ELIM_CALL_CONFIRMED = 0.65  # ...and the pot held precisely that much
# How close the pot has to come to the money the rules require before the call
# is called confirmed. One ante is 0.2 BB at these stakes and is the smallest
# real unit of mis-accounting -- a seat sitting out, an ante not read -- so
# anything under it is rounding.
POT_SLACK = 0.3
# A blind nobody was seen to post. The rules guarantee it happened; what can
# be wrong is WHO, so this is the reliability of the button read (95-98%) and
# of the dealt-in ring under it, not of any pixel at the seat itself.
CONF_BLIND_DERIVED = 0.8
CONF_BLIND_CONFIRMED = 0.95    # and then the chips showed the same amount
# A commitment seen only as the seat's own stack falling. Weaker than a chip
# label, which says the amount outright, but available far more often.
CONF_STACK = 0.6

# A stack has to fall by at least this much, in big blinds, to count as a
# commitment. Set just under the small blind so the smallest real commitment
# still registers, while the ante does not: these tables run a $0.10 ante
# against a $0.50 big blind, which is 0.2 BB and every seat pays it, so
# treating it as a bet would invent an action for every player every hand.
STACK_DELTA_MIN = 0.4

# Chip labels are read to one decimal, so two readings of one amount can differ
# by a rounding step without either being wrong.
EPS = 0.051


def street_of(board_len: int) -> Street:
    street: Street = "preflop"
    for n, name in BOARD_STREET:
        if board_len >= n:
            street = name
    return street


@dataclass
class Gap:
    """A stretch of a hand that was not observed closely enough to transcribe."""
    frame_start: int
    frame_end: int
    reason: str


def _blind_kind(amount: float, table: TableId | None, posted: set[str]) -> str | None:
    """Whether a preflop commitment is a blind being posted.

    A blind cannot be told from a voluntary bet by its size alone: a limp is
    exactly one big blind, the same as the big blind itself. What separates
    them is that each blind is posted ONCE per hand, so the first commitment of
    each size is the post and any later one of that size is a call. `posted`
    carries that across frames.
    """
    # UNITS: chip labels on the felt are denominated in big blinds ("0.5 BB"),
    # while TableId carries the stakes in dollars ($0.25/$0.50). Comparing them
    # directly makes the small blind's 0.5 BB label match the $0.50 big blind.
    # Everything below is in big blinds.
    if table is None or not table.bb:
        return None
    for name, value in (("sb", table.sb / table.bb), ("bb", 1.0)):
        if value and abs(amount - value) < EPS and name not in posted:
            posted.add(name)
            return "post"
    return None


def blind_seats(button: int | None,
                ring: list[int]) -> tuple[int | None, int | None]:
    """The small and big blind seats, by the rules: the two occupied seats
    after the button, wrapping round.

    `ring` is the seats dealt into this hand, ascending. Seat numbers run
    clockwise, which is also the order the blinds are posted in.

    Returns (None, None) when the button is unknown, when it is not itself in
    the ring -- a button read on a seat that was never dealt in is a misread,
    not a dead button -- or for fewer than three players, because heads-up
    reverses it: the button IS the small blind there, and this corpus is
    9-max, so that case is declined rather than guessed at.
    """
    if button is None or button not in ring or len(ring) < 3:
        return None, None
    i = ring.index(button)
    return ring[(i + 1) % len(ring)], ring[(i + 2) % len(ring)]


# How an action's place in the betting was arrived at. Three values, because
# two would force a guess to look like an observation (model.Action.order).
ORDER_WITNESSED = "witnessed"   # alone in its sampled frame; nothing to confuse
ORDER_INFERRED = "inferred"     # ordered by the clockwise walk, unambiguously
ORDER_AMBIGUOUS = "ambiguous"   # a raise shared the frame; the lap is in doubt
# The action itself was never seen. The rules say it happened -- the street
# closed with this seat still in -- and the walk says where it goes. A
# different claim from the three above, which all describe an action that WAS
# observed, so it gets its own word rather than borrowing "inferred".
ORDER_DEDUCED = "deduced"
ORDER_UNKNOWN = None            # no button, so no cycle, so no order at all


def action_cycle(ring: list[int], button: int | None,
                 street: Street) -> list[int] | None:
    """The order seats act in on one street, first to act first.

    This is not inferred from pixels -- it is the rules. Action runs clockwise
    and seat numbers already run clockwise from the hero's chair
    (frame.assign_seat_indices), so the cycle is the dealt ring rotated to
    start at whoever is first to act. Preflop the blinds act LAST, so that is
    the seat after the big blind (button + 3); on every later street they act
    first, so it is the seat after the button.

    Returns None where the button cannot be trusted -- unknown, or read on a
    seat that was never dealt in, which is a misread rather than a dead
    button -- and for fewer than three players, since heads-up reverses the
    blinds. Callers fall back to seat order and record no order at all, which
    is the honest answer rather than a plausible-looking one.
    """
    if button is None or button not in ring or len(ring) < 3:
        return None
    i = ring.index(button)
    step = 3 if street == "preflop" else 1
    j = (i + step) % len(ring)
    return ring[j:] + ring[:j]


class _Walk:
    """Where the betting has got to, around one street's cycle.

    A street is ONE continuous clockwise walk, possibly several laps: a raise
    re-opens the betting and everyone still in acts again. So ordering the
    actions seen inside a single sampled frame is not a sort -- it is asking
    which of them the walk reaches first from where it currently stands.

    Worked through: the walk stands at seat 5 and a frame shows seats 3 and 7
    both newly committed. Clockwise from 5 the walk reaches 5, 6, *7*, 8, 0,
    1, 2, *3* -- so seat 7 acted first, with no coin flip. Rotating the cycle
    is what does the work here, and it is also why this degrades gracefully
    under a wrong button: a bad button rotates the cycle, but rotation does
    not change the relative order of two seats inside one frame unless a lap
    boundary falls between them.
    """

    def __init__(self, cycle: list[int] | None):
        self.cycle = cycle
        self.at = 0            # index into cycle of whoever acts next

    def rank(self, seat: int) -> int:
        """How many seats the walk passes before reaching this one."""
        if self.cycle is None or seat not in self.cycle:
            # Unknown cycle: fall back to seat order, which is at least
            # stable. The actions emitted carry ORDER_UNKNOWN, so nothing
            # downstream reads this as the betting order.
            return seat
        return (self.cycle.index(seat) - self.at) % len(self.cycle)

    def advance_past(self, seat: int) -> None:
        if self.cycle is None or seat not in self.cycle:
            return
        self.at = (self.cycle.index(seat) + 1) % len(self.cycle)

    def restart(self, cycle: list[int] | None) -> None:
        self.cycle, self.at = cycle, 0


def _stack_drop(seat, raw_seen: dict[int, float], confirmed: dict[int, float],
                absorb: dict[int, float]) -> float | None:
    """How much this seat's stack has fallen since it was last believed.

    Believed only once two consecutive reads agree, which is the discipline
    the button and the hole cards already use here: one misread digit turns
    67.1 BB into 7.1 and would otherwise invent a 60 BB raise.

    A stack that ROSE resyncs the baseline instead of reporting anything. It
    cannot happen inside a hand -- chips do not come back until the pot is
    awarded -- so it is either a misread or the frames have crossed into
    another hand, and neither is a commitment.

    `absorb` carries blinds that were derived but may not have left the stack
    yet, when the record caught the deal. Such a drop IS the post, already
    recorded, so it reports nothing.

    It has to MATCH the blind to be treated as one. Subtracting the blind from
    whatever the first drop happened to be was wrong, and the pot caught it:
    the blinds are posted within a second of the deal and the record usually
    starts after that, so the blind has normally left the stack before the
    first frame and the first drop is a real commitment. Eating a big blind
    out of it recorded a seat calling to 3.0 BB as 2.0, and the median
    commitments-over-pot fell from 1.01 to 0.93 -- deriving the blinds made
    the sum of money worse, which deriving them cannot do. One chance per
    seat either way: if the first drop is not the blind, the blind went before
    the record began and there is nothing left to absorb.

    Returns the drop in big blinds, or None when there is nothing to believe.
    Updates all three dicts in place.
    """
    raw = seat.stack
    if raw is None:
        return None
    prior = raw_seen.get(seat.seat)
    raw_seen[seat.seat] = raw
    if prior is None or abs(prior - raw) > EPS:
        return None
    was = confirmed.get(seat.seat)
    confirmed[seat.seat] = raw
    if was is None or raw > was + EPS:
        return None
    drop = was - raw
    owed = absorb.pop(seat.seat, 0.0)
    if owed > 0 and abs(drop - owed) < EPS:
        return None
    return drop if drop > STACK_DELTA_MIN else None


# Kinds that re-open the betting: after one, everyone still in acts again, so
# a new lap of the cycle begins. A frame holding one of these is the only
# place the walk can be wrong, because a seat ranked before the aggressor
# might have acted on either lap.
REOPENS = ("bet", "raise", "allin")


def _deduced_order(walk: "_Walk") -> str | None:
    """How sure the place in the betting is for an action nobody witnessed.

    Never WITNESSED, whatever else is in the frame. An eliminated action was
    not seen at all -- the rules say it happened and the walk says where it
    goes -- so it is DEDUCED when there is a cycle to walk and unknown when
    there is not. _flush would otherwise call a lone deduced action witnessed,
    which is the one thing it certainly is not.
    """
    return ORDER_DEDUCED if walk.cycle is not None else ORDER_UNKNOWN


def _eliminate_checks(street: Street, live: dict[int, bool],
                      committed: dict[int, float], folded: set[int],
                      acted: set[int], checked: set[int],
                      walk: "_Walk", frame: int,
                      blinds_known: bool) -> list[Action]:
    """The checks nobody saw, deduced from the street closing.

    A check moves no chips and does not dim the plate, so the only direct
    evidence is the action pill -- transient, caught in 22 frames of 60. The
    rules supply the rest: when a street closes, every player still in it owes
    the same amount, so a seat that is still holding cards, owes nothing more
    than it has already put in, and was never seen to act, CHECKED. There is
    nothing else it could have done.

    The `committed == to_match` test is what keeps this from inventing calls.
    If someone bet 3 and a seat with nothing in is still live at the close,
    that seat did not check -- it called 3 and the call was missed. Recording
    a check there would turn a missing action into a wrong one, which is
    worse. So that case is left alone for the pot-accounting work.

    It also does the right thing preflop with no special case. The derived
    blinds seed `committed`, so `to_match` is one big blind: the big blind
    itself owes nothing and checks, while everyone else sits at 0 against 1
    and is correctly not counted -- you cannot check facing the big blind.

    Emitted in betting order, since with nobody betting the table checks
    round clockwise like anything else.
    """
    if not live:
        return []
    if street == "preflop" and not blinds_known:
        # No button, so no derived blinds, so `committed` is empty and
        # to_match reads 0 -- under which every live seat looks like it
        # checked. Preflop there is always a big blind to answer, so nobody
        # checks for free except the big blind itself, and without the blinds
        # there is no way to say who that is.
        return []
    to_match = max(committed.values(), default=0.0)
    out = []
    for seat in sorted(live, key=walk.rank):
        if (seat in folded or seat in acted or seat in checked
                or not live.get(seat)):
            continue
        if abs(committed.get(seat, 0.0) - to_match) > EPS:
            continue            # owes money: a missed call, not a check
        checked.add(seat)
        out.append(Action(street=street, seq=0, seat=seat, kind="check",
                          frame=frame, confidence=CONF_ELIMINATION,
                          order=_deduced_order(walk)))
    return out


def _eliminate_calls(street: Street, live: dict[int, bool],
                     committed: dict[int, float], folded: set[int],
                     checked: set[int], walk: "_Walk", frame: int,
                     room: float | None) -> tuple[list[Action], str | None]:
    """The calls nobody saw, deduced from the street closing -- if the pot agrees.

    One step past _eliminate_checks and a weaker claim. When a street closes
    every player still in it has matched the same amount, so a seat still
    holding cards that is in for LESS than that amount called the difference.
    The rules even supply the size: it is `to_match`, whatever the chip label
    did. This is where most of the missing action is -- a limp's chip label is
    legible on 13.3% of seat-frames and the stack drop that would betray it is
    one big blind, inside the noise of a stack read.

    It rests on one more thing than the check does, and that is why it is
    gated. The check needs only the liveness read; this needs `to_match` to be
    the right number, and a single misread raise poisons it for every seat
    behind. So the pot is asked. GG's Total Pot caption was measured to account
    for the dead money exactly -- 15 of 32 hands land on sb + bb + dealt * ante
    to the cent, and only one lands BELOW it -- so the money the pot holds that
    no recorded action explains is an independent witness, and the one a
    misread bet cannot influence.

    This said the caption "counts every live bet". It does not, and the
    distinction is now measured: taking each hand's earliest caption, 46 of 61
    land on `dealt * ante + sb + bb` within one ante, 2 on the antes alone and
    1 on the blinds alone. So POSTED BLINDS are in the caption from the deal,
    while VOLUNTARY bets stay in front of the player and are not counted until
    the street is swept. That is exactly why this function is called from
    `close` and nowhere else -- at a street close the sweep has happened and
    the caption is whole.

    It also means the accounting here is right as it stands: `dead` is the
    antes only, the blinds live in `committed`, and the caption contains both,
    so nothing is counted twice. That was checked because the pot ceiling below
    overshoots on 51 of 68 hands and an ante double-count was the obvious
    suspect; it is not the cause. See the note down there.

      room  <  need - POT_SLACK   the pot cannot cover these calls, so one of
                                  the recorded amounts is wrong. Nothing is
                                  emitted and the caller says so.
      room ~= need                the pot confirms them.
      room  >  need               they fit, but money is left over, so there
                                  is unrecorded aggression too and `to_match`
                                  is understated. Emitted at the lower
                                  confidence, and the leftover is reported.

    Measured on one video, at hand level: of 12 hands whose pot holds money no
    action explains, the amount the rules require lands within 20% of it on 6
    and exactly on 2. So this recovers the action on about half of them and is
    refused on the rest, which is the point of asking the pot at all.

    `room is None` -- no pot read -- emits nothing. A rule with no witness is
    a guess.
    """
    if not live:
        return [], None
    to_match = max(committed.values(), default=0.0)
    if to_match <= EPS:
        return [], None
    owed = [s for s in live
            if live.get(s) and s not in folded and s not in checked
            and committed.get(s, 0.0) + EPS < to_match]
    if not owed:
        return [], None
    need = sum(to_match - committed.get(s, 0.0) for s in owed)
    if room is None:
        return [], (f"{len(owed)} seat(s) still in at the close of {street} "
                    f"owe {need:g} BB between them, and no pot reading can "
                    f"say whether they paid it")
    if room + POT_SLACK < need:
        return [], (f"{len(owed)} seat(s) still in at the close of {street} "
                    f"owe {need:g} BB between them, which the pot cannot "
                    f"cover -- it holds {room:g} BB unaccounted for, so a "
                    f"recorded amount is wrong; calls not recorded")
    confidence = (CONF_ELIM_CALL_CONFIRMED if abs(room - need) <= POT_SLACK
                  else CONF_ELIM_CALL)
    out = []
    for seat in sorted(owed, key=walk.rank):
        committed[seat] = to_match
        out.append(Action(street=street, seq=0, seat=seat, kind="call",
                          amount=to_match, frame=frame, confidence=confidence,
                          order=_deduced_order(walk)))
    left = room - need
    note = (f"pot holds {left:g} BB more than the close of {street} accounts "
            f"for, so there was aggression nobody saw and these calls are "
            f"quoted too small" if left > POT_SLACK else None)
    return out, note


def _flush(actions: list[Action], pending: list[tuple[int, Action]],
           seq: int, walk: "_Walk") -> int:
    """Emit one frame's actions in betting order, and say how sure that is.

    The sort is stable, so two actions by the same seat keep the order they
    were detected in -- a stale check pill still follows the commitment it
    was read alongside.

    The order each action is stamped with is the honest part. Alone in its
    frame, nothing could have been confused with it, so the order is
    WITNESSED. Sharing a frame with others, the walk puts them in the one
    clockwise order the rules allow, which is INFERRED. Sharing it with a
    bet or a raise, a lap boundary may fall inside the frame and a seat the
    walk puts first might instead have been responding to the aggression, so
    it is AMBIGUOUS. Nothing downstream has to treat those three alike, and
    anything that needs to know who the aggressor was should not.

    The whole frame is ambiguous, not the part of it before the aggressor.
    Narrowing it that way looks right and is not: the aggressor's own place
    is in doubt too. Seat 8 bets 3 and seat 1 calls 3 in one frame, with the
    walk putting 8 first -- but "8 checks, 1 bets 3, 8 calls 3" fits the same
    pixels, the check being invisible, and then 8 is the caller and 1 the
    aggressor. A fold is no safer: a seat that folds cannot act twice, but its
    fold can fall on either side of the raise, having called or checked
    earlier unobserved. Once a raise is in the frame the only reading that
    does not require an unseen action is the walk's, and that is not evidence.
    """
    if not pending:
        return seq
    pending.sort(key=lambda x: x[0])
    if walk.cycle is None:
        how = ORDER_UNKNOWN
    elif len(pending) == 1:
        how = ORDER_WITNESSED
    elif any(a.kind in REOPENS for _, a in pending):
        how = ORDER_AMBIGUOUS
    else:
        how = ORDER_INFERRED
    for _, act in pending:
        act.seq = seq
        # An action that arrived already knowing how it was ordered keeps it:
        # a deduced one was never witnessed, so the group's verdict does not
        # apply to it. See _deduced_order.
        if act.order is None:
            act.order = how
        actions.append(act)
        seq += 1
    walk.advance_past(pending[-1][1].seat)
    return seq



def _corroborated_captions(tables) -> list[float | None]:
    """The Total Pot caption at each frame, but only values a second frame saw.

    `room` in `_eliminate_calls` is the caption minus the money the record
    accounts for, so a caption read an order of magnitude high hands it room
    for calls nobody made -- and because the room then merely EXCEEDS `need`
    rather than falling short of it, the calls are emitted at low confidence
    instead of being refused. Nothing checked that read (docs/stats.md 17.4
    left it open after the same fault was fixed on the money channel).

    The caption cannot be sanity-checked against `need`: that is the quantity
    it is being asked to police, and a test fitted to its own answer is not a
    test. So it is checked against itself. At 8 fps the caption holds a value
    for many consecutive frames, so a one-frame reading is OCR flicker and a
    real value is read at least twice; a value counts as confirmed when some
    other frame of the hand read within POT_SLACK of it.

    Confirmation is looked for across the WHOLE hand rather than only
    backwards, deliberately. The caption on a street-transition frame is the
    one moment it is certain to account for everything the street put in, which
    is why `reconstruct` reads it before closing the street; looking only
    backwards would drop it for being new and reinstate exactly the staleness
    that reading it there was meant to avoid.

    Returns, per frame, the last confirmed caption at or before it -- the same
    "last readable caption" the caller used to keep, with the unconfirmed reads
    taken out.
    """
    reads = [t.pot for t in tables]
    vals = sorted(v for v in reads if v is not None)
    out: list[float | None] = []
    seen: float | None = None
    for v in reads:
        if v is not None and (bisect_right(vals, v + POT_SLACK)
                              - bisect_left(vals, v - POT_SLACK)) >= 2:
            seen = v
        out.append(seen)
    return out

def reconstruct(tables, frames, table: TableId | None, *,
                button_seat: int | None = None,
                dealt_in: list[int] | None = None,
                stacks: dict[int, float] | None = None,
                pot: float | None = None,
                closed: bool = False
                ) -> tuple[list[Action], list[Gap]]:
    """Derive actions for one hand.

    `tables` are that hand's per-frame TableStates in order and `frames` their
    frame numbers. `button_seat` and `dealt_in` are what the blinds are
    derived from -- without them no post is recorded at all, since reading
    them off the chips does not work (see the module docstring).

    `closed` says this record witnessed the hand ENDING, which is what lets
    the last street's checks be deduced; without it the record may simply have
    run out of frames mid-street.

    Returns the actions and the gaps that could not be read.
    """
    actions: list[Action] = []
    gaps: list[Gap] = []
    if not tables:
        return actions, gaps

    seq = 0
    committed: dict[int, float] = {}      # seat -> chips in, this street
    live: dict[int, bool] = {}            # seat -> plate lit, last time it was judged
    street = street_of(len(tables[0].board))
    opened = False                        # has anyone voluntarily bet this street
    posted: set[str] = set()              # which blinds have been seen posted
    folded: set[int] = set()
    checked: set[int] = set()             # seats already recorded checking, this street
    acted: set[int] = set()               # seats seen acting at all, this street
    # Pot accounting, for _eliminate_calls. The antes are dead money that no
    # action will ever account for, and the blinds are not -- they are posts,
    # and they are in `committed`.
    # Last Total Pot caption that a second frame corroborated; see
    # _corroborated_captions for why an uncorroborated one is not asked.
    captions = _corroborated_captions(tables)
    pot_seen: float | None = None
    prior = 0.0                           # committed on streets already closed
    # Chips read off a seat that has already folded. In the pot, so the
    # accounting counts them; matched by nobody, so `committed` must not.
    after_fold: dict[int, float] = {}

    # The blinds, from the button rather than from the felt. Only when this
    # record actually contains the preflop: a fragment that starts on the flop
    # did not witness the blinds, and attributing them to it would put two
    # hands' posts in one record.
    # Betting order, from the button and the rules rather than from pixels.
    # `ring` is every seat dealt into the hand; the walk is restarted on each
    # street because the first to act moves (the blinds act last preflop and
    # first afterwards).
    ring = sorted(dealt_in or [])
    walk = _Walk(action_cycle(ring, button_seat, street))

    derived: dict[int, Action] = {}       # blind seat -> its derived post
    queried: set[int] = set()             # blind seats the chips contradicted
    stack_raw: dict[int, float] = {}      # seat -> last stack read, unconfirmed
    stack_at: dict[int, float] = {}       # seat -> last stack seen twice
    absorb: dict[int, float] = {}         # blind seat -> blind still to pay for
    behind: dict[int, float] = {}         # seat -> stack at the street's start
    if street == "preflop" and table is not None and table.bb:
        ring = sorted(dealt_in or [])
        sb_seat, bb_seat = blind_seats(button_seat, ring)
        if sb_seat is not None:
            for seat, amount, name in ((sb_seat, table.sb / table.bb, "sb"),
                                       (bb_seat, 1.0, "bb")):
                act = Action(street="preflop", seq=seq, seat=seat, kind="post",
                             amount=amount, frame=frames[0],
                             confidence=CONF_BLIND_DERIVED)
                actions.append(act)
                derived[seat] = act
                seq += 1
                # Seeding `committed` is half the point. It leaves `to_match`
                # at one big blind, so the first voluntary commitment is a
                # raise or a call rather than the `bet` that preflop poker
                # does not contain, and it stops a blind being counted twice
                # when its own chips are finally read.
                committed[seat] = amount
                posted.add(name)
                # If this record caught the deal, the blind has not left the
                # stack yet and the stack witness below will watch it go. That
                # drop is this post, already recorded, so it is absorbed
                # rather than counted a second time as a call.
                absorb[seat] = amount

    dead = 0.0
    if table is not None and table.bb and table.ante:
        dead = len(ring) * (table.ante / table.bb)

    def close(at_frame: int, swept: bool = True) -> None:
        """Everything the rules can deduce from a street having closed.

        `swept` says the caption on this frame has had this street's chips
        swept into it, which is true at a street TRANSITION -- the frame the
        next street's cards appear on is read after the sweep -- and not at the
        final close, which fires on the last frame of the record whether or not
        anything was swept there.
        """
        nonlocal seq
        found = _eliminate_checks(street, live, committed, folded, acted,
                                 checked, walk, at_frame, bool(derived))
        room = (None if pot_seen is None
                else pot_seen - (dead + prior + sum(committed.values())
                                 + sum(after_fold.values())))
        if room is not None and not swept and room < -POT_SLACK:
            # The caption counts what has been swept and not what is still in
            # front of a player (see _eliminate_calls), so at an unswept close
            # it is short of this street's chips by exactly what was subtracted
            # here. A negative room there is that, and not evidence that a
            # recorded amount is wrong -- the caption simply has not been asked
            # at a moment when it can answer. docs/stats.md section 9 counts
            # this refusing calls on 30 of 68 clean hands.
            room = None
        calls, note = _eliminate_calls(street, live, committed, folded,
                                       checked, walk, at_frame, room)
        if note:
            gaps.append(Gap(at_frame, at_frame, note))
        seq = _flush(actions, [(walk.rank(a.seat), a) for a in found + calls],
                     seq, walk)

    for idx, (t, frame) in enumerate(zip(tables, frames)):
        # Read before the close below, deliberately. The caption on the frame
        # the new street's cards appear on is the whole pot INCLUDING
        # everything the street just closed put in -- the chips have been
        # swept into the middle, which is the one moment the caption is
        # certain to account for all of it. Asking the previous frame instead
        # meant asking a caption that could be several frames stale, which
        # understates the room and refuses calls the money was there for.
        # Worth little in practice -- three more checks and one more call
        # across 248 hands -- so the staleness was not what the veto was
        # mostly refusing. Kept because it is the right caption to ask.
        pot_seen = captions[idx]
        now = street_of(len(t.board))
        if now != street:
            # Chips are swept into the middle between streets, so nothing
            # carries over. Starting clean is what keeps a new street's first
            # bet from reading as a raise over the last street's total.
            # The street has closed. Everyone still in it owed the same
            # amount, so whoever was never seen to act and owes nothing
            # checked, and whoever owes something called it -- see
            # _eliminate_checks and _eliminate_calls.
            close(frames[idx - 1] if idx else frame)
            prior += sum(committed.values()) + sum(after_fold.values())
            street, committed, opened = now, {}, False
            after_fold = {}
            checked = set()
            acted = set()
            behind = {}
            walk.restart(action_cycle(ring, button_seat, street))

        # Everything this frame shows, collected before any of it is emitted,
        # so the whole frame can be put in betting order at once.
        pending: list[tuple[int, Action]] = []

        for s in sorted(t.seats, key=lambda x: walk.rank(x.seat)):
            was_live = live.get(s.seat)
            if s.has_cards is not None:
                if was_live is True and s.has_cards is False:
                    pending.append((walk.rank(s.seat), Action(
                        street=street, seq=0, seat=s.seat, kind="fold",
                        frame=frame, confidence=(
                            CONF_CHIPS_AND_PILL if s.action == "fold" else CONF_DIM),
                    )))
                    folded.add(s.seat)
                    acted.add(s.seat)
                elif was_live is False and s.has_cards is True:
                    # Nobody comes back from a fold. Either the plate was
                    # misjudged or this seat index is being shared by two
                    # players, and both are worth saying out loud.
                    folded.discard(s.seat)
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} read as live again after folding"))
                live[s.seat] = s.has_cards

            # The stack is tracked every frame whether or not it is used, so
            # that the next drop is measured from a current baseline rather
            # than from wherever the chip label last happened to be readable.
            drop = _stack_drop(s, stack_raw, stack_at, absorb)
            before = committed.get(s.seat, 0.0)
            if s.stack is not None and s.seat not in behind:
                behind[s.seat] = s.stack

            if s.committed is not None:
                total, witness = s.committed, CONF_CHIPS
                # Both witnesses at once. They are reading different pixels
                # for one fact, so a disagreement is worth saying: it means
                # one of them is wrong and the amount cannot be trusted.
                if drop is not None and abs(before + drop - s.committed) > EPS:
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} chips say {s.committed:g} BB "
                                    f"in, stack says {before + drop:g} BB"))
            elif drop is not None:
                # The usual case, because the chip label is legible for 13.3%
                # of preflop seat-frames and the stack for 99.9%. A drop is an
                # INCREMENT, so it adds to what the seat was already in for.
                total, witness = before + drop, CONF_STACK
            else:
                continue

            # Cross-check a derived blind the first time its own chips are
            # read. Agreement is not expected often -- the chips are the thing
            # that was missing -- but a reading SMALLER than the blind that
            # seat is supposed to have posted means it is not that blind, so
            # the button or the dealt-in ring was wrong. That has to be
            # visible rather than averaged away, because it is the one failure
            # mode deriving the blinds introduces.
            post = derived.get(s.seat)
            if post is not None and post.amount is not None:
                if abs(total - post.amount) < EPS:
                    post.confidence = CONF_BLIND_CONFIRMED
                elif total + EPS < post.amount and s.seat not in queried:
                    queried.add(s.seat)
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} shows {total:g} BB "
                                    f"where the button puts a "
                                    f"{post.amount:g} BB blind"))

            if total <= before + EPS:
                committed[s.seat] = max(before, total)
                continue

            # The seat put chips in. What KIND depends on what it had to match.
            # A FOLDED seat's chips stay in the pot but match nobody: the
            # amount to call is set by the players still in the hand. Counting
            # them was how one misread turned into a whole hand of nonsense --
            # see the folded branch below.
            to_match = max([v for k, v in committed.items()
                            if k != s.seat and k not in folded], default=0.0)
            # Classified without side effects. `opened` used to be set right
            # here, which meant an action the checks below went on to REJECT
            # still told every later action that the betting was open -- so a
            # 2 BB opening bet behind a refused 2500 BB label came out as a
            # raise. The flag is set at the append, where the action is real.
            blind = (_blind_kind(total, table, posted)
                     if street == "preflop" and not opened else None)
            opens = False
            if blind:
                kind = blind
            elif not opened and to_match <= EPS:
                kind, opens = "bet", True
            elif total <= to_match + EPS:
                kind = "call"
            else:
                kind, opens = "raise", True

            # GG's own label wins over the inference when both are present --
            # it knows whether a matching amount was a call or an all-in.
            named = s.action if s.action in ("bet", "raise", "call", "allin") else None
            confidence = witness
            if named:
                kind, confidence = named, CONF_CHIPS_AND_PILL

            # Table stakes: a seat cannot put in more than it brought to the
            # street. Nothing enforced that, and both witnesses produced
            # commitments that broke it -- a 1754.5 BB raise from a 199.2 BB
            # stack read off a falling stack, and a 578.0 BB raise from an
            # 84.7 BB stack read off a chip label, which predates the stack
            # witness entirely. One bad digit does this, and the amount then
            # poisons `to_match` for every seat after it.
            #
            # The ceiling is the stack at the start of this street plus any
            # blind already out of it, since `committed` resets per street.
            # Rejected rather than clamped: a number known to be wrong should
            # not be replaced by a guess, and the seat keeps its old
            # `committed` so the rest of the street still classifies.
            room = (stacks or {}).get(s.seat, behind.get(s.seat))
            if room is not None:
                post_out = derived[s.seat].amount if s.seat in derived else 0.0
                if total > room + (post_out or 0.0) + EPS:
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} cannot be in for "
                                    f"{total:g} BB with {room:g} BB behind; "
                                    f"{kind} not recorded"))
                    continue
            # The pot is a second, independent ceiling, and the one witness a
            # misread bet cannot influence: no single seat can be in for more
            # than the largest pot the hand ever showed. Table stakes alone
            # does not catch these -- a 260 BB raise from a 200 BB stack is
            # legal and was recorded in a hand whose pot never read above
            # 5.8 BB.
            #
            # This used to justify itself by saying the caption "counts the
            # live bets". It does not: posted blinds are counted from the deal
            # but voluntary bets are not counted until the street is swept
            # (46 of 61 hands' first caption lands on dealt*ante + sb + bb).
            # The hand's MAXIMUM is used below partly for that reason -- by the
            # end of a hand most streets have been swept into it.
            #
            # Measured over recording A, 300s: seven actions break it, and
            # they carry the WHOLE of the money error. Total recorded
            # commitments against total pot goes 1.43x -> 0.96x. Three are
            # gross (260 vs 5.8, 150 vs 28.5, 56 vs 8.6) and the rest are
            # near the line, where the pot is the likelier misread; those are
            # reported rather than kept, because two witnesses disagreeing is
            # exactly what `partial` is for.
            #
            # The hand's MAXIMUM pot reading is used, which is the most
            # generous bound available and so the least likely to reject a
            # real bet.
            #
            # HOW OFTEN THIS FIRES, AND WHAT IT IS NOT. The sum version below
            # objects on 51 of 68 clean hands at 8 fps, which is far too many
            # to be rare OCR damage, so four explanations were tested. All four
            # are refuted, and they are written down so nobody re-runs them:
            #
            #  * the antes counted twice. The caption contains antes AND
            #    posted blinds, `dead` is the antes only and the blinds live in
            #    `committed`, so nothing is doubled. The overshoot is also the
            #    wrong size: median 2.30 BB against 1.80 BB of dead money, a
            #    ratio of 1.33 rather than the 1.00 a double-count gives.
            #  * hands that end preflop, whose bets are never swept into any
            #    caption. It fires on 64% of those against 81% of hands that
            #    saw a flop -- the wrong way round.
            #  * a hand's LAST street, for the same sweep reason. Firings split
            #    704 on the last street to 722 on earlier ones.
            #  * one or two gross misreads carrying it. The distribution is not
            #    like that: 18 of 51 hands overshoot by LESS than their own
            #    dead money and 19 by more than 4 BB.
            #
            # What is left is that the recorded amounts really do exceed the
            # pot, i.e. this veto is working and the fault is upstream in
            # reading the bet label and the stack. That agrees with what the
            # rest of the file measures -- the chip label is legible on 13.3%
            # of preflop seat-frames -- and it means the way to recover these
            # hands is better amounts, not a looser ceiling. Do not widen
            # POT_SLACK to make the number go down.
            if pot is not None and total > pot + EPS:
                gaps.append(Gap(frame, frame,
                                f"seat {s.seat} cannot be in for {total:g} BB "
                                f"when the pot never read above {pot:g} BB; "
                                f"{kind} not recorded"))
                continue
            # The same witness, read tighter. The ceiling above asks whether
            # ONE seat can be in for this much; the pot bounds what every
            # seat is in for ADDED UP, because the caption counts them all.
            # That is the binding constraint and nothing was applying it:
            # measured on one video, 9 of 33 hands record more money than
            # their pot ever showed while no single action breaks the
            # per-action ceiling, the worst by 43.9 BB in a 232.5 BB pot.
            #
            # It is what blocks the calls the rules require from being
            # recorded -- _eliminate_calls asks the pot for room and finds
            # none, 17 street closes on that video, four of them with the
            # recorded money already OVER the pot. So an inflated amount does
            # not merely sit there being wrong; it suppresses the real action
            # behind it.
            #
            # The hand's maximum pot is used rather than the caption standing
            # at this frame. That was a guess about animation lag and it is
            # now measured, and right for a better reason: the caption
            # UNDER-REPORTS mid-street. Over 939 recorded commitments across
            # three videos, the money accounted for up to and including each
            # one is covered by the caption on its own frame 76.9% of the
            # time, by any caption within three frames after it 79.4%, and by
            # the hand's maximum 98.5%. Three frames is well past any
            # animation, so this is not lag -- GG's Total Pot does not count
            # the chips still sitting in front of players until the street
            # ends and they are swept in. Checking against the standing
            # caption would therefore refuse about a quarter of real
            # commitments. It is the right witness at a street CLOSE, where
            # the sweep has happened, and `close` asks it there.
            # Dead money counts: the antes are in the pot and no action will
            # ever account for them.
            if pot is not None:
                running = (dead + prior + sum(committed.values())
                           + sum(after_fold.values())
                           - committed.get(s.seat, 0.0) + total)
                if running > pot + POT_SLACK:
                    # Something recorded on this street is wrong, and the
                    # arriving action is not automatically it. An OCR error in
                    # a stack or a chip label inflates by DIGITS, so the wrong
                    # number is the big one -- while a 1 BB limp is the
                    # smallest bet the game allows and cannot be an inflation
                    # of anything. Blaming whichever action happened to arrive
                    # last threw away four real ones on one video, including a
                    # 1 BB call rejected because a 9 BB raise before it was
                    # misread: the fake action survived and the real one did
                    # not.
                    #
                    # So only the largest commitment on the street is refused.
                    # A smaller one is recorded and the street is reported as
                    # not adding up, which is what stops _eliminate_calls
                    # deducing anything from a `to_match` that cannot be
                    # trusted.
                    biggest = max([v for k, v in committed.items()
                                   if k != s.seat], default=0.0)
                    if total >= biggest:
                        gaps.append(Gap(frame, frame,
                                        f"seat {s.seat} in for {total:g} BB "
                                        f"puts {running:.1f} BB on the felt "
                                        f"in a pot that never read above "
                                        f"{pot:g} BB; {kind} not recorded"))
                        continue
                    gaps.append(Gap(frame, frame,
                                    f"{street} holds {running:.1f} BB against "
                                    f"a pot that never read above {pot:g} BB, "
                                    f"so a larger amount than seat {s.seat}'s "
                                    f"{total:g} BB is misread"))
            if s.seat in folded:
                # Chips from a seat already out of the hand. Reported, and
                # kept OUT of `committed`, which is the amount other seats
                # have to match. Writing it there -- which this did, even
                # while saying the action was "not recorded" -- let a single
                # misread poison the whole street: one 2500 BB raise read off
                # a folded seat put `to_match` at 2500, after which the rules
                # wanted 9998 BB of calls and every pot check in the hand
                # failed. 130 of 182 vetoed street closes across three videos
                # were this, with shortfalls to 14257 BB.
                #
                # It is kept in `after_fold` instead, which the pot accounting
                # does count -- the money really is in the middle -- and
                # which also stops the gap being re-reported on every
                # following frame.
                if abs(after_fold.get(s.seat, 0.0) - total) > EPS:
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} committed chips after "
                                    f"folding; {kind} {total:g} BB not "
                                    f"recorded"))
                after_fold[s.seat] = total
                continue
            pending.append((walk.rank(s.seat), Action(
                street=street, seq=0, seat=s.seat, kind=kind,
                # The amount a seat is in FOR on this street, not the increment:
                # that is how a raise is quoted, and it is what was measured.
                amount=total, frame=frame, confidence=confidence,
            )))
            acted.add(s.seat)
            committed[s.seat] = total
            opened = opened or opens

        # A check moves no chips and does not dim the plate, so the transient
        # label is the only thing that can ever show one.
        #
        # Once per seat per street, which is all the rules allow: a seat that
        # has checked cannot check again on that street, because the only way
        # it acts again is someone betting behind it, and then it is facing a
        # bet. The guard used to key on the frame as well, which only
        # suppressed a duplicate WITHIN one frame -- so a pill still legible
        # across N frames emitted N checks, and the count scaled with the
        # sampling rate while the information did not. Measured on one 600s
        # span: 22 raw preflop checks at 8 fps collapse to 5 distinct
        # seat-streets (3, 5, 11, 22 raw at 1, 2, 4, 8 fps for the same 5).
        for s in sorted(t.seats, key=lambda x: walk.rank(x.seat)):
            if s.action != "check" or s.seat in checked:
                continue
            checked.add(s.seat)
            acted.add(s.seat)
            pending.append((walk.rank(s.seat), Action(
                street=street, seq=0, seat=s.seat, kind="check",
                frame=frame, confidence=CONF_PILL_ONLY,
            )))

        seq = _flush(actions, pending, seq, walk)

        if idx and frames[idx] - frames[idx - 1] > 1:
            gaps.append(Gap(frames[idx - 1], frames[idx],
                            "frames not sampled; actions inside are unobserved"))

    # The final street closed only if this record actually saw the hand end.
    # A street TRANSITION proves the street before it closed -- the next
    # street's cards are on the board. Running out of frames proves nothing,
    # and eliminating checks there would invent them for a street still in
    # progress.
    if closed:
        close(frames[-1], swept=False)

    if len(frames) > 1:
        gaps.append(Gap(frames[0], frames[-1],
                        f"sampled at {len(frames)} frames over "
                        f"{frames[-1] - frames[0] + 1}; order within a frame is not observed"))
    return actions, gaps
