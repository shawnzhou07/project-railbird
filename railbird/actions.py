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
3. The action pill. Transient -- caught in 22 of 60 frames -- so it cannot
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
# A blind nobody was seen to post. The rules guarantee it happened; what can
# be wrong is WHO, so this is the reliability of the button read (95-98%) and
# of the dealt-in ring under it, not of any pixel at the seat itself.
CONF_BLIND_DERIVED = 0.8
CONF_BLIND_CONFIRMED = 0.95    # and then the chips showed the same amount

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


def reconstruct(tables, frames, table: TableId | None, *,
                button_seat: int | None = None,
                dealt_in: list[int] | None = None) -> tuple[list[Action], list[Gap]]:
    """Derive actions for one hand.

    `tables` are that hand's per-frame TableStates in order and `frames` their
    frame numbers. `button_seat` and `dealt_in` are what the blinds are
    derived from -- without them no post is recorded at all, since reading
    them off the chips does not work (see the module docstring).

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

    # The blinds, from the button rather than from the felt. Only when this
    # record actually contains the preflop: a fragment that starts on the flop
    # did not witness the blinds, and attributing them to it would put two
    # hands' posts in one record.
    derived: dict[int, Action] = {}       # blind seat -> its derived post
    queried: set[int] = set()             # blind seats the chips contradicted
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

    for idx, (t, frame) in enumerate(zip(tables, frames)):
        now = street_of(len(t.board))
        if now != street:
            # Chips are swept into the middle between streets, so nothing
            # carries over. Starting clean is what keeps a new street's first
            # bet from reading as a raise over the last street's total.
            street, committed, opened = now, {}, False
            checked = set()

        for s in sorted(t.seats, key=lambda x: x.seat):
            was_live = live.get(s.seat)
            if s.has_cards is not None:
                if was_live is True and s.has_cards is False:
                    actions.append(Action(
                        street=street, seq=seq, seat=s.seat, kind="fold",
                        frame=frame, confidence=(
                            CONF_CHIPS_AND_PILL if s.action == "fold" else CONF_DIM),
                    ))
                    seq += 1
                    folded.add(s.seat)
                elif was_live is False and s.has_cards is True:
                    # Nobody comes back from a fold. Either the plate was
                    # misjudged or this seat index is being shared by two
                    # players, and both are worth saying out loud.
                    folded.discard(s.seat)
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} read as live again after folding"))
                live[s.seat] = s.has_cards

            if s.committed is None:
                continue
            before = committed.get(s.seat, 0.0)

            # Cross-check a derived blind the first time its own chips are
            # read. Agreement is not expected often -- the chips are the thing
            # that was missing -- but a reading SMALLER than the blind that
            # seat is supposed to have posted means it is not that blind, so
            # the button or the dealt-in ring was wrong. That has to be
            # visible rather than averaged away, because it is the one failure
            # mode deriving the blinds introduces.
            post = derived.get(s.seat)
            if post is not None and post.amount is not None:
                if abs(s.committed - post.amount) < EPS:
                    post.confidence = CONF_BLIND_CONFIRMED
                elif s.committed + EPS < post.amount and s.seat not in queried:
                    queried.add(s.seat)
                    gaps.append(Gap(frame, frame,
                                    f"seat {s.seat} shows {s.committed:g} BB "
                                    f"where the button puts a "
                                    f"{post.amount:g} BB blind"))

            if s.committed <= before + EPS:
                committed[s.seat] = max(before, s.committed)
                continue

            # The seat put chips in. What KIND depends on what it had to match.
            to_match = max([v for k, v in committed.items() if k != s.seat],
                           default=0.0)
            blind = (_blind_kind(s.committed, table, posted)
                     if street == "preflop" and not opened else None)
            if blind:
                kind = blind
            elif not opened and to_match <= EPS:
                kind, opened = "bet", True
            elif s.committed <= to_match + EPS:
                kind = "call"
            else:
                kind, opened = "raise", True

            # GG's own label wins over the inference when both are present --
            # it knows whether a matching amount was a call or an all-in.
            named = s.action if s.action in ("bet", "raise", "call", "allin") else None
            confidence = CONF_CHIPS
            if named:
                kind, confidence = named, CONF_CHIPS_AND_PILL

            if s.seat in folded:
                gaps.append(Gap(frame, frame,
                                f"seat {s.seat} committed chips after folding; "
                                f"{kind} {s.committed:g} BB not recorded"))
                committed[s.seat] = s.committed
                continue
            actions.append(Action(
                street=street, seq=seq, seat=s.seat, kind=kind,
                # The amount a seat is in FOR on this street, not the increment:
                # that is how a raise is quoted, and it is what was measured.
                amount=s.committed, frame=frame, confidence=confidence,
            ))
            seq += 1
            committed[s.seat] = s.committed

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
        for s in sorted(t.seats, key=lambda x: x.seat):
            if s.action != "check" or s.seat in checked:
                continue
            checked.add(s.seat)
            actions.append(Action(
                street=street, seq=seq, seat=s.seat, kind="check",
                frame=frame, confidence=CONF_PILL_ONLY,
            ))
            seq += 1

        if idx and frames[idx] - frames[idx - 1] > 1:
            gaps.append(Gap(frames[idx - 1], frames[idx],
                            "frames not sampled; actions inside are unobserved"))

    if len(frames) > 1:
        gaps.append(Gap(frames[0], frames[-1],
                        f"sampled at {len(frames)} frames over "
                        f"{frames[-1] - frames[0] + 1}; order within a frame is not observed"))
    return actions, gaps
