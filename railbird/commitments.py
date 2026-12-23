"""Preflop commitments read from STACK sizes rather than action badges.

A second, independent channel for the same facts actions.py derives, and a
much wider one. The two share no pixels: this reads the stack number beside
each seat, that reads the badge GG paints when someone acts.

WHY IT EXISTS
-------------
The badge is transient. GG paints "CALL" or "RAISE TO 3.5" for a second or
two, so at 2 fps a badge can fall entirely between samples, and the label is
unreadable on roughly 60% of lit seat-frames even when caught. Everything
downstream inherits that: `actions` is a lower bound rather than a
transcript, which is why docs/stats.md blocks 3bet, RFI, cold call and the
rest of the preflop battery.

Stack text is the opposite. It is painted continuously for every seated
player, all hand long, and it is read on 97.6% of a seat's frames (median;
99.5% of seat-hands get at least one read). So instead of catching an action
in flight, the commitment is recovered by arithmetic:

    stack falls by X over preflop  ->  that seat put X in

which yields the amount, and -- from the frame the fall happened -- the order
too.

MEASURED, three videos, 183 clean hands
---------------------------------------
Per-seat net drop (first read minus last, preflop only) summed against the
pot, with the right target per hand shape (see `pot_target`):

    estimator                        reconciles within 0.6 BB
    net (first - last)                67/182 = 36.8%   median gap +0.00 BB
    first - minimum                   23/182 = 24.7%
    median of first 3 - last 3        24/182 = 25.8%

`net` wins and is unbiased -- the median error is zero, so this is the right
quantity with noise around it, not an approximation. The robust-endpoint
variants lose because a seat's first frames may ALREADY contain a
commitment, so smoothing the endpoints destroys signal.

The cap on yield is noise, not bias: 31% of seat-hands contain a mid-hand
RISE, which a stack cannot do, and with nine seats a hand needs nearly all of
them clean. Filtering the series lifts it:

    filter                           reconciles
    none                              67/182 = 36.8%
    median-3 only                     67/182 = 36.8%
    monotone only                     49/182 = 26.9%   (worse than none)
    median-3 then monotone            86/182 = 47.3%
    median-5 then monotone            61/182 = 33.5%

Order matters and width matters, for reasons rather than by luck. Monotone
alone is worse than nothing because a spike makes it discard every later
read; killing the spike first leaves the staircase intact. Width 5 is worse
than width 3 because it smooths across a genuine step -- an action -- and
erases the very fall being measured. Mode-of-3 ties median-3 exactly
(86/182); median is kept for having no tie-break.

So this channel delivers 86 of 183 clean hands against the badge channel's
26, and 24 observable 3bets against 5.

WHAT IT CANNOT DO
-----------------
It sees money, not intent. A seat that calls and a seat that raises to the
same number are identical in a stack reading, so the RUNGS (distinct
commitment levels) give how many raises there were while attribution needs
the timing: everyone on a rung got there by matching except whoever got there
first. That claim agrees with the badge channel on 56 of 68 checkable hands
(82.4%), and the badge channel is itself a lower bound, so some of the 12
disagreements are its errors rather than this one's.

It is also silent on checks and folds, which move no chips. Those stay with
actions.py and its elimination rules.

NOT A REPLACEMENT
-----------------
Nothing here overwrites `Hand.actions`. The two channels are kept apart on
purpose so they can disagree visibly and so a stat can say which one it
rests on -- the whole point of `order` on an Action is that provenance
travels with the claim. This module reports; actions.py still witnesses.
"""

from __future__ import annotations

import itertools
import statistics

from .model import (Commitments, RungRaiser, SeatCheck, SeatCommitment,
                    Step)

# BB. Two commitments this close are the same rung, and a fall smaller than
# this is noise rather than money. One tenth of a big blind is below the
# smallest real bet increment at any stake in this corpus.
RUNG_TOL = 0.25

# BB. How far the summed commitments may sit from the pot caption and still
# count as reconciled. The caption is itself OCR; actions.POT_SLACK is 0.3 for
# the same reason, and this is looser because it bounds a SUM over up to nine
# seats rather than one amount.
POT_SLACK = 0.6

# How many seats may be put back in one hand before the hand itself is the
# thing in doubt. Two is already a lot -- 162 impossible seats fall across 149
# overshooting hands, so most of those hands hold one -- and a hand where
# three stacks are each reading more than the whole pot is not a hand with
# three bad reads, it is a record this channel has misunderstood.
MAX_CAPPED = 2

# BB. A stack read at or below this is an EMPTY plate rather than a short
# stack: GG paints no chips for a seat that has stood up or been sat out,
# and the smallest live stack at these stakes is orders of magnitude above
# it. A real all-in leaves the seat with nothing too -- which is why what is
# recorded off this is a candidate and not a verdict.
BLANK = 0.05

# How many frames into the span a seat's first stack read may land before
# the fall measured from it is a fall from an unknown opening. Two is the
# smallest number that tolerates the plate not being read on the very first
# frame; past that the chips may already be out when the seat is first seen.
LATE_OPEN = 2

# Width of the spike filter. Measured against 5, which is worse: a 5-wide
# window spans a genuine step and smooths away the fall being measured.
SMOOTH_WIDTH = 3

# The amber action pill: seats.CLASS_PASSIVE. Mirrored rather than imported
# because seats.py pulls in OpenCV and this module is pure arithmetic over
# frame states -- tests/test_commitments.py pins the two strings equal, so the
# copy cannot drift.
PASSIVE = "passive"

# How many stack reads a seat needs on one round before a flat series counts
# as "this seat was watched and put nothing in" rather than "nothing was seen".
# Two is the minimum that can distinguish a reading from a run of them, and it
# is the same floor `_street` already applies before it will measure a fall.
CHECK_MIN_READS = 2

# The rate this channel reads stacks at, independent of INGEST_FPS.
#
# Both filters above are specified in SAMPLES and were measured at 2 fps, so
# they are really specified in time and only looked rate-free while there was
# one rate. When INGEST_FPS went 2 -> 8 for the order channel, feeding this one
# the same 8 fps dropped reconciliation from 34 of 72 clean hands to 20 of 68
# -- a regression caused purely by sample count. `monotone` keeps a running
# floor and discards everything above it, so four times the samples is four
# times the chances for one spuriously-low read to set the floor too low and
# throw away every genuine value after it; and a 3-wide median spans 0.375s at
# 8 fps where it was sized at 1.5s.
#
# The fix is to decimate rather than to re-tune, because the two channels want
# different rates for a real reason. The order channel reads TRANSIENT events
# -- a badge that is painted and then gone -- and needs every frame it can get.
# This channel reads PERSISTENT state: committed chips sit on the felt for the
# whole street, so sampling them faster adds no information, only noise. So it
# is held at the rate it was measured and validated at, and raising INGEST_FPS
# further will not quietly degrade it again.
STACK_FPS = 2.0

# Street names, in order, keyed by how many board cards are showing. The
# board length IS the street boundary -- that is the whole reason the channel
# can run postflop without any new detector.
BY_BOARD = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
STREETS = ("preflop", "flop", "turn", "river")

TARGET_OPENS = ("the caption on the next street's first frame, less this "
                "street's own opening caption")
TARGET_LAST = ("the largest caption on this street, less its opening caption "
               "(no later street inflates it)")

TARGET_FLOP = "the caption the flop street opened on"
TARGET_FINAL = "the hand's largest caption (it ended preflop)"

AGGRESSOR_SOLE = "sole"          # one seat alone on the top rung
AGGRESSOR_EARLIEST = "earliest"  # several matched; this one got there first


def smooth(values: list[float], width: int = SMOOTH_WIDTH) -> list[float]:
    """Replace each interior value with the median of its window.

    Kills an isolated misread -- 100, 100, 8300, 97, 97 -- without touching
    the staircase. The endpoints are left alone deliberately: they are the
    two values the commitment is computed from, and there is no window on
    the outside of them to vote with.
    """
    if len(values) < width or width < 3:
        return list(values)
    half = width // 2
    out = list(values[:half])
    for i in range(half, len(values) - half):
        out.append(statistics.median(values[i - half:i + half + 1]))
    out.extend(values[len(values) - half:])
    return out


def monotone_keep(values: list[float], tol: float = RUNG_TOL) -> list[int]:
    """Which indices `monotone` keeps.

    Split out from `monotone` because the trajectory needs the FRAME each
    surviving read came from, and filtering the values alone throws the
    frames away. Same walk, same tolerance, one source of truth.
    """
    keep: list[int] = []
    floor: float | None = None
    for i, v in enumerate(values):
        if floor is None or v <= floor + tol:
            keep.append(i)
            floor = v if floor is None else min(floor, v)
    return keep or list(range(len(values)))


def monotone(values: list[float], tol: float = RUNG_TOL) -> list[float]:
    """Drop any value that rises above the running minimum.

    Within preflop a stack only falls: chips go out and nothing comes back
    until the pot is awarded. So a rise is a misread by definition, and this
    is a rule of the game rather than a smoothing choice.
    """
    return [values[i] for i in monotone_keep(values, tol)]


def trajectory(pairs: list[tuple[int, float]],
               tol: float = RUNG_TOL) -> list[Step]:
    """The levels a seat passed through, from its filtered (frame, stack) reads.

    A step is recorded where the stack has fallen another `tol` below every
    level already recorded, and it carries the FIRST frame that showed the
    new level -- which is what orders one seat's raise against another's.
    Reads between two steps are the seat sitting at a level, and they are not
    steps of their own.

    The levels are cumulative commitments, i.e. falls from the first read, so
    they are on the same scale as `SeatCommitment.amount` and the last one
    equals it whenever the last read is the lowest (which `monotone` makes
    true).
    """
    if not pairs:
        return []
    base = pairs[0][1]
    out: list[Step] = []
    level = 0.0
    for frame, v in pairs[1:]:
        here = base - v
        if here > level + tol:
            out.append(Step(frame=frame, amount=round(here, 4)))
            level = here
    return out


def rungs(amounts: list[float], tol: float = RUNG_TOL) -> list[list[float]]:
    """Cluster commitments into the betting levels that produced them.

    Every seat still in at the end of a betting round has matched the same
    amount, and every seat that folded stopped at the level it faced. So the
    distinct levels ARE the rungs of the ladder: {1, 3, 3, 9, 9} is a limp at
    one big blind, an open to 3 and a 3bet to 9.
    """
    out: list[list[float]] = []
    for v in sorted(amounts):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return out


def _series(tables, frames, seat: int) -> list[tuple[int, float]]:
    """This seat's (frame, stack) reads, in order, skipping unread frames."""
    out = []
    for frame, t in zip(frames, tables):
        for s in t.seats:
            if s.seat == seat and s.stack is not None:
                out.append((frame, s.stack))
                break
    return out


def witnessed_checks(tables, frames) -> list[SeatCheck]:
    """Seats seen taking no action over these frames. See model.SeatCheck.

    This is the only thing in the money channel that is not arithmetic over
    stack sizes, and it exists because the arithmetic has one blind spot: a
    round where nobody bet reconciles against the pot caption whether every
    seat was read or none of them was. Zero money in, zero money expected,
    nothing to check. So a check there has to be OBSERVED, and there are two
    independent observations of it on the felt:

      * the AMBER action pill, which says this seat acted passively. Postflop
        on a round nobody bet there is nothing to call and nothing to post, so
        amber is a check and nothing else. The pill's COLOUR is readable far
        more often than its word -- the word reaches the matcher on about 60%
        of badge reads -- which is why the colour is what this leans on.
      * a stack that was READ repeatedly and never moved, with chips still
        behind it. A seat all-in from an earlier street has no turn and checks
        nothing, so a stack at zero is excluded rather than counted.

    Either one alone is enough, and the basis is recorded so a later reader
    can tell which, but both require the plate to have been SEEN holding
    cards: a seat that folded earlier or was never dealt in does not check.

    Trailing `has_cards` False reads are ignored on purpose. The river span
    runs to the end of the record, so it includes the muck and the sweep, and
    vetoing on a False there would cost every river witness. A False read
    BEFORE the last frame the seat was seen holding cards is a different
    thing -- the seat was gone while the betting was still going -- and it
    does veto.
    """
    out: list[SeatCheck] = []
    for seat in sorted({s.seat for t in tables for s in t.seats}):
        cards: list[bool] = []
        amber = False
        for t in tables:
            for s in t.seats:
                if s.seat != seat:
                    continue
                if s.has_cards is not None:
                    cards.append(s.has_cards)
                if getattr(s, "action_class", None) == PASSIVE:
                    amber = True
                break
        if True not in cards:
            continue                    # never seen holding cards
        if False in cards[:_last(cards)]:
            continue                    # gone while the round was still live
        raw = _series(tables, frames, seat)
        money = _flat(raw)
        if not (money or amber):
            continue
        basis = "both" if money and amber else ("money" if money else "badge")
        out.append(SeatCheck(seat=seat, basis=basis, frames_read=len(raw)))
    return out


def chips_seen(tables) -> dict[int, tuple[float, int]]:
    """Per seat, the largest chip label read in front of it, and how many.

    The money channel measures a stack FALL. This is the same money read from
    the other side -- the white "N BB" label bets.py reads off the felt beside
    the seat -- and it shares no pixels with the stack text, so the two are
    independent witnesses of one quantity.

    It is the largest rather than the last because committed chips sit in
    front of a seat until the street is swept, so any frame of the street can
    carry the completed amount while a late frame may already be post-sweep
    (frame.py, `centre_pile`). It includes any blind posted before the span
    opened, which `amount` does not: as a CEILING on the stack fall that is
    the safe direction.

    Recorded, not yet acted on. Whether it is read often enough to be worth
    capping a stack with is an empirical question and is being measured --
    see scripts/overshoot_variants.py.
    """
    out: dict[int, tuple[float, int]] = {}
    for t in tables:
        for s in t.seats:
            if s.committed is None:
                continue
            best, n = out.get(s.seat, (0.0, 0))
            out[s.seat] = (max(best, s.committed), n + 1)
    return out


def last_live_frame(tables, frames) -> dict[int, int]:
    """Per seat, the last frame it was READ holding cards.

    The documented cause of the pot overshoot is a seat standing up or sitting
    out mid-hand: its plate collapses to zero and the stack channel reads a
    ~200 BB shove. The collapse happens after the cards are gone, so the last
    frame the plate was seen lit bounds the frames in which this seat could
    still have put chips in.

    The LAST True rather than the first False on purpose: a plate judged dark
    for one frame in the middle is a detector miss, and cutting there would
    throw away real money. Only reads after the final sighting are in
    question.
    """
    out: dict[int, int] = {}
    for frame, t in zip(frames, tables):
        for s in t.seats:
            if s.has_cards:
                out[s.seat] = frame
    return out


def _last(cards: list[bool]) -> int:
    """Index of the last True in a seat's has_cards reads."""
    return max(i for i, v in enumerate(cards) if v)


def _flat(raw: list[tuple[int, float]]) -> bool:
    """Was this stack watched long enough to say it never moved.

    Filtered exactly as `_street` filters a stack it is measuring a fall from,
    so the two cannot disagree about whether a seat put money in: a seat this
    calls flat is a seat `_street` leaves out of `Commitments.seats`.
    """
    if len(raw) < CHECK_MIN_READS:
        return False
    smoothed = smooth([v for _, v in raw])
    pairs = [smoothed[i] for i in monotone_keep(smoothed)]
    if len(pairs) < 2:
        return False
    return pairs[0] - pairs[-1] <= RUNG_TOL and pairs[-1] > RUNG_TOL


def preflop_span(tables, frames, start: int = 0, base: float = 0.0):
    """The frames before any board card, and the pot target after them.

    The target depends on the hand's shape, because the caption is exact only
    just AFTER a street is swept (measured: see the note on `centre_pile` in
    frame.py, and actions.py). A hand that saw a flop has its preflop pot
    standing on that first flop frame. A hand that ended preflop never shows
    one -- but it has no later street to inflate the caption either, so the
    largest caption in the record IS the preflop pot, read at the moment the
    chips were swept to award it.

    `start` drops the frames before this hand's own deal (see `deal_index`).
    It matters for the second target and not the first: the largest caption in
    a record that opens on the PREVIOUS hand's sweep is that hand's pot being
    awarded, which is both larger than anything this hand will hold and no
    statement about it at all.

    Neither target is one frame's reading, because the caption is OCR and some
    of it is badly wrong: measured over the corpus, single-raised pots have a
    median of 16.6 BB and a mean of 277.91, which is a decimal point lost on a
    few per cent of reads rather than noise on all of them. So each target is
    corroborated -- see `_flop_target` and `_final_target`.
    """
    pre_t, pre_f = [], []
    for i, (frame, t) in enumerate(zip(frames[start:], tables[start:]),
                                   start=start):
        if t.board:
            return (pre_t, pre_f, _flop_target(tables, i, base),
                    TARGET_FLOP)
        pre_t.append(t)
        pre_f.append(frame)
    return (pre_t, pre_f,
            _final_target([t.pot for t in tables[start:] if t.pot is not None],
                          base),
            TARGET_FINAL)


def plateau(tables) -> float | None:
    """The caption these frames agree on, or None if none of them read.

    The caption counts chips that have been SWEPT and not those still in front
    of a player (docs/stats.md section 9), so within one street it does not
    move: it holds everything the earlier streets put in, from the moment this
    street's cards land until this street is swept in its turn. That is a
    plateau dozens of frames long, not a single reading, and the median of it
    is what a caption read an order of magnitude high loses to.

    Which matters twice over postflop, where a street is bounded by two
    captions and each one is also the neighbouring street's bound.
    """
    pots = [t.pot for t in tables if t.pot is not None]
    return statistics.median(pots) if pots else None


def _flop_street(tables, flop: int) -> list:
    """The frames showing this hand's flop, from the first one."""
    street = []
    for t in tables[flop:]:
        if len(t.board) > 3:
            break
        street.append(t)
    return street


def _flop_target(tables, flop: int, base: float = 0.0) -> float | None:
    """The preflop pot: the caption the flop street OPENED on.

    MEASURED, 70 recordings: this was the street's median, and that is the
    single biggest thing that was wrong with the money check. 909 of 2702
    clean hands reconciled against it; against the opening caption, 1011 --
    117 hands won for 15 lost, and 2105 -> 2285 over everything parsed.

    Why the median is wrong, in `frame.py`'s own words: GG's Total Pot
    leaves out chips sitting in front of players until the street ends and
    they are SWEPT in. So a flop street's caption grows by a whole street
    partway through itself, while the board still reads three cards --
    average across that and the preflop target is too high by the flop's
    betting. The corpus showed it plainly once it was asked: hands checked
    against a flop caption hold a median 119 frames of flop when they come
    up short against 98 when they reconcile, and the shortfall is a median
    51% of the pot, which is a street rather than a misread digit.

    The street's caption never FALLS -- chips only arrive -- so its smallest
    reading is what the middle held when the flop was dealt. Two guards
    against a caption misread low, which is the only way this loses a hand:
    the reading must be corroborated by a second frame within POT_SLACK, the
    standard `_final_target` holds the award caption to, and it cannot sit
    below what the pot already held at the deal.
    """
    return _opening_pot(_flop_street(tables, flop), base)


def _opening_pot(tables, base: float = 0.0) -> float | None:
    """The smallest corroborated caption on a street, at or above `base`."""
    pots = sorted(t.pot for t in tables if t.pot is not None)
    live = [v for v in pots if v >= base - POT_SLACK] or pots
    for v in live:
        if sum(1 for w in live if abs(w - v) <= POT_SLACK) > 1:
            return v
    return live[0] if live else None


def _final_target(pots: list[float], base: float = 0.0,
                  tol: float = POT_SLACK) -> float | None:
    """The largest caption a second frame agrees with, above the dead money.

    A hand that ended preflop is checked against its largest caption, which is
    the pot read in the moment it was swept to be awarded. `max` over single
    readings is the one place a caption read 10x too high wins outright, so
    where two frames show the same pot that one is preferred.

    The vote has to be held among the captions showing MORE than the dead
    money, not among all of them. The dead-money plateau is captioned for the
    whole street and so is corroborated many times over, while the award is
    swept and gone in a frame or two -- counting the plateau in would elect it
    every time and check every hand against the money it started with.

    With no caption above the dead money, nothing voluntary was ever seen in
    the middle, and the plateau IS the target: a hand folded to the big blind
    reconciles against it with no commitments at all.
    """
    if not pots:
        return None
    award = [p for p in pots if p > base + tol]
    if not award:
        return max(pots)
    for v in sorted(award, reverse=True):
        if sum(1 for w in award if abs(w - v) <= tol) > 1:
            return v
    return max(award)


def deal_index(tables, dead: float, tol: float = POT_SLACK
                ) -> tuple[int, float] | None:
    """Where this hand's own money starts, by the caption, or None.

    A record does not begin at the deal. `tracker.hand_boundaries` opens it at
    the SWEEP that ended the hand before, because that is the one event on the
    felt that separates two hands -- so the opening frames belong to the
    previous hand, and they carry two things into this accounting:

    * the caption still showing the pot being awarded, which for a hand that
      ends preflop is picked up by `max` as the target to check against;
    * a stack still falling for chips that went in on the previous street,
      which lands in this hand's commitment as money it never saw.

    Both inflate the same side of the check, and both are the size of a real
    bet rather than of OCR noise. docs/stats.md section 9 measured the
    overshoot at a median of 2.30 BB with a minimum ratio of 1.02x -- small,
    systematic, and never quite zero, which is the signature of an accounting
    error rather than of a misread digit.

    The deal is visible in the caption and nowhere else this module can see:
    the previous pot is awarded, the caption clears, and the blinds and antes
    go up. That last number is `dead`, which is computed from the table and
    the dealt ring rather than guessed, so the first caption standing within
    POT_SLACK of it is this hand's deal.

    Matching `dead` within POT_SLACK is also what keeps the rest of the
    system's arithmetic true: a caption standing at the dead money means the
    blinds are already OUT of the stacks at that frame, so the falls measured
    from here exclude them and `db/stats._ladder` is still right to add each
    seat's blind back. A caption that disagrees by more than the slack is not
    accepted as a base for that reason as much as for its own.

    Returns the index and the caption read there -- the READ, not the
    theoretical dead money, so a seat that posted no ante or a blind that was
    short is absorbed rather than carried as a 0.3 BB error. Returns None when
    no caption lands there -- a hand whose captions were all unreadable, or
    whose dead money never reconciled -- and the caller then keeps the whole
    span, which is what this module did before.
    """
    read = [(i, t.pot) for i, t in enumerate(tables) if t.pot is not None]
    if not read:
        return None
    # Smooth first, so one caption misread low cannot nominate a frame. The
    # endpoints are left alone by `smooth`, which is right here too: the first
    # caption is the one most likely to BE the deal.
    values = smooth([v for _, v in read])
    for (i, _), v in zip(read, values):
        if abs(v - dead) <= tol:
            return i, v
    return None


def reconstruct(tables, frames, *, dealt_in, sb: float, bb: float,
                ante: float | None, fps: float = STACK_FPS) -> Commitments:
    """Per-seat preflop commitments from stack deltas, checked against the pot.

    `sb`, `bb` and `ante` are in the table's own currency; stacks and the pot
    caption are already in big blinds, which is how GG paints them, so the
    dead money is the only thing needing conversion.

    The ante is charged to EVERY dealt seat. That is not an assumption -- it
    was scored against the alternative over 93 hands and reconciled 25 times
    to 1.

    `fps` is the rate the frames were sampled at, and the stack series is
    decimated to STACK_FPS before filtering -- see that constant for why this
    channel wants a lower rate than the rest of the parse.
    """
    out = Commitments()
    if not tables or not dealt_in:
        out.note = "no frames or no known dealt ring"
        return out

    out.dead = (sb + bb + len(dealt_in) * (ante or 0.0)) / bb

    pre_t, pre_f, target, source = preflop_span(tables, frames,
                                                base=out.dead)
    # Start at this hand's own deal rather than at the previous hand's sweep,
    # which is where the record opens. Everything before it belongs to the
    # hand before -- see `deal_index` for the two ways that money gets in.
    found = deal_index(pre_t, out.dead)
    base = out.dead
    if found is not None and len(pre_t) - found[0] >= 2:
        start, base = found
        out.pre_deal_frames = start
        out.deal_frame = pre_f[start]
        out.pot_base = base
        out.pre_deal_fall = _dropped(pre_t[:start + 1], pre_f[:start + 1],
                                     dealt_in)
        out.pre_deal_pots = sorted(
            {t.pot for t in pre_t[:start] if t.pot is not None}, reverse=True)
        pre_t, pre_f, target, source = preflop_span(tables, frames, start,
                                                    base)
    # The check witness is taken BEFORE decimation, unlike everything else
    # here: it reads the action badge, which is a transient the stack filters
    # have no use for, and a pill painted for one second can fall in a frame
    # the stride drops. Nothing it reads needs the lower rate.
    out.checks = witnessed_checks(pre_t, pre_f)
    # Both taken before decimation, for the same reason as the checks: they
    # read what a frame SHOWED rather than measuring a fall across frames, so
    # every frame is worth having.
    chips = chips_seen(pre_t)
    live = last_live_frame(pre_t, pre_f)
    # Decimate AFTER the span is found, so the pot target still comes from the
    # true first flop frame: that caption is a narrow window, unlike the stacks.
    stride = max(1, round(fps / STACK_FPS)) if fps > 0 else 1
    if stride > 1 and len(pre_t) >= 2:
        # Keep the LAST frame as well as every strided one. The final preflop
        # read is the one that carries the completed commitment, and dropping
        # it costs the very step being measured.
        keep = sorted(set(range(0, len(pre_t), stride)) | {len(pre_t) - 1})
        pre_t = [pre_t[i] for i in keep]
        pre_f = [pre_f[i] for i in keep]
    if len(pre_t) < 2:
        out.note = ("fewer than two preflop frames; a stack cannot be seen "
                    "to step")
        return out

    out.pot_target, out.pot_source = target, source
    out.at_flop = _at_flop(tables, dealt_in)
    out.flop_frames = sum(1 for t in tables if len(t.board) == 3)
    out.board_max = max((len(t.board) for t in tables), default=0)

    spare: dict[int, SeatCommitment] = {}
    # Every level each seat was SEEN at, as a fall from its opening read.
    # `_cap` puts an impossible seat back to one of these, and the trajectory
    # alone is too narrow a list to do it from -- see `_cap`.
    seen: dict[int, list[float]] = {}
    opens_by = pre_f[min(LATE_OPEN, len(pre_f) - 1)]
    for seat in sorted(dealt_in):
        raw = _series(pre_t, pre_f, seat)
        if len(raw) < 2:
            out.unread.append(seat)
        elif raw[0][0] > opens_by:
            out.late_open.append(seat)
        got = _commitment(seat, raw)
        if got is None:
            continue
        _record_witnesses(got, raw, chips.get(seat), live.get(seat))
        out.seats.append(got)
        seen[seat] = _levels_seen([v for _, v in raw])
        # The same seat read with its opening frames dropped to the first
        # stack a second frame agrees with. Kept aside, not used, unless the
        # pot says the first reading was impossible -- see `_repair`.
        k = _corroborated(([v for _, v in raw]))
        if k:
            other = _commitment(seat, raw[k:])
            if other is not None and abs(other.amount - got.amount) > RUNG_TOL:
                other.repaired = True
                spare[seat] = other

    if target is None:
        out.note = "no pot caption anywhere in the record; nothing to check"
        return out

    # `base` is what the pot already held when this hand was dealt, read off
    # the caption where it can be and computed from the table where it cannot.
    # Both sides of this check then measure the same money: the caption says
    # how much arrived on the felt after the deal, and the stacks say where it
    # came from.
    out.gap = target - (base + out.total)
    out.trusted = abs(out.gap) <= POT_SLACK
    # What put this hand back together, if anything did. Kept aside because
    # `_ladder` has its own thing to say and the provenance of the amounts
    # must not be the thing that gets dropped when it does.
    fixed = ""
    if not out.trusted:
        # The rule first: a seat in for more than the pot ever held is
        # misread whatever else is true of the hand.
        capped, why = _cap(out, target, base, seen)
        if capped:
            fixed = (f"seat {out.capped_seat} was in for more than the pot "
                     f"ever held; put back to a level it was seen at, which "
                     f"the pot agrees with")
        elif _repair(out, spare, target, base):
            fixed = (f"seat {out.opening_repaired}'s first stack read is "
                     f"uncorroborated and the pot agrees with the reading "
                     f"that drops it")
        else:
            slipped = _decimal_slip(target, base + out.total, base)
            if slipped is None:
                out.note = why or (
                    f"commitments miss the pot by {out.gap:+.2f} BB; "
                    + _implicates(out))
                return out
            out.pot_slip = round(target / slipped)
            out.pot_target = target = slipped
            fixed = (f"the caption read {target * out.pot_slip:g} BB, which is "
                     f"{out.pot_slip}x what the stacks witness; read as "
                     f"{slipped:g} BB, a decimal point the OCR lost")
        out.gap = target - (base + out.total)
        out.trusted = True

    _ladder(out)
    if fixed:
        out.note = f"{fixed}; {out.note}" if out.note else fixed
    return out


def _at_flop(tables, dealt_in) -> list[int]:
    """The dealt seats read holding cards on the first frame showing a board.

    A constraint rather than a reading: by the rules, a seat that sees the
    flop matched the last preflop level, so one of these with no commitment
    is money this channel missed. See Commitments.at_flop.
    """
    for t in tables:
        if t.board:
            return sorted(s.seat for s in t.seats
                          if s.has_cards and s.seat in set(dealt_in))
    return []


def _dropped(tables, frames, dealt_in) -> float:
    """How much the dealt ring's stacks fell before the deal, summed.

    Measured the same way a commitment is, so the two numbers are on one
    scale: a seat's fall over these frames is what this hand would have
    counted had the deal not been located here. It belongs to the hand
    before -- unless the deal was located late, in which case it is this
    hand's first action and the hand comes up short by it.
    """
    total = 0.0
    for seat in sorted(dealt_in):
        got = _commitment(seat, _series(tables, frames, seat))
        if got is not None:
            total += got.amount
    return round(total, 4)


def _corroborated(values: list[float]) -> int:
    """Index of the first stack read a later frame agrees with.

    `smooth` leaves the endpoints alone on purpose -- they are the two values
    the commitment is computed from and there is no window outside them to
    vote with -- so the FIRST read is unprotected, and it is the one the whole
    amount is subtracted from. A stack read an order of magnitude high there
    becomes a commitment of a hundred big blinds, which is the shape the
    corpus shows: 198 of 618 checkable hands overshoot the pot, median 199.20
    BB, 175 of them by more than 4 BB. That is not OCR noise on a digit and it
    is not the dead money.

    So the opening level is believed once a second frame has agreed with it,
    which is the rule this codebase already applies to a stack in actions.py
    and to the button in tracker.py. The next two reads are allowed to supply
    that agreement, so one bad frame between two good ones does not hide them
    from each other.

    Returns 0 when the first read is already corroborated, or when nothing
    is -- a series where no two reads agree says nothing either way, and the
    answer then stays as it was.
    """
    for i, v in enumerate(values[:-1]):
        if any(abs(w - v) <= RUNG_TOL for w in values[i + 1:i + 3]):
            return i
    return 0


def _rise(values: list[float], tol: float = RUNG_TOL) -> int | None:
    """Index of the first rise above the running floor that a later read
    corroborates, or None.

    A stack does not grow while a hand is being played: chips only leave it
    until the pot is awarded. So a rise two reads agree on is evidence that
    this record contains the END of a hand, and that the falls after it are
    the next hand's money. A single raised frame is OCR, and `smooth`
    already removes it; this asks for the raised value to be HELD, which is
    the same corroboration test the opening read gets.
    """
    floor = values[0]
    for i, v in enumerate(values[1:], start=1):
        if v > floor + tol and any(abs(w - v) <= tol
                                   for w in values[i + 1:i + 3]):
            return i
        floor = min(floor, v)
    return None


def _commitment(seat: int, raw: list[tuple[int, float]]
                ) -> SeatCommitment | None:
    """One seat's commitment from its (frame, stack) reads, or None."""
    if len(raw) < 2:
        return None
    values = [v for _, v in raw]
    dirty = any(b > a + RUNG_TOL for a, b in zip(values, values[1:]))
    smoothed = smooth(values)
    pairs = [(raw[i][0], smoothed[i]) for i in monotone_keep(smoothed)]
    clean = [v for _, v in pairs]
    if len(clean) < 2:
        return None
    amount = clean[0] - clean[-1]
    if amount <= RUNG_TOL:
        return None
    # The frame this seat first reached its final level. That is when it
    # finished acting, and it is what orders the rungs.
    settled = next((f for f, v in raw if abs(v - clean[-1]) <= RUNG_TOL),
                   raw[-1][0])
    return SeatCommitment(seat=seat, amount=amount, settled_frame=settled,
                          frames_read=len(raw), repaired=dirty,
                          steps=trajectory(pairs))


def _record_witnesses(got: SeatCommitment, raw: list[tuple[int, float]],
                      chips: tuple[float, int] | None,
                      live: int | None) -> None:
    """Attach the two independent readings of this seat's commitment.

    Neither changes `amount`. They are recorded so the two candidate repairs
    for the pot overshoot can be scored on footage already parsed, which is a
    rebuild rather than a re-parse -- see SeatCommitment.chips and
    SeatCommitment.amount_live.
    """
    if chips is not None:
        got.chips, got.chips_reads = chips
    values = [v for _, v in raw]
    got.opening_read, got.last_read = values[0], values[-1]
    floor = values[0] - got.amount
    got.floor_support = sum(1 for v in values if abs(v - floor) <= RUNG_TOL)
    i = _rise(values)
    if i is not None:
        got.rise_frame = raw[i][0]
        got.rise_reads = sum(1 for v in values[i:] if v >= values[i] - RUNG_TOL)
        other = _commitment(got.seat, raw[:i])
        got.amount_before_rise = other.amount if other is not None else 0.0
    blank = [i for i, (_, v) in enumerate(raw) if v <= BLANK]
    got.blank_reads = len(blank)
    if blank:
        other = _commitment(got.seat, raw[:blank[0]])
        got.amount_before_blank = other.amount if other is not None else 0.0
    if live is None:
        return
    trimmed = [(f, v) for f, v in raw if f <= live]
    got.live_reads = len(trimmed)
    other = _commitment(got.seat, trimmed)
    # None is "nothing measurable went in while this seat still held cards",
    # which is 0.0 and not "unknown" -- the seat WAS watched, by construction.
    got.amount_live = other.amount if other is not None else 0.0


def _levels_seen(values: list[float], tol: float = RUNG_TOL) -> list[float]:
    """Every level a seat's stack was read at, as a fall from its opening.

    `trajectory` is not this list and cannot be: it is built from the filtered
    series, so it holds only the levels that survived `monotone`, and a fall
    the filter discarded is still a level the frames SHOWED. The two differ
    exactly where it matters -- measured, an impossible seat's trajectory
    holds two levels, nothing and the impossible one, because the dip that
    made it impossible set the floor and threw the rest away.

    The opening read is the smoothed one, for the same reason the amount is
    computed from a smoothed series: an isolated misread there would shift
    every level below it.
    """
    if not values:
        return []
    opening = smooth(values)[0] if len(values) >= SMOOTH_WIDTH else values[0]
    out: list[float] = []
    for v in sorted({round(opening - w, 2) for w in values}):
        if v > tol and not any(abs(v - x) <= tol for x in out):
            out.append(v)
    return out


def _cap(out: Commitments, target: float, base: float,
         seen: dict[int, list[float]] | None = None) -> tuple[bool, str]:
    """Put back a seat that is in for more than the pot ever held.

    This one is a RULE, not a filter: the pot contains every chip committed,
    so a seat whose fall exceeds `target - base` is reading money that is not
    on the felt. Nothing enforced it, and the corpus is full of the
    consequence -- 135 of 351 clean hands overshoot by a median of 191.80 BB,
    which shawn confirms is one buy-in at these tables.

    Dropping such a seat is the wrong repair and the census says so: the seat
    you must drop to balance the pot is the impossible one on 8 of 135 hands,
    because dropping removes the seat's WHOLE amount while its true
    commitment is usually a few big blinds, not zero.

    So each impossible seat is put back to a level it was actually SEEN at.
    The candidates are those levels and nothing at all, bounded by what the
    pot can hold. They come from `_levels_seen` over the RAW reads rather than
    from the trajectory, which was the first version of this and was too
    narrow to repair anything: the trajectory is built from the filtered
    series, so on an impossible seat it holds two levels -- nothing and the
    impossible one -- and capping could then only ever charge the seat zero.
    That is why half the capped hands went on to undershoot the pot by about a
    big blind: the seat did commit, and the list had no word for it. Reading
    the levels off the raw series instead is worth 10 hands in 687 and widens
    nothing else: a level the frames showed is still the only thing on offer,
    and the pot still has to pick one out uniquely.

    Taking the RUNGS the other seats stand on as candidates too was measured
    on the same artifacts -- the same 10 hands, no more -- and declined. It
    would put a seat on a level nothing ever read it at, which is the licence
    to subtract until it fits that this function exists to refuse. Measured, the right answer is
    often nothing: of the hands where one seat is over by exactly the gap,
    half leave a commitment of 0 behind, which is a seat that folded or never
    acted being charged a stack.

    EVERY impossible seat is capped, not just the first. 162 of them fall
    across 149 overshooting hands, so a one-seat veto has a ceiling built in.
    A combination is accepted only when it makes the hand reconcile and no
    other combination would -- two explanations are no explanation -- which
    is the standard `_decimal_slip` and `_repair` are held to, and which gets
    stricter rather than looser as the candidate space grows.

    MEASURED AND REVERTED 2026-12-15, so it is not tried a third time: the
    pot is a weak ceiling -- whether a collapsed plate exceeds it is luck --
    and the two witnesses on SeatCommitment (`chips`, `amount_live`) are
    tighter. Flagging a seat that exceeds THEM, with the pot still choosing
    what goes back, was built and scored over 70 recordings: 886 of 2624
    clean hands reconcile against 888 without it. It finds nothing. Bounding
    the candidate LEVELS by the witness as well is worse again, 842, because
    a chip label is the maximum seen and a plate goes dark a frame early, so
    either excludes the level the pot would have agreed with. Both witnesses
    are also useless as blanket ceilings -- 3 hands won for 69 lost, and 17
    for 113. See scripts/overshoot_variants.py, which measures all of it
    off the stored notes in a few minutes.
    """
    room = target - base
    impossible = [s for s in out.seats if s.amount > room + POT_SLACK]
    out.over_seats = [s.seat for s in impossible]
    if not impossible:
        return False, ""
    say = (f"seat {impossible[0].seat} is in for {impossible[0].amount:.2f} BB "
           f"and the pot only ever held {room:.2f}, so that stack is misread; "
           f"no level it was seen at reconciles the hand")
    if len(impossible) > MAX_CAPPED:
        return False, (f"{len(impossible)} seats are each in for more than the "
                       f"pot ever held, which is a hand this channel misread "
                       f"rather than a stack it did")
    rest = out.total - sum(s.amount for s in impossible)
    choices = [sorted({round(lv, 4) for lv
                       in [0.0] + [st.amount for st in s.steps]
                       + (seen or {}).get(s.seat, [])
                       if lv <= room + POT_SLACK})
               for s in impossible]
    fits = [combo for combo in itertools.product(*choices)
            if abs(target - (base + rest + sum(combo))) <= POT_SLACK]
    if len(fits) != 1:
        return False, say
    out.seats = [x for x in out.seats if x not in impossible]
    for s, level in zip(impossible, fits[0]):
        if level <= RUNG_TOL:
            continue
        kept = [st for st in s.steps if st.amount <= level + 1e-9]
        out.seats.append(SeatCommitment(
            seat=s.seat, amount=level, rung=s.rung,
            settled_frame=(kept[-1].frame if kept else s.settled_frame),
            frames_read=s.frames_read, repaired=True, steps=kept,
            chips=s.chips, chips_reads=s.chips_reads,
            amount_live=s.amount_live, live_reads=s.live_reads,
            rise_frame=s.rise_frame, rise_reads=s.rise_reads,
            amount_before_rise=s.amount_before_rise))
    out.seats.sort(key=lambda x: x.seat)
    out.capped_seat = impossible[0].seat
    out.capped_seats = [s.seat for s in impossible]
    return True, ""


def _repair(out: Commitments, spare: dict[int, SeatCommitment],
            target: float, base: float) -> bool:
    """Swap in one seat's corroborated opening, if that is what reconciles.

    An uncorroborated first stack read is a candidate explanation for a hand
    that overshoots, and `spare` holds what each seat would have committed
    without it. This does not believe any of them on their own -- it asks the
    pot. The repair is accepted when swapping exactly ONE seat brings the sum
    inside POT_SLACK, and refused when two different seats would each do it,
    because then the hand does not say which read was wrong.

    This is the same standard as `_decimal_slip`: a second channel agreeing to
    within 0.6 BB, not a filter tuned until the number fits.
    """
    fits = []
    for seat, other in spare.items():
        was = out.amount(seat) or 0.0
        if abs(target - (base + out.total - was + other.amount)) <= POT_SLACK:
            fits.append((seat, other))
    if len(fits) != 1:
        return False
    seat, other = fits[0]
    out.seats = [other if s.seat == seat else s for s in out.seats]
    out.opening_repaired = seat
    return True


def _decimal_slip(target: float, witnessed: float, base: float,
                  tol: float = POT_SLACK) -> float | None:
    """The caption with its decimal point put back, when that is what it is.

    Measured over the corpus, single-raised pots have a median of 16.6 BB and
    a mean of 277.91: the caption is not noisy, it occasionally loses the
    decimal point altogether and reads exactly ten or a hundred times high.
    The two cases are distinguishable because this module has a second,
    independent witness to the same money -- the stacks -- and the stacks do
    not read a caption.

    So the repair is accepted only on agreement: the caption divided by ten
    must land within POT_SLACK of what the stacks sum to, and must still hold
    at least the dead money. The competing explanation -- a caption read right
    and stacks that happen to sum to a tenth of it, to within 0.6 BB -- needs
    the stacks to be wrong by nine tenths of the pot and then to land on that
    one number, which is a coincidence rather than a failure mode.

    Hands repaired this way carry `pot_slip`, so a reader can put them back.
    """
    for factor in (10.0, 100.0):
        v = target / factor
        if v + tol >= base and abs(v - witnessed) <= tol:
            return v
    return None


def _implicates(out: Commitments) -> str:
    """Which seat the failed check points at, when it points at one.

    A summed check cannot say which amount is wrong, and that is why nothing
    is attributed from a hand that fails it. But `repaired` marks the seats
    whose series contained a rise a stack cannot make, and when exactly one
    seat carries that mark it is the one candidate the hand offers. Said in
    the note rather than acted on: it is a lead for a reader, not grounds to
    trust the rest.
    """
    suspect = [s.seat for s in out.seats if s.repaired]
    if len(suspect) == 1:
        return (f"seat {suspect[0]} is the only one whose stack series needed "
                f"repairing, so it is the likeliest wrong amount")
    if not out.pot_base:
        return ("the deal is not visible in any caption, so the dead money "
                "is assumed rather than read")
    return "one seat's stack is misread and which one is not knowable"


def _ladder(out: Commitments) -> None:
    """Fill in the rungs, the raise count and the aggressor.

    Only called once the pot has agreed, because every one of these is a
    statement about the SET of commitments and a single wrong amount
    reorders it.
    """
    levels = rungs([s.amount for s in out.seats])
    for i, level in enumerate(levels):
        for s in out.seats:
            if any(abs(s.amount - v) <= 1e-9 for v in level):
                s.rung = i
    # A rung at or below one big blind is a blind or a limp, not a raise.
    above = [lv for lv in levels if lv[0] > 1.0 + RUNG_TOL]
    out.raises = len(above)
    if not above:
        out.note = "no voluntary raise: every commitment is at the blind"
        return

    # Name the raiser of EVERY voluntary rung, not just the last. The first
    # is the opener (RFI), the second made the 3bet, the third the 4bet --
    # which is the whole preflop battery, and it is the same inference each
    # time: everyone on a rung matched it except whoever got there first.
    why = ""
    for i, level in enumerate(above):
        seat, basis, reason = _who_raised(out, level)
        out.raisers.append(RungRaiser(rung_index=i, amount=level[0],
                                      seat=seat, basis=basis))
        if seat is None and i == len(above) - 1:
            why = reason
    out.aggressor_seat = out.raisers[-1].seat
    out.aggressor_basis = out.raisers[-1].basis
    if out.aggressor_seat is None:
        out.note = why or "the last raise could not be attributed to a seat"


def _who_raised(out: Commitments, level: list[float]
                ) -> tuple[int | None, str | None, str]:
    """Which seat put this rung up, as opposed to matching it.

    Alone on the rung, it is theirs. Shared, it belongs to whoever reached it
    in the earliest sampled frame -- the others were responding. Two seats
    arriving in the SAME frame is the one case the sampling rate cannot
    resolve, and it returns nobody rather than picking.

    Returns the seat, the basis, and -- when it declines -- the reason, which
    is worth carrying because "two seats moved in one frame" tells a reader
    that a faster sample would fix it while "unattributable" does not.
    """
    on = [s for s in out.seats
          if any(abs(s.amount - v) <= 1e-9 for v in level)]
    if len(on) == 1:
        return on[0].seat, AGGRESSOR_SOLE, ""
    known = [s for s in on if s.settled_frame is not None]
    if not known:
        return None, None, "the rung is shared and no frame orders it"
    first = min(s.settled_frame for s in known)
    earliest = [s for s in known if s.settled_frame == first]
    if len(earliest) > 1:
        return None, None, (
            f"{len(earliest)} seats reached the top rung in the same sampled "
            f"frame; who raised it is not observed")
    return earliest[0].seat, AGGRESSOR_EARLIEST, ""


# --------------------------------------------------------------- postflop

def street_spans(tables, frames, stops: list[dict] | None = None
                 ) -> list[tuple[str, list, list]]:
    """The frames of each street, cut by how many board cards are showing.

    The board length is the street boundary and needs no detector: three cards
    is the flop, four the turn, five the river. A span is CONTIGUOUS -- the
    first run of frames at that board length -- so a record whose board read
    flickers back to three cards after the turn ends the flop span at the
    turn rather than stitching the two together, which would put turn money
    on the flop.

    `stops`, when a list is passed, gets one row where the walk stopped --
    diagnostics for scripts/street_gap_census.py, which used to carry its own
    copy of this walk and so went on reporting the old rule after the rule
    changed. One rule, one place.

    This is why the channel was preflop-only for no reason but scope
    (docs/stats.md 11.2, item 5): `preflop_span` stops at the first board
    card, and everything after it is the same arithmetic over a later slice.
    """
    out: list[tuple[str, list, list]] = []
    cur: str | None = None
    for frame, t in zip(frames, tables):
        n = len(t.board)
        street = BY_BOARD.get(n)
        if street is None:
            continue
        if n == 0 and cur not in (None, "preflop"):
            # An EMPTY board read once the board has come down is a failed
            # read, not a return to preflop, and it is treated like the 1-
            # and 2-card reads above: skipped. It used to end the record's
            # streets outright, and that was 388 of 595 stops over the corpus
            # -- two thirds of them, with the board coming back higher
            # afterwards four times in five (docs/stats.md 50). A record that
            # really does hold a second hand is still caught: its money will
            # not reconcile against the pot caption, so the street is refused.
            continue
        if street != cur:
            if out and any(s == street for s, _, _ in out):
                # The board went backwards; stop rather than stitch.
                if stops is not None:
                    stops.append({"frame": frame, "cards": n, "back_to": street})
                break
            out.append((street, [], []))
            cur = street
        out[-1][1].append(t)
        out[-1][2].append(frame)
    return out


def _opening_caption(tables, floor: float = 0.0) -> float | None:
    """What the pot held when this street opened.

    The caption is exact just after the previous street was swept in, which
    is where this street begins -- and then it does NOT stand still, which
    is what this used to assume. GG leaves a seat's chips in front of it
    until the street ends (frame.py, `centre_pile`), so the caption jumps by
    the whole street's betting partway through the street, while the board
    still reads the same number of cards. The plateau averages across that
    jump.

    That is the same fault `_flop_target` was measured and fixed for, and
    the street channel's own symptom is its signature: a street somebody BET
    reconciles 39% of the time against 83% for a street nobody bet
    (docs/stats.md 30.3). Nothing is swept mid-street when nobody bets, so
    the plateau was right exactly where there was no jump to average across.

    So: the smallest corroborated reading, which is what the middle held
    when the street opened, never below what the previous street opened on.
    """
    return _opening_pot(tables, floor)


def reconstruct_streets(tables, frames, *, fps: float = STACK_FPS
                        ) -> list[Commitments]:
    """Per-street commitments for every street after preflop.

    The same arithmetic as `reconstruct` over a later slice of frames, with
    three differences, each forced by the street rather than chosen:

    * **No dead money and no blinds.** A postflop street opens with nobody
      owing anything, so a seat's fall IS its commitment and the levels need
      no position to be read. That makes this channel available on hands
      whose button was never corroborated, which the preflop ladder is not.
    * **The pot target is a DIFFERENCE of captions.** The caption is
      cumulative, so what this street put in is the next street's opening
      caption less this one's. The last street observed has no next street,
      so its own largest caption stands in -- there is no later street to
      inflate it, which is the same argument `preflop_span` makes for a hand
      that ended preflop.
    * **The ring is whoever is still here**, which the caller reads off
      `has_cards`, not off the deal.

    Returns one `Commitments` per street, in order, each carrying `street`.
    Unreconciled streets are returned too, with `trusted` False: a street
    that was looked at and did not add up is a different fact from a street
    that was never reached.
    """
    spans = [x for x in street_spans(tables, frames) if x[0] != "preflop"]
    out: list[Commitments] = []
    # A street cannot open on less than the one before it did: the pot only
    # grows. Carried down the streets so one caption misread low cannot set
    # a street's opening below the money already in the middle.
    floor = 0.0
    for i, (street, st, sf) in enumerate(spans):
        opening = _opening_caption(st, floor)
        floor = opening or floor
        if i + 1 < len(spans):
            nxt = _opening_caption(spans[i + 1][1], floor)
            target, source = nxt, TARGET_OPENS
        else:
            # The last street observed: its own largest caption, which is the
            # pot in the moment it was swept to be awarded. Corroborated for
            # the same reason the preflop version is -- `max` over single
            # readings is where a caption read 10x high wins outright.
            pots = [t.pot for t in st if t.pot is not None]
            target, source = _final_target(pots, opening or 0.0), TARGET_LAST
        c, seen, spare = _street(st, sf, fps=fps)
        c.street = street
        # Before any decimation, for the reason `reconstruct` states: the
        # badge is a transient and the stride is sized for stacks.
        c.checks = witnessed_checks(st, sf)
        # What the pot held when this street OPENED, kept rather than only
        # used: it is the denominator of a bet-as-a-share-of-the-pot, and the
        # caption it comes from is read here and nowhere else. The reading was
        # already being made to bound the street; storing it costs nothing and
        # is what `db/post._sizing` divides by.
        c.pot_base = opening
        if target is not None and opening is not None:
            c.pot_target = round(target - opening, 4)
            c.pot_source = source
            c.gap = c.pot_target - c.total
            c.trusted = abs(c.gap) <= POT_SLACK
            if not c.trusted:
                # The same repair ladder the preflop round has had since the
                # overshoot was found, run over a street's own pot. It was
                # missing here for no reason but scope, and the arithmetic it
                # rests on is the street's rather than the hand's: a seat
                # cannot be in for more than THIS street put in, and base is
                # zero because a street opens with nobody owing anything.
                # Measured per street, a street somebody bet reconciles 39% of
                # the time against 83% for one nobody bet (docs/stats.md 30.3)
                # -- a bet is one more fall to get right, and an unguarded
                # fall is what `_cap` exists to put back.
                capped, why = _cap(c, c.pot_target, 0.0, seen)
                if capped:
                    fixed = (f"seat {c.capped_seat} was in for more than the "
                             f"{street} pot ever held; put back to a level it "
                             f"was seen at, which the caption agrees with")
                elif _repair(c, spare, c.pot_target, 0.0):
                    fixed = (f"seat {c.opening_repaired}'s first stack read "
                             f"on the {street} is uncorroborated and the "
                             f"caption agrees with the reading that drops it")
                else:
                    fixed = ""
                    c.note = why or (
                        f"the {street} commitments miss the caption by "
                        f"{c.gap:+.2f} BB; one seat's stack is misread and "
                        f"which one is not knowable")
                if fixed:
                    c.gap = c.pot_target - c.total
                    c.trusted = True
                    c.note = f"{fixed}; {c.note}" if c.note else fixed
        else:
            c.note = "no pot caption bounding this street; nothing to check"
        out.append(c)
    return out


def _street(tables, frames, *, fps: float
            ) -> tuple[Commitments, dict[int, list[float]],
                       dict[int, SeatCommitment]]:
    """One street's per-seat falls and trajectories, with no pot check.

    A seat is included where the frames do not positively deny it a hand: a
    plate read repeatedly WITHOUT cards and never with them is an empty chair
    or a seat that folded earlier, and a fall read there is money that cannot
    have gone in. That was the docstring's "the ring is whoever is still
    here", which the caller never supplied -- `tracker` passes frames and
    nothing else -- so every chair at the table was in the sum, and
    `db/post.flags` then voids the whole street when money comes from a seat
    the presence channel says was gone. A seat with NO card reads at all is
    kept: nothing was observed either way, and dropping it would refuse real
    money rather than impossible money.

    Returns the commitments, the levels each seat was seen at and each seat's
    spare reading with an uncorroborated opening dropped -- the two candidate
    lists `_cap` and `_repair` work from. They are built here because they
    come off the RAW series, which only this function has.
    """
    out = Commitments()
    seen: dict[int, list[float]] = {}
    spare: dict[int, SeatCommitment] = {}
    if len(tables) < 2:
        out.note = "fewer than two frames on this street; a stack cannot step"
        return out, seen, spare
    stride = max(1, round(fps / STACK_FPS)) if fps > 0 else 1
    if stride > 1 and len(tables) >= 2:
        keep = sorted(set(range(0, len(tables), stride)) | {len(tables) - 1})
        tables = [tables[i] for i in keep]
        frames = [frames[i] for i in keep]
    seats = sorted({s.seat for t in tables for s in t.seats
                    if s.stack is not None})
    for seat in seats:
        cards = [s.has_cards for t in tables for s in t.seats
                 if s.seat == seat and s.has_cards is not None]
        if cards and True not in cards:
            continue                    # seen without cards, never with
        raw = _series(tables, frames, seat)
        if len(raw) < 2:
            continue
        values = [v for _, v in raw]
        dirty = any(b > a + RUNG_TOL for a, b in zip(values, values[1:]))
        smoothed = smooth(values)
        pairs = [(raw[i][0], smoothed[i]) for i in monotone_keep(smoothed)]
        if len(pairs) < 2:
            continue
        amount = pairs[0][1] - pairs[-1][1]
        if amount <= RUNG_TOL:
            continue
        steps = trajectory(pairs)
        out.seats.append(SeatCommitment(
            seat=seat, amount=amount,
            settled_frame=steps[-1].frame if steps else raw[-1][0],
            frames_read=len(raw), repaired=dirty, steps=steps))
        seen[seat] = _levels_seen(values)
        k = _corroborated(values)
        if k:
            other = _commitment(seat, raw[k:])
            if other is not None and abs(other.amount - amount) > RUNG_TOL:
                other.repaired = True
                spare[seat] = other
    return out, seen, spare
