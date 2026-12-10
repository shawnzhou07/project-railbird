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

import statistics

from .model import Commitments, RungRaiser, SeatCommitment, Step

# BB. Two commitments this close are the same rung, and a fall smaller than
# this is noise rather than money. One tenth of a big blind is below the
# smallest real bet increment at any stake in this corpus.
RUNG_TOL = 0.25

# BB. How far the summed commitments may sit from the pot caption and still
# count as reconciled. The caption is itself OCR; actions.POT_SLACK is 0.3 for
# the same reason, and this is looser because it bounds a SUM over up to nine
# seats rather than one amount.
POT_SLACK = 0.6

# Width of the spike filter. Measured against 5, which is worse: a 5-wide
# window spans a genuine step and smooths away the fall being measured.
SMOOTH_WIDTH = 3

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

TARGET_FLOP = "caption on the first frame showing a flop"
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


def preflop_span(tables, frames):
    """The frames before any board card, and the pot target after them.

    The target depends on the hand's shape, because the caption is exact only
    just AFTER a street is swept (measured: see the note on `centre_pile` in
    frame.py, and actions.py). A hand that saw a flop has its preflop pot
    standing on that first flop frame. A hand that ended preflop never shows
    one -- but it has no later street to inflate the caption either, so the
    largest caption in the record IS the preflop pot, read at the moment the
    chips were swept to award it.
    """
    pre_t, pre_f = [], []
    for frame, t in zip(frames, tables):
        if t.board:
            return pre_t, pre_f, t.pot, TARGET_FLOP
        pre_t.append(t)
        pre_f.append(frame)
    pots = [t.pot for t in tables if t.pot is not None]
    return pre_t, pre_f, (max(pots) if pots else None), TARGET_FINAL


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

    pre_t, pre_f, target, source = preflop_span(tables, frames)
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

    out.dead = (sb + bb + len(dealt_in) * (ante or 0.0)) / bb
    out.pot_target, out.pot_source = target, source

    for seat in sorted(dealt_in):
        raw = _series(pre_t, pre_f, seat)
        if len(raw) < 2:
            continue
        values = [v for _, v in raw]
        dirty = any(b > a + RUNG_TOL for a, b in zip(values, values[1:]))
        smoothed = smooth(values)
        pairs = [(raw[i][0], smoothed[i])
                 for i in monotone_keep(smoothed)]
        clean = [v for _, v in pairs]
        if len(clean) < 2:
            continue
        amount = clean[0] - clean[-1]
        if amount <= RUNG_TOL:
            continue
        # The frame this seat first reached its final level. That is when it
        # finished acting, and it is what orders the rungs.
        settled = next((f for f, v in raw if abs(v - clean[-1]) <= RUNG_TOL),
                       raw[-1][0])
        out.seats.append(SeatCommitment(
            seat=seat, amount=amount, settled_frame=settled,
            frames_read=len(raw), repaired=dirty,
            steps=trajectory(pairs)))

    if target is None:
        out.note = "no pot caption anywhere in the record; nothing to check"
        return out

    out.gap = target - (out.dead + out.total)
    out.trusted = abs(out.gap) <= POT_SLACK
    if not out.trusted:
        out.note = (f"commitments miss the pot by {out.gap:+.2f} BB; one "
                    f"seat's stack is misread and which one is not knowable")
        return out

    _ladder(out)
    return out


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
