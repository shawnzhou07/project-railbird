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

# Street names, in order, keyed by how many board cards are showing. The
# board length IS the street boundary -- that is the whole reason the channel
# can run postflop without any new detector.
BY_BOARD = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
STREETS = ("preflop", "flop", "turn", "river")

TARGET_OPENS = ("the caption on the next street's first frame, less this "
                "street's own opening caption")
TARGET_LAST = ("the largest caption on this street, less its opening caption "
               "(no later street inflates it)")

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


# --------------------------------------------------------------- postflop

def street_spans(tables, frames) -> list[tuple[str, list, list]]:
    """The frames of each street, cut by how many board cards are showing.

    The board length is the street boundary and needs no detector: three cards
    is the flop, four the turn, five the river. A span is CONTIGUOUS -- the
    first run of frames at that board length -- so a record whose board read
    flickers back to three cards after the turn ends the flop span at the
    turn rather than stitching the two together, which would put turn money
    on the flop.

    This is why the channel was preflop-only for no reason but scope
    (docs/stats.md 11.2, item 5): `preflop_span` stops at the first board
    card, and everything after it is the same arithmetic over a later slice.
    """
    out: list[tuple[str, list, list]] = []
    cur: str | None = None
    for frame, t in zip(frames, tables):
        street = BY_BOARD.get(len(t.board))
        if street is None:
            continue
        if street != cur:
            if out and any(s == street for s, _, _ in out):
                break           # the board went backwards; stop rather than stitch
            out.append((street, [], []))
            cur = street
        out[-1][1].append(t)
        out[-1][2].append(frame)
    return out


def _opening_caption(tables) -> float | None:
    """The pot as it read on this street's first frames.

    Exact where it is taken: the caption is read just after the previous
    street was swept into the pot, which is the same moment `preflop_span`
    takes its flop target at.
    """
    for t in tables:
        if t.pot is not None:
            return t.pot
    return None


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
    for i, (street, st, sf) in enumerate(spans):
        opening = _opening_caption(st)
        if i + 1 < len(spans):
            nxt = _opening_caption(spans[i + 1][1])
            target, source = nxt, TARGET_OPENS
        else:
            pots = [t.pot for t in st if t.pot is not None]
            target, source = (max(pots) if pots else None), TARGET_LAST
        c = _street(st, sf, fps=fps)
        c.street = street
        if target is not None and opening is not None:
            c.pot_target = round(target - opening, 4)
            c.pot_source = source
            c.gap = c.pot_target - c.total
            c.trusted = abs(c.gap) <= POT_SLACK
            if not c.trusted:
                c.note = (f"the {street} commitments miss the caption by "
                          f"{c.gap:+.2f} BB; one seat's stack is misread and "
                          f"which one is not knowable")
        else:
            c.note = "no pot caption bounding this street; nothing to check"
        out.append(c)
    return out


def _street(tables, frames, *, fps: float) -> Commitments:
    """One street's per-seat falls and trajectories, with no pot check.

    Every seat with a stack read is included rather than a named ring: who
    was still in is a question about cards, not about money, and the caller
    knows the answer. A seat that put nothing in contributes nothing and is
    left out the same way it is preflop.
    """
    out = Commitments()
    if len(tables) < 2:
        out.note = "fewer than two frames on this street; a stack cannot step"
        return out
    stride = max(1, round(fps / STACK_FPS)) if fps > 0 else 1
    if stride > 1 and len(tables) >= 2:
        keep = sorted(set(range(0, len(tables), stride)) | {len(tables) - 1})
        tables = [tables[i] for i in keep]
        frames = [frames[i] for i in keep]
    seats = sorted({s.seat for t in tables for s in t.seats
                    if s.stack is not None})
    for seat in seats:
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
    return out
