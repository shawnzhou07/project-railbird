"""Joining one table across a recording that stopped and restarted.

A playing session is not always one file. QuickTime gets stopped and started
again -- deliberately, or because something interrupted it -- and the table
carries on regardless. The parse sees two recordings, so it builds two table
sessions, and everything that reads adjacency then breaks at the seam: the
hand in progress is cut in two and both halves are flagged, the hand that was
last before the stop has no successor to be paid out of (railbird/pots.py
reads the pot from the NEXT hand's stacks), the button audit has nothing to
check the edge hands against, and `hand_no` restarts at 1 in the middle of a
session that never ended.

None of that is a property of the game. It is a property of the file
boundary, and the evidence to undo it is already in the artifacts.

WHAT MAKES A JOIN SAFE, AND WHY IT IS THE STACKS

Time alone does not: a seam of two minutes may hold three hands played off
camera, in which case the two spans are NOT adjacent and joining them would
invent a `hand_no` sequence and a button cycle the footage never saw. That is
worse than the broken seam, because nothing downstream could tell.

What actually settles it is that **a completed hand pays somebody**. Across a
seam where no hand finished, no seat's stack can have risen: bets only take
chips away, so stacks either hold or fall. If any seat has MORE than it had
when the recording stopped, a pot was awarded in the gap and at least one hand
happened unobserved -- so the spans are not contiguous and are left apart.

That rule has the shape this project wants: it refuses rather than guesses,
and it reads the money channel, which is continuous, rather than the badge
channel, which is a lower bound.

It does NOT make the time bound secondary, and this paragraph used to claim it
did. Measured against real reads, the money rule on its own would join a
72-minute seam (see `STITCH_GAP_S` below): a table can sit untouched for an
hour, and stacks that have not moved cannot tell "nobody played" from "nobody
was watching". Both tests are therefore doing work, and the clock is carrying
the one decision in this corpus that reaches it.

The other two signals are corroboration, not the test: the table's identity
(from the title, as everywhere else) and the same names in the same seats.
Names are OCR of 30px text, so they vote rather than veto -- more agreement
than disagreement, and at least two seats agreeing.

WHAT THIS DOES NOT DO

Leaving a table and rejoining it later in the same recording stays a NEW
session (CLAUDE.md), and this file does not change that. What it does now
also offer is `rejoin_within`, for the other within-recording case, which is
not the user leaving a table at all: the window DETECTOR losing one for a few
seconds. `tracker.SESSION_GAP_S` splits a table's span after three seconds of
absence, and at the far end of that a dialog, a raised window or a retile
blanks a table that was never left. CLAUDE.md's reason for the within-
recording rule is "stacks, seating and opponents have all moved on" -- which
is exactly what the stack rule above TESTS, so asking it at a short
within-file seam is faithful to that reason rather than a relaxation of it.
It is a separate entry point, with its own and much tighter bound
(`REJOIN_GAP_S`), and it is OFF until measured: `scripts/edge_census.py`
sizes it from the stored notes.

This is deliberately not a general "merge sessions that look alike".
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

from .tracker import Observation, TableSession
from .model import table_session_id

# How far apart two files may start, end to start, and still be one capture.
# Generous: this bound only decides which notes are LOADED together, and the
# stack rule below is what decides whether anything is actually joined. Too
# tight here and a real seam is never even looked at.
CAPTURE_GAP_S = 20 * 60.0

# The outside limit on a seam that may be joined, once the stacks agree.
#
# This said it was "a guard against the absurd rather than a measurement",
# because the stack rule below is the real test. MEASURED, and that is not
# true of the one case in the corpus that reaches it
# (`scripts/stitch_probe.py`, which calls `continues` with this limit raised
# out of the way): of 18 candidate seams, 17 are refused on the roster, in
# every case naming a concrete seat count -- and the eighteenth, Purple 15
# across 4,330s, the money lets THROUGH. Six seats agree and five stacks are
# unmoved to the cent, and nothing was paid out, so the only thing refusing a
# 72-minute join is this number.
#
# So it is load-bearing, not a sanity bound, and it is documented that way
# rather than quietly relaxed. Raising it needs evidence this file does not
# have: something that distinguishes a table nobody PLAYED from a table nobody
# WATCHED -- a hand count over the gap, which only the other side of the seam
# could supply.
STITCH_GAP_S = 10 * 60.0

# The outside limit on a WITHIN-recording seam that `rejoin_within` may close.
# Far tighter than STITCH_GAP_S, and for a different reason: there is no file
# boundary here to explain the gap, so the only gaps this is meant for are the
# ones the detector made -- a table blanked by a dialog, a raised window or a
# retile. A table genuinely left and rejoined is gone for minutes, not for a
# handful of seconds.
#
# PROVISIONAL, and the rejoin is off until it is measured: nothing here has
# seen the gap distribution yet. `scripts/edge_census.py` prints it, along
# with what each candidate limit would unflag, and this number should be set
# from that curve and the note rewritten to cite it.
REJOIN_GAP_S = 60.0

# A stack is "unmoved" when it reads the same to the cent. Stack values are
# arbitrary decimals, so two seats reading identically across a seam is strong
# evidence, which is why this is exact rather than a tolerance.
UNMOVED = 0.01

# How much a stack may RISE before it counts as a pot having been paid. A rise
# under one big blind cannot be a pot -- the blinds alone exceed it -- so this
# absorbs OCR slips without admitting a hand that finished off camera.
RISE_BB = 1.0

# How many frames at each end of a span to read the roster and the stacks
# from. One frame is an OCR sample; the modal read over a few is the table.
EDGE_FRAMES = 12

# At least this many seats must hold the same name across the seam, and at
# least this many must hold the same stack. Two, because one seat agreeing is
# a coincidence a nine-handed table offers constantly.
MIN_AGREEING = 2


@dataclass
class Recording:
    """What stitching needs to know about a file, with no video in hand."""

    video_id: str
    notes: Path
    started_at: dt.datetime | None = None
    duration_s: float = 0.0

    @property
    def ended_at(self) -> dt.datetime | None:
        if self.started_at is None:
            return None
        return self.started_at + dt.timedelta(seconds=self.duration_s)


@dataclass
class Seam:
    """One accepted join, kept so the decision can be reported and audited."""

    table: str
    before: str                 # table_session_id on the early side
    after: str                  # table_session_id on the late side
    video_before: str
    video_after: str
    gap_s: float
    seats_agreeing: int
    stacks_unmoved: int
    def describe(self) -> str:
        return (f"{self.table}: {self.video_before} -> {self.video_after}, "
                f"{self.gap_s:.1f}s seam, {self.seats_agreeing} seats and "
                f"{self.stacks_unmoved} stacks agree")


@dataclass
class StitchReport:
    seams: list[Seam] = field(default_factory=list)
    # Why a candidate was refused, for the census. A refusal is the normal
    # case and is not an error.
    refused: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"{len(self.seams)} seams joined, {len(self.refused)} refused")


def capture_groups(recordings: list[Recording], *,
                   max_gap_s: float = CAPTURE_GAP_S) -> list[list[Recording]]:
    """Chain recordings that run end-to-start into one capture.

    A recording with no `started_at` stands alone: the container tag is the
    only clock this project trusts (video.probe), and without it there is
    nothing to say what a file is next to. Re-encoded files lose the tag, so
    this is a real case and not a defensive branch.
    """
    timed = sorted((r for r in recordings if r.started_at is not None),
                   key=lambda r: r.started_at)
    groups: list[list[Recording]] = [[r] for r in recordings
                                     if r.started_at is None]
    run: list[Recording] = []
    for rec in timed:
        if run:
            seam = (rec.started_at - run[-1].ended_at).total_seconds()
            if seam > max_gap_s or seam < -max_gap_s:
                groups.append(run)
                run = []
        run.append(rec)
    if run:
        groups.append(run)
    return groups


def _edge(obs: list[Observation], which: str) -> dict[int, tuple[str | None,
                                                                float | None]]:
    """The seats at one end of a span: seat -> (modal name, modal stack)."""
    window = obs[-EDGE_FRAMES:] if which == "end" else obs[:EDGE_FRAMES]
    names: dict[int, collections.Counter] = collections.defaultdict(
        collections.Counter)
    stacks: dict[int, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for o in window:
        for st in o.table.seats:
            if st.name:
                names[st.seat][st.name] += 1
            if st.stack is not None:
                stacks[st.seat][round(st.stack, 2)] += 1
    return {s: (names[s].most_common(1)[0][0] if names.get(s) else None,
                stacks[s].most_common(1)[0][0] if stacks.get(s) else None)
            for s in sorted(set(names) | set(stacks))}


def _gap_s(a: TableSession, b: TableSession, rec_a: Recording,
           rec_b: Recording) -> float | None:
    """Wall-clock seconds between the end of span `a` and the start of `b`.

    Measured between the SPANS, not between the files: a table may close
    before its recording ends, or open after the next one begins, and the seam
    that matters is the one at the table.
    """
    if rec_a.started_at is None or rec_b.started_at is None:
        return None
    a_end = [o.t_ms for o in a.observations if o.t_ms is not None]
    b_start = [o.t_ms for o in b.observations if o.t_ms is not None]
    if not a_end or not b_start:
        return None
    end = rec_a.started_at + dt.timedelta(milliseconds=max(a_end))
    start = rec_b.started_at + dt.timedelta(milliseconds=min(b_start))
    return (start - end).total_seconds()


def continues(a: TableSession, b: TableSession, rec_a: Recording,
              rec_b: Recording, *, max_gap_s: float = STITCH_GAP_S
              ) -> tuple[bool, str]:
    """Is `b` the same table session as `a`, carried on in the next file?

    Returns the verdict and the reason, because a refusal is the interesting
    half: it is what stops the join inventing an adjacency (module docstring).
    """
    if a.table.key() != b.table.key():
        return False, "different table"
    gap = _gap_s(a, b, rec_a, rec_b)
    if gap is None:
        return False, "no start time on one of the recordings"
    return _verdict(a, b, gap, max_gap_s)


def continues_within(a: TableSession, b: TableSession, *, fps: float,
                     max_gap_s: float = REJOIN_GAP_S) -> tuple[bool, str]:
    """Is `b` the same span as `a`, after the detector lost the table?

    The within-recording seam. Same test as `continues` -- same roster vote,
    same stack rule, same refusals -- with the gap read off the frame index,
    which inside one file is exact, rather than off two container clocks.
    """
    if a.table.key() != b.table.key():
        return False, "different table"
    if fps <= 0:
        return False, "no frame rate, so the seam cannot be timed"
    return _verdict(a, b, (b.frame_start - a.frame_end) / fps, max_gap_s)


def _verdict(a: TableSession, b: TableSession, gap: float,
             max_gap_s: float) -> tuple[bool, str]:
    """The seam test itself, once something has said how long the seam is."""
    if gap < 0:
        return False, f"the spans overlap in wall clock by {-gap:.0f}s"
    if gap > max_gap_s:
        return False, f"{gap:.0f}s seam is past the {max_gap_s:.0f}s limit"

    left, right = _edge(a.observations, "end"), _edge(b.observations, "start")
    common = sorted(set(left) & set(right))
    agree = [s for s in common if left[s][0] and left[s][0] == right[s][0]]
    differ = [s for s in common if left[s][0] and right[s][0]
              and left[s][0] != right[s][0]]
    if len(agree) < MIN_AGREEING or len(agree) <= len(differ):
        return False, (f"the roster does not corroborate: {len(agree)} seats "
                       f"agree, {len(differ)} disagree")

    # The money. Only seats whose NAME agrees are read, since a seat that
    # changed hands says nothing about continuity either way.
    pairs = [(left[s][1], right[s][1]) for s in agree
             if left[s][1] is not None and right[s][1] is not None]
    unmoved = [p for p in pairs if abs(p[0] - p[1]) <= UNMOVED]
    rise = RISE_BB * (b.table.bb or 0.0)
    risen = [p for p in pairs if p[1] - p[0] > max(rise, UNMOVED)]
    if risen:
        return False, (f"{len(risen)} of {len(pairs)} stacks are HIGHER after "
                       f"the seam, so a pot was paid in the gap and at least "
                       f"one hand was played off camera")
    if len(unmoved) < MIN_AGREEING:
        return False, (f"only {len(unmoved)} of {len(pairs)} stacks are "
                       f"unchanged across the seam")
    return True, (f"{len(agree)} seats and {len(unmoved)} stacks hold across "
                  f"a {gap:.0f}s seam, and nothing was paid out")


def _merge(spans: list[tuple[TableSession, Recording]], *,
           fps: float) -> TableSession:
    """Lay several spans of one table onto a single frame index.

    The joined session is attributed to the FIRST recording, which is where it
    began; every hand still carries the video it was actually read from (see
    `Observation.video_id`), so nothing is misfiled by this. The frame index
    continues across the seam, spaced by the real gap in frames, so every
    wall-clock tolerance in the tracker reads the seam as the pause it was
    rather than as a jump cut.

    `t_ms` is left exactly as read. It means "where in the SOURCE video", and
    a hand is looked up in the footage and in `truth/` by that -- so it must
    not be rewritten onto a corpus clock that no file has.
    """
    lead_session, lead_rec = spans[0]
    obs: list[Observation] = [
        dataclasses.replace(o, video_id=lead_rec.video_id)
        for o in lead_session.observations]
    for (session, rec), (prev, prev_rec) in zip(spans[1:], spans):
        gap = _gap_s(prev, session, prev_rec, rec) or 0.0
        shift = obs[-1].frame + max(1, round(gap * fps)) - session.frame_start
        obs.extend(dataclasses.replace(o, frame=o.frame + shift,
                                       video_id=rec.video_id)
                   for o in session.observations)
    start = obs[0].frame
    return TableSession(
        table_session_id=table_session_id(lead_rec.video_id,
                                          lead_session.table, start),
        video_id=lead_rec.video_id,
        table=lead_session.table,
        frame_start=start,
        frame_end=obs[-1].frame,
        observations=obs,
    )


def stitch(per_recording: list[tuple[Recording, list[TableSession]]], *,
           fps: float, max_gap_s: float = STITCH_GAP_S
           ) -> tuple[list[TableSession], StitchReport]:
    """Join what carries across the seams; return every session, joined or not.

    Input is one capture's recordings in time order with the sessions each one
    produced on its own -- so per-video tracking is unchanged and this is
    purely additive. Output is the sessions to build hands from.
    """
    report = StitchReport()
    # Candidates are chronologically adjacent spans of the SAME table, so each
    # table is chained separately: a capture of four tiled tables has four
    # independent seams at every stop.
    by_table: dict[str, list[tuple[TableSession, Recording]]] = \
        collections.defaultdict(list)
    for rec, sessions in per_recording:
        for s in sessions:
            by_table[s.table.key()].append((s, rec))

    out: list[TableSession] = []

    def flush(run: list[tuple[TableSession, Recording]]) -> None:
        out.append(_merge(run, fps=fps) if len(run) > 1 else run[0][0])

    for key, spans in by_table.items():
        spans.sort(key=lambda sr: (sr[1].started_at or dt.datetime.min,
                                   sr[0].frame_start))
        run: list[tuple[TableSession, Recording]] = [spans[0]]
        for span in spans[1:]:
            prev_session, prev_rec = run[-1]
            session, rec = span
            if rec.video_id == prev_rec.video_id:
                # Within one recording the split is deliberate: stacks,
                # seating and opponents have moved on (CLAUDE.md). Never
                # rejoined here.
                flush(run)
                run = [span]
                continue
            ok, why = continues(prev_session, session, prev_rec, rec,
                                max_gap_s=max_gap_s)
            if ok:
                gap = _gap_s(prev_session, session, prev_rec, rec) or 0.0
                left = _edge(prev_session.observations, "end")
                right = _edge(session.observations, "start")
                agree = [s for s in sorted(set(left) & set(right))
                         if left[s][0] and left[s][0] == right[s][0]]
                unmoved = [s for s in agree
                           if left[s][1] is not None and right[s][1] is not None
                           and abs(left[s][1] - right[s][1]) <= UNMOVED]
                report.seams.append(Seam(
                    table=key, before=prev_session.table_session_id,
                    after=session.table_session_id,
                    video_before=prev_rec.video_id, video_after=rec.video_id,
                    gap_s=gap, seats_agreeing=len(agree),
                    stacks_unmoved=len(unmoved)))
                run.append(span)
                continue
            report.refused.append(
                f"{key}: {prev_rec.video_id} -> {rec.video_id}: {why}")
            flush(run)
            run = [span]
        flush(run)

    out.sort(key=lambda s: (s.frame_start, s.table.key()))
    return out, report


def _merge_within(run: list[TableSession]) -> TableSession:
    """Lay several spans of one table, from ONE file, onto one session.

    Nothing is rewritten. The spans already share a frame index and a clock,
    so the join is a concatenation: the gap stays in the frame numbers and
    every wall-clock tolerance in the tracker reads it as the pause it was.
    The session keeps the id it had when it began, so a rejoin never mints a
    new `table_session_id` for a span that already existed.
    """
    obs = [o for s in run for o in s.observations]
    lead = run[0]
    return TableSession(
        table_session_id=lead.table_session_id,
        video_id=lead.video_id,
        table=lead.table,
        frame_start=lead.frame_start,
        frame_end=run[-1].frame_end,
        observations=obs,
    )


def rejoin_within(sessions: list[TableSession], *, fps: float,
                  max_gap_s: float = REJOIN_GAP_S
                  ) -> tuple[list[TableSession], StitchReport]:
    """Close the seams `tracker.SESSION_GAP_S` opened inside one recording.

    Takes the sessions of a SINGLE recording and returns them with any span
    of one table that the detector merely lost, and that the roster and the
    stacks say carried on, joined back together. Refusals are reported the
    same way `stitch` reports its own, because the refusal is the half worth
    reading: a table really left and rejoined must stay two sessions.
    """
    report = StitchReport()
    by_table: dict[str, list[TableSession]] = collections.defaultdict(list)
    for s in sessions:
        by_table[s.table.key()].append(s)

    out: list[TableSession] = []
    for key, spans in by_table.items():
        spans.sort(key=lambda s: s.frame_start)
        run = [spans[0]]
        for span in spans[1:]:
            ok, why = continues_within(run[-1], span, fps=fps,
                                       max_gap_s=max_gap_s)
            if ok:
                left = _edge(run[-1].observations, "end")
                right = _edge(span.observations, "start")
                agree = [s for s in sorted(set(left) & set(right))
                         if left[s][0] and left[s][0] == right[s][0]]
                unmoved = [s for s in agree
                           if left[s][1] is not None and right[s][1] is not None
                           and abs(left[s][1] - right[s][1]) <= UNMOVED]
                report.seams.append(Seam(
                    table=key, before=run[-1].table_session_id,
                    after=span.table_session_id,
                    video_before=run[-1].video_id, video_after=span.video_id,
                    gap_s=(span.frame_start - run[-1].frame_end) / fps,
                    seats_agreeing=len(agree), stacks_unmoved=len(unmoved)))
                run.append(span)
                continue
            report.refused.append(f"{key}: {why}")
            out.append(_merge_within(run) if len(run) > 1 else run[0])
            run = [span]
        out.append(_merge_within(run) if len(run) > 1 else run[0])

    out.sort(key=lambda s: (s.frame_start, s.table.key()))
    return out, report
