"""Frame states -> table sessions -> hands.

A table session is one contiguous span in which a table is visible in a
window. Its identity is the parsed title, NOT the window: windows get closed,
reopened and retiled, and the same screen position hosts different tables over
time. Leaving a table and rejoining it later in the same recording is a NEW
session even though the TableId is identical, because stacks, seating and
opponents have all moved on -- contiguity is part of the identity, which is why
frame_start is in the session key.

Hands hang off the session, never off the video.

Hands carry seats, stacks, board, pot, button, any exposed cards, and an action
sequence from two independent channels: `actions` from actions.py, which reads
badges and eliminates, and `commitments` from commitments.py, which reads money
off the stacks. They are kept apart on purpose so they can disagree visibly.

This docstring used to say `actions` stays empty, because at 1 fps the turn
order could not be reconstructed -- 13-27% of turns last under one second, so
actions were missed outright rather than merely mistimed. That is no longer
where this stands: INGEST_FPS is 8.0 and order ambiguity within a street is
gone (32 ambiguous preflop actions at 2 fps, none at 8). What survives of the
old warning is that `actions` is a LOWER BOUND, not a transcript -- roughly
half the seats dealt into a hand are still never witnessed acting, which is a
limit of reading the bet label and not of the sampling rate. Anything built on
it must say which channel it rests on; see `order` on an Action.
"""

from __future__ import annotations

import collections
import dataclasses
from dataclasses import dataclass, field

from .frame import FrameState, TableState
from . import actions as actions_mod
from . import commitments as commitments_mod
from . import pots as pots_mod
from .frame import MAX_HOLE_CARDS
from .model import Hand, Occlusion, Seat, TableId, hand_id, table_session_id

# Four tolerances below are WALL-CLOCK, in seconds, and are converted to a
# frame count against the sampling rate by _frames(). They were calibrated at
# 1fps, where seconds and frames happen to coincide, and were stored as frames
# -- so raising --fps shrank every one of them in proportion. Measured on a
# 120s slice: at 4fps the parse returned 34 "hands" with a median length of
# 2.8s instead of 17 at 19.0s, because boundary signals that belong to one
# hand stopped merging. Scaling them by fps restored 17 hands at 20.0s.
#
# A table that vanishes for longer than this starts a new session when it
# comes back. One frame of absence is a detection miss; a real table change is
# not that brief.
SESSION_GAP_S = 3.0

# ...and how far apart two spans of one table may be, inside ONE recording,
# and still be rejoined once the roster and the stacks corroborate
# (stitch.continues_within). The counterpart to the line above: SESSION_GAP_S
# says when to SPLIT on absence alone, this says how far the evidence may
# reach to undo a split that absence alone cannot justify. A table blanked by
# a dialog, a raised window or a retile comes back in seconds; a table
# genuinely left and rejoined is gone for far longer, and the stack rule
# refuses it anyway if a pot was paid while it was out of sight.
#
# MEASURED 2026-12-15 on all 70 recordings (`scripts/edge_census.py`, stored
# notes only, docs/stats.md 40). 2,558 within-file seams. The curve is flat
# past here and the choice is not delicate:
#
#       limit   joined/seams   sessions   edge flags   clean   hands
#   as parsed        0/2558        2990         5003    3758   12382
#         10s      433/2558        2557         4253    3807   11952
#         60s      634/2558        2356         3884    3847   11759
#        300s      638/2558        2352         3877    3848   11758
#
# 60 -> 300 buys four joins and one clean hand, so there is nothing above
# this worth the exposure, and 10 leaves 200 joins on the table.
REJOIN_GAP_S = 60.0

# Two boundary signals this close together are one boundary, not two: the
# button is occluded by the dealing animation at exactly the moment the board
# clears, so the two signals routinely disagree by a frame.
MERGE_S = 2.0

# A pot that merely FALLS has not necessarily reset. Measured on this corpus a
# pot drops mid-hand when an uncalled bet is returned -- Purple 01 went
# 8.4 -> 6.3 with the board still showing three cards and the button unmoved,
# and Purple 27 went 61.8 -> 30.9, exactly halved, likewise mid-hand. Those are
# "hand over", not "new hand".
#
# A real reset lands near the opening pot: blinds plus antes. Observed opening
# pots were 2.7-4.1 BB against an estimate of 3.3, a ratio of at most 1.24,
# while the nearest false candidate sat at 1.9x. The multiplier goes between.
POT_RESET_FACTOR = 1.5

# Hole cards must persist to be believed. During the flop deal the cards are
# still in flight, so two of them sit close together and can group as a pair
# whose centroid falls near a seat -- measured on Purple 01, the flop's 6d and
# 3c were attributed to seat 3 for exactly one frame out of thirty-one. A real
# exposure lasts: 3 frames at a fast showdown, 17-19 at a slow one, 6-14 for
# the hero's own cards. Two agreeing frames separates them.
# ...and the test is made in FRAMES, because that is what the note above
# measures and what the note on PRESENCE_MIN_FRAMES learned the hard way: this
# was `_frames(MIN_CARD_S, fps)`, which meant two frames at the 1 fps it was
# written for and sixteen at the 8 fps the ingest runs now -- stricter than
# every real exposure it lists. Two agreeing frames is the rule; the flop in
# flight is refused by the board rule in `_hand` instead, since at 8 fps the
# dealing animation outlasts any frame count worth using here.
MIN_CARD_FRAMES = 2
# A LONE card is a different question and keeps the old persistence test, in
# seconds. MEASURED: relaxing both to two frames took the half-read fault UP,
# 1192 hands -> 1365, because a seat that merely glimpsed one card for three
# frames used to come back holding nothing and now comes back holding one --
# which IS the half-read fault. The asymmetry is also what the exposures say:
# a PAIR is only visible for the flash at a showdown, while a seat that really
# is holding a card holds it from the deal, so persistence is cheap to ask of
# a single read and expensive to ask of a pair.
MIN_LONE_CARD_S = 2.0
# How many seats must light up at once to mean a deal. Two, so that a single
# misread plate cannot start a hand: measured on the 60-frame slice, every real
# deal raised the count by at least 3 and nothing inside a hand ever rose.
DEAL_RISE = 2

# A button that moves and moves back one frame later did not move. Dealer
# detection is 95-98% and its measured failure mode is exactly this: a
# single-frame excursion to a neighbouring seat (Purple 01 read 2,3,4,3,3;
# Purple 08 read 2,3,2,3,3). Requiring the new seat to hold for two consecutive
# reads rejects the flicker without hiding a real move, which lasts a whole hand.
# MEASURED AND REFUTED 2026-12-13, do not retry either: voting the post-deal
# span by MODAL instead of asking it to settle (8e17081, reverted in 37d0f2b).
# It cost 2 clean hands and ADDED 14 audit refusals, and step-0 pairs -- the
# very thing it was aimed at -- rose 1030 -> 1036. Taken with the refutation
# below, the finding is about the window and not about the acceptance test:
# **the post-deal span does not contain a better button read than the
# whole-record modal already gives.** Relaxing the test one way (two frames)
# and the other (a modal) moves the audit by single hands in the wrong
# direction. Three quarters of the refusals are step-0 pairs and the question
# to ask of them is whether the adjacency rule is sound, not how the disc is
# voted on.
# MEASURED AND REFUTED 2026-12-13, do not retry: making this a two-FRAME test
# (6fa5006, reverted in 4b025ef) on the grounds that the note above says "two
# consecutive reads" and 2.0s is sixteen frames at 8 fps. It halved the clean
# count, 1217 -> 662 of 4749 hands, and moved exactly one fault: "the button
# settles in N places" went 177 hands -> 1781. At two frames the disc SETTLES
# on every brief excursion instead of being rejected, so a record sees several
# buttons and reads as several hands. The seconds here are load-bearing, and
# the note's own failure mode is what they reject. It also did not do what it
# was meant to: the audit was unmoved (1290 -> 1296 hands, contradict shape
# 979 -> 980), so the settle test is NOT what refuses a stale post-deal read.
BUTTON_HOLD_S = 2.0

# A board that has really been cleared STAYS cleared: the next hand has to be
# dealt and bet before a flop appears, and preflop runs a median of 22s on this
# corpus. A misread lasts a frame or two. So a drop is only believed once the
# lower count holds for this long, which is what separates them -- and unlike a
# median it also rejects a TWO-frame misread. Kept well under the shortest
# plausible preflop so a genuine new hand is never missed.
BOARD_CLEAR_HOLD_S = 3.0
# How long a grown stack must hold to count as a pot awarded rather than a
# misread, and by how much it must have grown. The fraction is there because
# the stack read is OCR of small text and a 100 BB stack read as 101 is a
# damaged glyph, not a win; a pot worth winning is a double-digit fraction of
# a stack. RUNG_TOL beside it keeps a SHORT stack from being grown by
# rounding.
STACK_HOLD_S = 3.0
RISE_TOL = 0.02
# In big blinds, the same floor `commitments.RUNG_TOL` uses on the same
# reads: below it a difference is rounding on the plate, not money.
STACK_TOL = 0.25
# How far past a record's own last frame to look for the felt clearing, and
# how many of its last frames must agree about the board before that sweep is
# accepted as this hand's ending. See the note beside `swept` in `_hand`.
SWEEP_S = 3.0
TAIL_FRAMES = 4
# How far past a record's end to look for the button moving on, or for the
# next deal. Longer than SWEEP_S because the button has to settle inside it.
ENDING_S = 5.0


def _frames(seconds: float, fps: float) -> int:
    """A wall-clock tolerance as a number of sampled frames, never below 1."""
    return max(1, round(seconds * fps))


@dataclass
class Observation:
    """One table's state in one frame."""

    frame: int
    table: TableState
    # Position in the SOURCE video. The frame index counts sampled frames, so
    # it means nothing once --fps changes between parses; t_ms is the only
    # figure that still points at the same moment (video.iter_frames).
    t_ms: int | None = None
    # Which recording this frame was read from. The same as the session's
    # video for every observation of an ordinary session, and NOT the same
    # once a session is stitched across a recording that stopped and restarted
    # (railbird/stitch.py): the span is then one table session drawn from two
    # files, and each hand must still be attributed to the file it was read
    # from, so the attribution rides on the observation rather than on the
    # session.
    video_id: str | None = None


@dataclass
class TableSession:
    table_session_id: str
    video_id: str
    table: TableId
    frame_start: int
    frame_end: int
    observations: list[Observation] = field(default_factory=list)


@dataclass
class Boundary:
    frame: int
    reasons: list[str]


# How far apart two spellings of one pool may be, and still be one pool.
# Two, because the measured slips are an inserted or swapped character
# ("Purple" -> "Punrple", "Punple"); more would start reaching real names.
POOL_MAX_EDITS = 2


def _edits(a: str, b: str) -> int:
    """Levenshtein distance. Small strings, so the simple table is fine."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _canonical_pools(states: list[FrameState]) -> dict[tuple, str]:
    """Map a misread pool name back onto the pool the table really has.

    The title IS the table's identity (CLAUDE.md), so a single-character slip
    in the pool name forks one table into two. Measured on a 1436x1052
    recording: 27 of 75 hands read "Punrple" for "Purple" and one read
    "Punple", which turned 6 real tables into 38 table sessions -- most of
    them one hand long, so half of all hands were flagged as truncated for
    being the first or last of a session that should never have existed.

    This is NOT a vocabulary of GG's pool names. A hardcoded list would reject
    a pool that is simply new, and nothing here knows what GG offers. A
    variant is corrected only when the SAME table -- same game, same number,
    same stakes -- was ALSO read with a nearly identical pool name that is
    more common. The evidence is internal to the recording.

    Deliberately limited to the pool. A slip in the stakes or the table number
    would fork a table just as badly, but merging on those risks fusing two
    genuinely different tables, and neither has been measured misreading.
    """
    counts: dict[tuple, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for fs in states:
        for t in fs.tables:
            if t.table is not None:
                counts[_pool_group(t.table)][t.table.pool] += 1

    fixes: dict[tuple, str] = {}
    for group, seen in counts.items():
        if len(seen) < 2:
            continue
        ranked = seen.most_common()
        for pool, n in ranked:
            for better, m in ranked:
                if m > n and _edits(pool, better) <= POOL_MAX_EDITS:
                    fixes[group + (pool,)] = better
                    break
    return fixes


def _pool_group(table: TableId) -> tuple:
    """Everything about a table's identity except which pool it was read as."""
    return (table.game, table.table_no, table.sb, table.bb, table.ante)


# The GAME field forks a table exactly as the pool does, and it has now been
# measured doing it: one recording read "WNLHA" for "NLHA" on 574 window reads
# across three tables, plus "NUHA" and "NCHA" on a dozen more. Same vote, same
# evidence-internal-to-the-recording rule, keyed on everything else.
GAME_MAX_EDITS = 1


def _game_group(table: TableId) -> tuple:
    """Everything about a table's identity except which game it was read as."""
    return (table.pool, table.table_no, table.sb, table.bb, table.ante)


def _canonical_games(states: list[FrameState]) -> dict[tuple, str]:
    """Map a misread game name back onto the game the table really has.

    See `_canonical_pools`: this is the same vote on the other text field, and
    it is kept separate rather than folded in because the two are keyed on
    different groups -- a table whose POOL is doubtful cannot vote on its game
    and the other way round, so they are applied one after the other.
    """
    counts: dict[tuple, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for fs in states:
        for t in fs.tables:
            if t.table is not None:
                counts[_game_group(t.table)][t.table.game] += 1
    fixes: dict[tuple, str] = {}
    for group, seen in counts.items():
        if len(seen) < 2:
            continue
        ranked = seen.most_common()
        for game, n in ranked:
            for better, m in ranked:
                if m > n and _edits(game, better) <= GAME_MAX_EDITS:
                    fixes[group + (game,)] = better
                    break
    return fixes


def _ante_group(table: TableId) -> tuple:
    """One table, named by everything the ante is not part of.

    The pool and the table number name a table within a recording (CLAUDE.md:
    table_no is unique within a pool), and the blinds are carried along
    because two tables cannot share a pool and a number at different stakes.
    So a vote keyed on this cannot fuse two tables; it can only reunite one.
    """
    return (table.game, table.pool, table.table_no, table.sb, table.bb)


def _canonical_antes(states: list[FrameState]) -> dict[tuple, float]:
    """The ante each table was read with, where any read gave one.

    THE REASON THIS EXISTS. A narrow window cuts the title off after the
    blinds, so the same table reads as "NLHA Red 12 - $0.10 / $0.25" in one
    frame and with "($0.05) [8]" in the next. The ante is part of
    `TableId.key()`, so ante=None and ante=0.05 are two tables, and the
    one-hand sessions come straight back. The table says what its own ante is
    in every frame wide enough to show it; this takes the commonest answer and
    gives it to the reads that were cut short.

    `_canonical_pools` says it is deliberately limited to the pool because a
    slip in the stakes was never measured misreading. That is no longer true
    of the ante, which is not slipping but MISSING, on 16.5k window reads of
    one recording. The vote is still only over what the recording itself saw.
    """
    counts: dict[tuple, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for fs in states:
        for t in fs.tables:
            if t.table is not None and t.table.ante is not None:
                counts[_ante_group(t.table)][t.table.ante] += 1
    return {group: seen.most_common(1)[0][0] for group, seen in counts.items()}


def canonicalise(states: list[FrameState]):
    """One function that puts every read of a table onto the same identity.

    Three votes, applied in order -- game, pool, ante -- because each is keyed
    on the fields the others have already settled. Returns a callable so the
    caller holds no vote tables, and so the SAME correction runs wherever a
    read is turned into an identity.
    """
    games = _canonical_games(states)
    pools = _canonical_pools(states)
    antes = _canonical_antes(states)

    def fix(table: TableId) -> TableId:
        better = games.get(_game_group(table) + (table.game,))
        if better is not None:
            table = dataclasses.replace(table, game=better)
        better = pools.get(_pool_group(table) + (table.pool,))
        if better is not None:
            table = dataclasses.replace(table, pool=better)
        ante = antes.get(_ante_group(table))
        if ante is not None and ante != table.ante:
            table = dataclasses.replace(table, ante=ante)
        return table

    return fix


def table_sessions(states: list[FrameState], video_id: str,
                   gap: int | None = None, *,
                   fps: float = 1.0) -> list[TableSession]:
    """Group frame states into contiguous per-table spans."""
    if gap is None:
        gap = _frames(SESSION_GAP_S, fps)
    fix = canonicalise(states)
    by_key: dict[str, list[Observation]] = collections.defaultdict(list)
    for fs in states:
        for t in fs.tables:
            if t.table is None:
                continue          # unidentified window: no session to hang it on
            better = fix(t.table)
            if better != t.table:
                t = dataclasses.replace(t, table=better)
            by_key[t.table.key()].append(
                Observation(fs.frame_index, t, fs.t_ms, video_id=video_id))

    sessions: list[TableSession] = []
    for obs in by_key.values():
        obs.sort(key=lambda o: o.frame)
        obs = _one_per_frame(obs)
        run: list[Observation] = []
        for o in obs:
            if run and o.frame - run[-1].frame > gap:
                sessions.append(_session(run, video_id))
                run = []
            run.append(o)
        if run:
            sessions.append(_session(run, video_id))
    sessions.sort(key=lambda s: (s.frame_start, s.table.key()))
    return sessions


def _one_per_frame(obs: list[Observation]) -> list[Observation]:
    """One reading per frame: the same table can be drawn in two windows.

    GG lets a table be open twice -- a second window on the same table, or a
    window left behind when the table was reopened elsewhere -- and
    `table_sessions` groups by the table's identity, so both windows' readings
    of one frame land in one session with the SAME frame index.

    That is not a harmless duplicate. `build_hands` cuts a group wherever an
    observation's frame is a boundary, and it tested every observation, so the
    second reading of a boundary frame opened a SECOND group: a one-frame
    phantom hand whose frame_start is the real hand's. `hand_id` is
    (video, table session, frame_start), so the two collided, and the loader's
    `INSERT OR REPLACE INTO hands` silently kept one row while BOTH hands'
    occlusion rows piled under its id -- which is how a hand with no fault of
    its own came back `ok` carrying its twin's.

    MEASURED on the corpus 2026-12-17: 357 of 23,773 hands, all in one
    recording, every pair sharing a frame_start, every pair one real hand and
    one of a single frame, and all 35 of the `ok` hands carrying a demoting
    fault were such a pair.

    Which reading to keep is decided by what the window shows, not by its slot:
    a window cut off at the capture edge loses plates and cards (docs/capture.md),
    so an unclipped reading wins, then the one that read more stacks, more
    seats, and a pot.
    """
    out: list[Observation] = []
    for o in obs:
        if out and out[-1].frame == o.frame:
            if _read_more(o) > _read_more(out[-1]):
                out[-1] = o
            continue
        out.append(o)
    return out


def _read_more(o: Observation) -> tuple:
    t = o.table
    return (not t.clipped,
            sum(1 for s in t.seats if s.stack is not None),
            len(t.seats),
            t.pot is not None)


def _session(run: list[Observation], video_id: str) -> TableSession:
    table = run[0].table.table
    assert table is not None
    start = run[0].frame
    return TableSession(
        table_session_id=table_session_id(video_id, table, start),
        video_id=video_id,
        table=table,
        frame_start=start,
        frame_end=run[-1].frame,
        observations=list(run),
    )


def _opening_pot(t: TableState) -> float:
    """Blinds plus antes, in big blinds -- what a fresh hand's pot looks like."""
    bb = t.table.bb if t.table and t.table.bb else 1.0
    sb = t.table.sb if t.table else 0.0
    ante = (t.table.ante or 0.0) if t.table else 0.0
    seats = t.max_seats or len(t.seats) or 9
    return (sb + bb + seats * ante) / bb


def _stable_buttons(raw: list[int | None], hold: int = 2) -> list[int | None]:
    """Drop single-frame button excursions; see BUTTON_HOLD_S."""
    out: list[int | None] = []
    for i, v in enumerate(raw):
        if v is None:
            out.append(None)
            continue
        run = 1
        for j in range(i + 1, len(raw)):
            if raw[j] != v:
                break
            run += 1
        for j in range(i - 1, -1, -1):
            if raw[j] != v:
                break
            run += 1
        out.append(v if run >= hold else None)
    return _no_returns(out)


def _runs(seq: list[int | None]) -> list[tuple[int, int, int]]:
    """Runs of equal non-None readings as (value, first index, last index).

    Gaps are stepped over rather than ending a run, the same way the button
    comparison in `hand_boundaries` steps over them: the button is occluded by
    the dealing animation at precisely the frame it moves, so treating a gap
    as a change invents the transitions being looked for.
    """
    runs: list[list[int]] = []
    for i, v in enumerate(seq):
        if v is None:
            continue
        if runs and runs[-1][0] == v:
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
    return [(v, a, b) for v, a, b in runs]


def _no_returns(seq: list[int | None]) -> list[int | None]:
    """Remove button excursions that the rules of the game forbid.

    The button advances one seat and NEVER comes back, so a reading of the
    shape A -> B -> A contains a misread. That is a rule rather than a
    threshold, and it is worth having because the hold filter above cannot
    catch these: the flicker is between two ADJACENT plates, and it holds for
    two to four seconds, far longer than a single-frame excursion.

    Which side is wrong is not given by the rule, so only the unambiguous case
    is acted on -- B shorter than BOTH neighbouring A runs, making it the
    minority reading on either side. A long B between two short A runs is left
    alone, because there the data genuinely does not say.

    Measured on recording A, 300s: of 30 button advances over four table
    sessions, 11 were impossible returns, and ONE session held 10 of them --
    its runs read 3,4,3,4,3,4,3,4,3,4,5,6,5,6, an oscillation between two
    adjacent seats rather than a button going round a table. This pass takes
    that session from 13 advances to 5 and kills the two spurious hand
    boundaries it was producing, each firing five frames after a real one
    while the same deal was still animating.

    The two returns it leaves are the honest residue: that session's button
    cannot be trusted, which is now visible instead of being averaged in.
    """
    out = list(seq)
    while True:
        runs = _runs(out)
        for k in range(1, len(runs) - 1):
            (pv, pa, pb), (v, a, b), (nv, na, nb) = runs[k - 1:k + 2]
            if pv != nv:
                continue
            if (b - a) >= (pb - pa) or (b - a) >= (nb - na):
                continue
            for i in range(a, b + 1):
                if out[i] is not None:
                    out[i] = pv
            break
        else:
            return out


def _median3(values: list[int]) -> list[int]:
    """Three-frame median, to ride out the one-frame dip the deal animation
    puts in the lit-seat count."""
    if len(values) < 3:
        return list(values)
    out = list(values)
    for i in range(1, len(values) - 1):
        out[i] = sorted(values[i - 1:i + 2])[1]
    return out


def _lit_series(tables: list[TableState]) -> list[int]:
    """How many plates are lit per frame, cleaned the two ways it must be.

    A frame that read NOTHING is carried over rather than taken at face
    value: it has no lit plates because it has no plates, and read literally
    it is the whole table folding at once. Then a three-frame median, because
    the dealing animation slides cards over the plates and drops the count for
    a single frame (8, 3, 9), which otherwise reads as a mass fold followed by
    a fresh deal.
    """
    counted: list[int] = []
    for t in tables:
        if t.unread:
            counted.append(counted[-1] if counted else 0)
        else:
            counted.append(sum(1 for st in t.seats if st.has_cards))
    return _median3(counted)


def _stack_series(tables: list[TableState]) -> dict[int, list[float | None]]:
    """Each seat's stack per frame, with unread frames left as None.

    An unread frame is NOT carried over, unlike the lit count and the board:
    those are carried because a missing reading there reads as a positive
    statement (nobody holding cards, empty felt) and a stack has no such
    default. A gap is simply a gap, and `_risen` steps over it.
    """
    out: dict[int, list[float | None]] = {}
    for i, t in enumerate(tables):
        for st in t.seats:
            row = out.setdefault(st.seat, [None] * len(tables))
            row[i] = st.stack
    return out


def _risen(series: list[float | None], hold: int) -> list[int]:
    """Indices where this stack grew and HELD the higher value.

    The rise has to stick, for the same reason the board clearing does: a
    misread pops straight back, and this corpus has stack reads an order of
    magnitude out. So a rise counts when a later read agrees with it within
    `RISE_TOL` and nothing inside the holding window falls back to the level
    it came from. Reads are compared to the running MINIMUM rather than to
    the previous reading, so a rise is measured against the lowest the stack
    had got to and not against a neighbouring misread.

    `RISE_TOL` keeps `STACK_TOL` from being the whole test on a big stack: a
    100 BB stack read as 101 is a damaged glyph, and a pot worth winning is
    a larger share of a stack than that.

    The index is the rise itself, and the one alternative was MEASURED AND
    REVERTED (685b7f2, undone here). Returning the CORROBORATING read
    instead was meant to leave the ended hand the frames showing its pot
    being awarded, which cutting at the rise takes away -- "players still
    holding cards with no showdown" is 1.1% of hands without this signal and
    10.4% with it. One read later made that WORSE, 13.5%, and cost 117 clean
    hands (3991 -> 3874, 74 artifacts, both sides over a frozen copy of the
    corpus). The reason is the cadence: a plate often goes unread for a long
    stretch, so "one read later" is not one frame later, and the boundary
    lands past the next deal -- a record then holds the end of its own hand
    plus the deal of the next, which is the same fault from the other side.
    The placement is not a tuning knob; if the ended hand is to keep its
    award the fix belongs in where the candidate SLIDES to, not in which
    read it is taken from.
    """
    out: list[int] = []
    floor: float | None = None
    for i, v in enumerate(series):
        if v is None:
            continue
        if floor is None:
            floor = v
            continue
        if v > floor * (1 + RISE_TOL) and v > floor + STACK_TOL:
            after = [w for w in series[i + 1:i + 1 + hold] if w is not None]
            if (any(abs(w - v) <= max(STACK_TOL, v * RISE_TOL) for w in after)
                    and not any(w <= floor + STACK_TOL for w in after)):
                out.append(i)
                floor = v
                continue
        floor = min(floor, v)
    return out


def _deal_indices(lit: list[int], *, merge: int = 0) -> set[int]:
    """Frames at which cards were dealt: the lit count can only FALL within a
    hand, because folding is irreversible, so a rise of DEAL_RISE is a deal.

    ONE DEAL, not one rise. GG lights the plates in two steps about a second
    and a half apart, so an ordinary deal raises the count twice -- measured
    at 8 fps, a tight peak at 11-15 frames apart against real next hands at 40
    frames and more (docs/stats.md 56). `merge` is how close two rises may be
    and still be the same animation, in frames; 0 keeps every rise, which is
    what the callers that have no frame rate to hand get.

    This is a rule rather than a threshold -- a hand is dealt once -- and it
    has to live HERE rather than in `collapses_into`, whose chaining bound
    refuses a collapse with a deal lying between the two boundaries. For the
    second rise that intervening deal IS the animation's own first rise, so
    the guard that stops an orbit of preflop hands from chaining is exactly
    the guard that kept the sliver. `scripts/two_deal_probe.py` already
    coalesced rises this way to measure them at all (53); the tracker did not.
    """
    rises = sorted(i for i in range(1, len(lit))
                   if lit[i] - lit[i - 1] >= DEAL_RISE)
    if merge <= 0:
        return set(rises)
    kept: list[int] = []
    for i in rises:
        if kept and i - kept[-1] <= merge:
            continue
        kept.append(i)
    return set(kept)


def hand_boundaries(obs: list[Observation], *,
                    fps: float = 1.0) -> list[Boundary]:
    """Frames at which a new hand begins, with the evidence for each.

    Three independent signals, because no one of them fires on every hand:

      button moved   the button advances exactly once per hand, so this is the
                     primary signal -- but it is occluded by the dealing
                     animation at precisely the moment it matters.
      board cleared  unambiguous, but a hand that ends preflop never shows a
                     board, so consecutive preflop-only hands would merge.
      seats dealt in the count of lit plates only FALLS within a hand -- nobody
                     un-folds -- so a rise is the next hand being dealt. Also
                     primary, and it is the one signal that still fires when
                     the button is occluded for a long stretch.
      pot reset      catches those preflop-only hands; pots only grow within a
                     hand.
    """
    reasons: dict[int, list[str]] = collections.defaultdict(list)

    # Primary: the button. It advances exactly once per hand by the rules of the
    # game, which no other signal here can claim. Gaps are stepped over rather
    # than ending the comparison -- the button is occluded by the dealing
    # animation at precisely the frame it moves, so insisting on consecutive
    # readings loses the very transitions being looked for.
    merge = _frames(MERGE_S, fps)
    buttons = _stable_buttons([o.table.dealer_seat for o in obs],
                              _frames(BUTTON_HOLD_S, fps))
    last = None
    for i, seat in enumerate(buttons):
        if seat is None:
            continue
        if last is not None and seat != last:
            reasons[obs[i].frame].append(f"button moved {last}->{seat}")
        last = seat

    # Also primary: board cards cannot disappear within a hand.
    #
    # It is also the signal most easily fooled, and it was: taken raw, a SINGLE
    # misread frame split a hand in two. Measured on this corpus, 20% of hands
    # came out shorter than 8 seconds against a 29-second median, 18 of those
    # had reached the flop, and 24% of all flop-reaching hands had no preflop
    # action at all -- their preflop belonged to the fragment before the split.
    # That is what made VPIP look understated. A real example, read at 8 fps:
    # the board went 5 -> 1 -> 5 cards across three frames.
    #
    # So the sequence is cleaned before any drop is believed, the same way the
    # lit-seat count already is:
    #   1. A board of 1 or 2 cards is not a short board, it is a MISREAD -- no
    #      street deals one or two cards. Such frames are carried over from the
    #      last believable reading rather than taken at face value.
    #   2. Then a three-frame median, so a lone bad frame cannot fire it.
    #   3. A frame that read NOTHING is not a reading of empty felt. Its board
    #      is empty because nothing was looked at, so it is carried over the
    #      same way a misread is -- see TableState.unread.
    believable: list[int] = []
    for o in obs:
        n = len(o.table.board)
        if n in (1, 2) or o.table.unread:
            n = believable[-1] if believable else 0
        believable.append(n)
    board = _median3(believable)
    hold = _frames(BOARD_CLEAR_HOLD_S, fps)
    for i in range(1, len(board)):
        if board[i] >= board[i - 1]:
            continue
        # Believe the drop only if it STICKS. A new hand keeps its cleared
        # board until its own flop; a misread pops straight back up. The tail
        # of the session counts as holding -- a drop in the last few frames
        # has nothing after it to contradict it.
        after = board[i:i + hold]
        if any(v > board[i] for v in after):
            continue
        reasons[obs[i].frame].append(
            f"board cleared {board[i - 1]}->{board[i]}")

    # Also primary: the number of seats still in the hand. Within a hand it can
    # only fall, because folding is irreversible -- the same kind of rule that
    # makes the button trustworthy. A rise means cards were dealt.
    #
    # This matters most where the button fails. Over a 300s parse the button
    # was invisible for stretches of up to 79 frames, and hands merged: one ran
    # 103 frames against a 36-frame median, and 31 actions were flagged as
    # coming from a seat that had already folded -- the signature of two hands
    # read as one.
    #
    # The count is median-filtered first. The dealing animation slides cards
    # over the plates and drops the count for a single frame (8, 3, 9), which
    # would otherwise read as a fold and then a deal.
    #
    # A frame that read nothing is carried over here too: it has no lit plates
    # because it has no plates, and taken at face value it reads as the whole
    # table folding at once and then being dealt back in.
    lit = _lit_series([o.table for o in obs])
    for i in sorted(_deal_indices(lit, merge=merge)):
        reasons[obs[i].frame].append(f"seats dealt in {lit[i - 1]}->{lit[i]}")

    # Also primary, and the one channel none of the signals above reads: the
    # STACKS. A seat's stack can only fall while a hand is being played --
    # chips leave it to the middle and nothing comes back until a pot is
    # awarded -- so a stack seen to GROW, and hold the higher value, is a
    # hand that has just ended. The same shape of rule as "folding is
    # irreversible" above, on an independent reading.
    #
    # Every way a stack can grow is a between-hands event, which is what
    # makes this safe to believe: a pot awarded, a top-up (GG will not let
    # one happen mid-hand), or a different player taking the chair. None of
    # them can occur while cards are out, so a boundary at a rise cannot
    # land inside a hand.
    #
    # Why it was added (docs/stats.md 41): the money channel refuses a third
    # of flag-free hands for summing to MORE than the pot caption, and the
    # strongest discriminator over nine measurement rounds is that those
    # hands contain a stack that grew -- 77% of them against 40% of the
    # hands that reconcile and 23% of those that come up short, and 46% of
    # them contain TWO such seats against 3%. Two seats growing means two
    # pots awarded, which cannot happen inside one hand. Charging each seat
    # only what it had committed before its own stack grew was measured
    # first and REFUSED (it wins 3 hands and costs 54): trimming the seats
    # while the pot target still spans both hands leaves the hand short. The
    # record has to be cut, not the money.
    for seat, series in _stack_series([o.table for o in obs]).items():
        for i in _risen(series, _frames(STACK_HOLD_S, fps)):
            reasons[obs[i].frame].append(f"seat {seat}'s stack grew")

    # Corroborating only, never on its own. On a table where every hand folds
    # preflop, the pot after an uncalled bet is returned and the pot at the next
    # hand's blinds are THE SAME NUMBER, so a reset-shaped drop cannot tell a
    # finished hand from a fresh one. Measured on Purple 08 -- which never saw a
    # flop in 60s -- trusting it alone invented two hands out of three.
    for prev, cur in zip(obs, obs[1:]):
        a, b = prev.table, cur.table
        if (a.pot is not None and b.pot is not None and b.pot < a.pot
                and b.pot <= _opening_pot(b) * POT_RESET_FACTOR
                and any(abs(cur.frame - f) <= merge for f in reasons)):
            reasons[cur.frame].append(f"pot reset {a.pot:g}->{b.pot:g}")

    # A hand cannot begin while there are cards on the felt. Boards are swept
    # between hands and the next one has to be dealt and bet before its flop
    # appears -- a median of 18 sampled frames at 2 fps -- so a boundary has a
    # wide window of empty felt to land in, and one that lands outside it is
    # some other signal misfiring mid-hand. This overrules every signal above
    # including the two primary ones, because it is a rule of the game and
    # they are detectors: the button's measured failure mode is a misread that
    # holds for two frames, which is exactly long enough to fire.
    #
    # Measured against three weaker forms on a 300s span. Vetoing only frames
    # where the board GREW -- which is what the "board extends the previous
    # hand's" fragments looked like -- changed NOTHING, byte for byte: those
    # splits fire where a flicker RETURNS, not where the board grows.
    #
    #                      hands  median  2 buttons  relit after  actor
    #                                      in a hand     a fold   recall
    #     no veto             42     16s        26%           14     54%
    #     board grew          42     16s        26%           14     54%
    #     board non-empty     32     30s        22%            7     61%
    #
    # A FOURTH form was tried later and REJECTED; do not rebuild it. The board
    # cannot speak for a preflop-only hand -- it has no board, so every frame
    # of it is empty felt and a boundary may land anywhere inside it, which is
    # where the splits are. The pot can: a fresh hand's pot is the dead money
    # and nothing else, measured to the cent on 15 of 32 hands, so a frame
    # whose pot stands above dead money is mid-hand whatever the felt shows.
    # Used only as a veto, never as evidence FOR a boundary, which is the
    # direction a reset-shaped drop cannot support.
    #
    # It does what it was built for and costs more elsewhere. Across three
    # videos, 244-248 hands:
    #
    #                        hands  median  2 buttons  relit  actor  pot      preflop
    #                                       in a hand   >3f   recall carries  closes
    #     board only           248     33s         1%     27  75.4%      14%      50%
    #     board + fresh pot    244     34s         3%     27  74.4%      10%      51%
    #
    # One hand cut in two falls from 14% of adjacent pairs to 10%, and hands
    # holding two deals rise from 1% to 3% -- it trades one fragment shape for
    # the other, which is the same trade the "last empty frame" placement made
    # and was rejected for. Preflop closure, the thing it was aimed at, moves
    # one point. Carrying an unread pot forward the way the board is carried
    # was far worse again (relit 27 -> 280, two-deal records 6%): the caption
    # often goes unread straight through the next deal, and a failed read is
    # not evidence that the money is still out there.
    #
    # The fragment signatures go to zero under it, but that is partly by
    # construction and is not the evidence. These are: a hand whose frames
    # show the button settled in two places is two hands read as one, and it
    # falls; seats coming back alive after folding halve; hands over 90s and
    # chips-after-folding do not move; and the median span goes from 16s to
    # 30s against a preflop that alone runs a median of 22s on this corpus.
    # Actor recall -- dealt-in players witnessed acting, where the rules say
    # every one of them acted -- gains 7 points.
    # A candidate landing on a board is not discarded, it is MOVED. Dropping
    # it was costing more than the rule saved: 12 of 61 candidates on a 300s
    # span were suppressed and TEN of those were button moves, the one signal
    # the rules make exact. The button is occluded by the dealing animation at
    # the moment it moves and can stay dark for long stretches -- up to 79
    # frames measured -- so the move is often only recognised after the flop,
    # by which time the felt is not empty and the veto killed it. 22% of hands
    # held the button settled in two places as a result: two hands in one
    # record, which is what put a seat committing chips after it had folded in
    # 34 places across 32 hands.
    #
    # Where it moves to needs no tolerance, because the rules give an exact
    # answer: a hand begins when the previous hand's board is SWEPT. So a
    # candidate moves to the FIRST frame of the run of empty felt preceding
    # it -- not the last, which was the first thing tried and was wrong in a
    # way worth recording. Sliding to the last empty frame drops the boundary
    # immediately before the next flop, handing the new record one preflop
    # frame and then a board: "board but no preflop" went from 4 hands to 7,
    # trading one fragment shape for another.
    #
    # The run may not start earlier than the previous boundary, since that
    # hand had to happen too. If there is no empty felt between the two at
    # all the boundary cannot be placed; the record is then two hands, and
    # _validity catches that from the hand itself -- the button settled in
    # two places -- which is a better place for it than bookkeeping carried
    # out of here.
    # ONE RUN OF EMPTY FELT HOLDS AT MOST ONE DEAL, so it holds at most one
    # boundary. This is the other half of the slide, and without it the slide
    # bought a new fault: the sweep and the deal are two detections of the
    # same hand start, a second or two apart, and both were kept. The dealing
    # gap became a record of its own -- the signature, read at 8 fps
    # (docs/stats.md section 10):
    #
    #     FLAG btn=1 vote=0.77 n= 13 partial dur= 2.1s board=0   <- a sliver
    #     FLAG btn=1 vote=1.00 n=488 ok      dur=60.9s board=5   <- the hand
    #
    # 19 of the 24 hands the positions audit refused at 8 fps were pairs like
    # this, and BOTH members are flagged -- the sliver because it witnessed no
    # action, the real hand because its neighbour holds the same button, which
    # the rules forbid. So one spurious boundary costs two hands.
    #
    # The repair is a rule, not a tolerance: between the sweep and the deal no
    # poker is played, so a hand that began at the sweep cannot begin again at
    # the deal. MERGE_S cannot express it -- the gap measures 1.6s against a
    # 2.0s window, so it very nearly worked, which is worse than not working.
    #
    # THREE GUARDS, and each one is a rule rather than a threshold. They are
    # what keeps this from CHAINING, which is what kept the rejoin-afterwards
    # version of this repair out of the tree: an orbit of preflop-only hands
    # sits inside ONE run of empty felt, because a hand that never sees a flop
    # never puts a card on the felt, so the board cannot separate them.
    #
    #   - The earlier boundary must not itself be a deal. A deal starts a hand
    #     outright; a sweep is only the preface to the next one. So a sweep
    #     collapses forward into a deal and a deal never does.
    #   - The later boundary must BE that deal. A button move inside the same
    #     empty felt is a new hand by the one rule the game gives exactly --
    #     the button advances one occupied seat per hand and never stands
    #     still -- so a boundary is never collapsed into one. That is also
    #     what makes a button move ACROSS the span harmless, which a first
    #     draft got wrong by refusing one: the disc advances for the hand that
    #     is being dealt, so reading the move at the deal is the button and
    #     the cards agreeing about the same hand start, not two of them.
    #     Refusing it left the repair firing only where the disc stayed dark
    #     through the deal -- on a five-hand span with the move read on time,
    #     every sliver survived.
    #   - No second deal may lie between them. This is the whole of the
    #     chaining bound: an orbit of preflop-only hands is separated by its
    #     deals and by nothing else.
    run_id: list[int | None] = []
    rid = -1
    for i, n in enumerate(board):
        if n != 0:
            run_id.append(None)
            continue
        if i == 0 or board[i - 1] != 0:
            rid += 1
        run_id.append(rid)
    deals = _deal_indices(lit, merge=merge)

    def collapses_into(last_i: int | None, i: int) -> bool:
        """Is boundary `i` the deal of the hand that began at `last_i`?"""
        if last_i is None or last_i >= i:
            return False
        if last_i in deals or i not in deals:
            return False
        if run_id[i] is None or run_id[i] != run_id[last_i]:
            return False
        if any(j in deals for j in range(last_i + 1, i)):
            return False
        return True

    def collapses_back(last_i: int | None, i: int) -> bool:
        """Is boundary `i` the hand that `last_i` already began, read late?

        The mirror of `collapses_into`. That one handles the signals that fire
        BEFORE the cards go out -- the sweep is only the preface to the deal,
        so it collapses forward. This one handles the signals that fire just
        AFTER, and the reason they do is the client: GG deals the next hand
        while the previous pot is still sliding to the winner, and the disc
        advances over the same second.

        `_risen` therefore sees the winner's stack grow a second INTO the hand
        that has already been dealt, and "a stack rise cannot land inside a
        hand" -- true of the award itself -- is not true of when it is SEEN.
        Measured at 8 fps over 12 recordings (docs/stats.md 56): 381 of 2,163
        boundaries land within BUTTON_HOLD_S after a deal, 357 of them carry a
        stack rise, and the gap is a tight 8 to 11 frames. No hand ends one
        second after the cards go out.

        Three guards, all of them rules rather than tolerances:
          - the window is measured from the DEAL, never from the boundary
            being collapsed, so this cannot chain: each deal absorbs what
            lands in the second after it and nothing further.
          - no second deal may lie between the deal and the boundary, which is
            the same bound `collapses_into` carries for the same reason.
          - the deal and the boundary must share ONE run of empty felt. A
            board between them is proof that poker was played after all, and
            at a low `--fps` the merge window is few enough frames to span a
            whole short hand without it (`test_two_hands_whose_boards_
            disagree_stay_two_records` catches exactly that at 2 fps).
        """
        if last_i is None or last_i >= i:
            return False
        cand = [d for d in deals if last_i <= d < i and i - d <= merge]
        if not cand:
            return False
        d = max(cand)
        if run_id[i] is None or run_id[i] != run_id[d]:
            return False
        return not any(j in deals for j in range(d + 1, i))

    empty = [i for i in range(len(board)) if board[i] == 0]
    frame_at = {o.frame: i for i, o in enumerate(obs)}
    placed: dict[int, list[str]] = {}
    for f in sorted(reasons):
        i = frame_at[f]
        if board[i] == 0:
            at, note = i, ""
        else:
            # The collapse happens HERE rather than over the finished list,
            # because a boundary that is going to be collapsed must not become
            # the floor a later candidate slides back to. It was: the deal
            # collapsed into the sweep, the late button move still slid to the
            # frame after the deal, and the sliver came back one frame shorter.
            floor = max((frame_at[g] for g in placed), default=-1)
            back = [j for j in empty if floor < j < i]
            if not back:
                continue
            # Walk to the start of that contiguous empty run: the sweep
            # itself, not the last moment before the next flop.
            at = back[-1]
            while at - 1 > floor and board[at - 1] == 0:
                at -= 1
            note = (f" (seen at frame {f}, placed on the sweep -- the first"
                    f" frame of the empty felt before it)")
        last_i = max((frame_at[g] for g in placed), default=None)
        if collapses_into(last_i, at):
            placed[obs[last_i].frame].extend(
                r + f" (seen at frame {f}, the same empty felt as the hand's"
                f" own sweep)" for r in reasons[f])
            continue
        if collapses_back(last_i, at):
            placed[obs[last_i].frame].extend(
                r + f" (seen at frame {f}, within {MERGE_S:g}s of this hand's"
                f" own deal)" for r in reasons[f])
            continue
        placed.setdefault(obs[at].frame, []).extend(
            r + note for r in reasons[f])
    found = [Boundary(f, placed[f]) for f in sorted(placed)]

    merged: list[Boundary] = []
    for b in found:
        if merged and b.frame - merged[-1].frame <= merge:
            merged[-1].reasons.extend(b.reasons)
        else:
            merged.append(b)
    return merged


def _modal(values):
    """Most common non-None value, and the fraction of reads that agreed."""
    vals = [v for v in values if v is not None and v != ""]
    if not vals:
        return None, None
    counts = collections.Counter(vals)
    top, n = counts.most_common(1)[0]
    return top, n / len(vals)


def _opening_stack(values):
    """The stack a seat began the hand with, and how settled that read was.

    A stack legitimately changes the instant its owner posts or bets, so voting
    across the whole hand -- the way names are voted -- would be meaningless.
    What can be judged is the OPENING RUN: the reads before the number first
    moves and stays moved. Across that run the true value is constant, so any
    disagreement inside it is OCR noise and can be both outvoted and reported.

    A change is only believed once the next read confirms it. That is the
    measured shape of a stack misread: it appears for a single frame and the
    number returns. Taking the first readable value instead, as before, handed
    the whole hand's starting stack to whichever frame happened to come first.

    A GLITCH ON THE FIRST FRAME THAT READS LOW is recovered; one that reads
    high is not, and the asymmetry is a rule of the game rather than a
    preference. The base used to be `vals[0]` outright, which left the whole
    rule standing on the single read it was written to stop trusting: given
    `[91, 100, 100, 100]` the run ended at the second read -- 100 differs from
    the base and the next read confirms it -- so the run was the glitch alone
    and the seat opened the hand on 91 BB at confidence 1.0. A wrong number
    reported as certain, and it is the ceiling on what that seat can commit
    (the `stacks` argument to actions.reconstruct) and the baseline behind
    `committed_pf`.

    What makes that recoverable is the DIRECTION. Chips leave a stack during a
    hand and nothing puts them back until it is over, so a confirmed value
    ABOVE the first read cannot be a real change and the first read is the
    misread. A confirmed value BELOW it can be, and routinely is -- it is the
    blind leaving the stack -- so there the first read stands, which is the
    honest limit the test below pins: a high glitch and a posted blind are the
    same shape and this rule keeps the earlier value.

    Leading reads that lose this way still count in the denominator. They are
    disagreement inside the opening run, which is what the confidence is for.

    Returns (stack, confidence) where confidence is the share of the opening
    run that agreed, or (None, None) when the seat's stack never read.
    """
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    base = vals[0]
    settled = next((v for v, nxt in zip(vals, vals[1:]) if v == nxt), None)
    if settled is not None and settled > base:
        base = settled
    run = []
    for i, v in enumerate(vals):
        # The run ends where the stack leaves its OPENING value and stays
        # gone. Comparing against the previous read instead would end it on
        # the frame a glitch corrects itself, which is the opposite of what
        # is wanted -- the correction is the evidence, not the change.
        if v != base and i + 1 < len(vals) and vals[i + 1] == v:
            break
        run.append(v)
    top, n = collections.Counter(run).most_common(1)[0]
    return top, n / len(run)


def _record_board(g: list[Observation]) -> list[str]:
    """The fullest board this run of frames showed, ignoring the impossible
    ones. No street deals one or two cards, so a read of that length is a
    misread and is no evidence about what is on the felt (the same rule
    `hand_boundaries` and `_validity` apply to it)."""
    cand = [o.table.board for o in g if len(o.table.board) not in (1, 2)]
    return max(cand, key=len, default=[])


def _one_hand(a: list[Observation], b: list[Observation],
              fps: float = 1.0) -> bool:
    """Are these two adjacent records one hand that got cut in two?

    The button advances exactly one occupied seat per hand and never stands
    still, so two ADJACENT records reading the SAME button cannot be two
    hands. That is the same rule `_audit_buttons` applies, read the other way
    round: instead of refusing both halves for contradicting each other,
    rejoin them, which is the repair the contradiction actually points at.

    Two guards, each a rule rather than a threshold:

    - **The board may not un-deal cards.** Within one hand the later frames
      show at least as much board as the earlier ones and the cards already
      out stay out, so the earlier record's board must be a PREFIX of the
      later record's. A fresh deal brings a fresh flop, so two records whose
      boards disagree ARE two hands and one of the two buttons is misread;
      those stay split and the audit refuses them exactly as before, because
      fusing two real hands into one record is worse than two refused ones.
      The direction matters and is not symmetric: a later record showing
      LESS board than the one before it cannot be the same hand continuing,
      whatever the cards say.
    - **The joined span may hold at most one deal.** A hand is dealt once. A
      disc that reads the same seat across a whole orbit -- stuck, or dark and
      carried -- would otherwise swallow the orbit, which is the chaining that
      kept an earlier rejoin out of the tree (docs/stats.md 10).
    """
    btn_a, _ = _modal([o.table.dealer_seat for o in a])
    btn_b, _ = _modal([o.table.dealer_seat for o in b])
    if btn_a is None or btn_a != btn_b:
        return False
    before, after = _record_board(a), _record_board(b)
    if list(after[:len(before)]) != list(before):
        return False
    tables = [o.table for o in a + b]
    return len(_deal_indices(_lit_series(tables),
                             merge=_frames(MERGE_S, fps))) <= 1


def _rejoin_one_hand(groups: list[list[Observation]], fps: float = 1.0
                     ) -> list[list[Observation]]:
    """Rejoin the records that `_one_hand` says are one hand.

    One spurious boundary costs TWO hands, not one: the audit flags the
    fragment for sharing a button with its neighbour and flags the neighbour
    for the same reason, and neither gets a position. Measured over 22
    artifacts before this ran, 893 of 3746 adjacent pairs read the same button
    and the audit refused 1147 of 2439 clean hands -- the single biggest block
    on every positional stat in the project, ahead of the money.

    This is not the rejoin docs/stats.md 10 rejected. That one moved BUTTONS
    to make room for slivers, overruling unanimous per-frame reads on 10 of
    its 15 changes; this moves no read at all, it regroups frames before any
    record is built, which is what the boundary should have produced in the
    first place.

    Measured on the same 22 artifacts, rebuilt from their stored notes at
    8 fps (docs/stats.md 29.4):

                                      before   after
        hand records                    5213    4771
        records witnessing no action     928     736
        clean                           2439    2193
        the audit refuses the button    1147     728
        POSITIONED                      1083    1267
        money reconciles                1189    1040
        BOTH GATES                       530     620
    """
    out: list[list[Observation]] = []
    for g in groups:
        if out and _one_hand(out[-1], g, fps):
            out[-1] = out[-1] + g
        else:
            out.append(g)
    return out


def build_hands(session: TableSession, *,
                fps: float = 1.0) -> list[Hand]:
    """Split a session into hands and fold each hand's frames into one record."""
    obs = session.observations
    cuts = {b.frame for b in hand_boundaries(obs, fps=fps)}

    groups: list[list[Observation]] = [[]]
    for o in obs:
        if o.frame in cuts and groups[-1]:
            groups.append([])
        groups[-1].append(o)
    groups = [g for g in groups if g]
    groups = _rejoin_one_hand(groups, fps)

    # Was the hero sitting at this table at all? A recording can be made of
    # tables the hero is only watching -- on the waiting list, or just filming
    # -- and then no hand has a hero because there is no hero to find. That is
    # not a failed read, so it must not be judged as one. Decided over the
    # whole session rather than per hand: within one hand the signal is just
    # "no hero found", which is the same whether they were absent or missed.
    session_seats: dict[int, list] = collections.defaultdict(list)
    for o in obs:
        for st in o.table.seats:
            session_seats[st.seat].append(st)
    hero_seated = _hero_seat(session_seats) is not None

    hands = [
        _hand(session, g, fps=fps,
              truncated_start=(i == 0),
              truncated_end=(i == len(groups) - 1),
              hero_seated=hero_seated)
        for i, g in enumerate(groups)
    ]
    # The order these came out in IS the order they were played: `groups`
    # follows the frames. Recorded now, before anything downstream can
    # re-sort them, because two readers already depend on it -- the button
    # audit below and the pot attribution under it both read adjacency.
    for i, hand in enumerate(hands, 1):
        hand.hand_no = i
    _audit_buttons(hands, [bool(_deal_indices(_lit_series([o.table for o in g]),
                                              merge=_frames(MERGE_S, fps)))
                           for g in groups])
    # Who won each hand, from the stack every seat shows at the NEXT hand's
    # deal. It has to happen here rather than in `_hand`, because a hand's
    # own frames cannot show the pot being paid out -- the chips arrive after
    # the sweep, in the record that follows. See railbird/pots.py.
    pots_mod.attribute(hands)
    # Judge validity LAST. `_validity` runs inside `_hand`, which is before
    # the button audit exists to say anything: the audit compares a hand with
    # its NEIGHBOURS, so it cannot run until every hand in the session is
    # built. Its verdict was then appended to `occlusions` and nothing
    # re-judged the hand, so a hand the audit refused stayed `ok` and counted
    # in every statistic -- MEASURED on the corpus: 2,573 of 6,912 `ok` hands
    # carry a demoting fault, 2,542 of them the button's. That is the whole
    # of the gap between `validity = 'ok'` (6,912) and "no fault at all"
    # (4,339), and the rule the user decided on 2026-12-12 is the latter.
    #
    # One pass over the finished occlusions rather than a second call to
    # `_validity`, because the audit's fault is not derivable from the hand:
    # it is a statement about the hand's neighbours.
    for hand in hands:
        if hand.validity == "ok" and any(o.breaks in DEMOTES
                                         for o in hand.occlusions):
            hand.validity = "partial"
    return hands


def _audit_buttons(hands: list[Hand], dealt: list[bool] | None = None) -> None:
    """Flag a button its neighbours contradict.

    The rules give an audit that needs no ground truth: within one table
    session the button advances exactly one OCCUPIED seat per hand, clockwise,
    and the occupied seats are known. So consecutive hands check each other.

    Measured across two videos, 92 adjacent pairs: 66 step by exactly one
    (71.7%), 15 do not move at all -- which no two real consecutive hands do
    -- and 11 jump further. Position is `seats off the button`, so a button
    one seat out does not blur the buckets, it SWAPS them, and that rate is
    too high to publish anything positional against.

    Blame is localised rather than spread. A hand sitting between two
    neighbours it both contradicts is the wrong one; a hand that agrees with
    one side and not the other is simply adjacent to the error, and flagging
    both ends would double every fault. So a hand is flagged only when it
    satisfies NONE of the adjacency constraints available to it.

    A step of more than one is not necessarily wrong -- a player between the
    two seats may have left -- so it is counted as satisfying nothing rather
    than as a contradiction in itself, and a hand with such a step on one side
    and a clean step on the other is left alone.

    A step of ZERO names a PAIR rather than a hand: one of the two buttons is
    wrong and the pair cannot say which. Blame is localised there the same way
    -- by the OUTER neighbours -- and only where they distinguish the two: a
    step of exactly one into or out of exactly one of the pair corroborates
    that hand, since a misread in it would have broken that step as well, and
    the partner alone is refused. Where both outer sides corroborate, or
    neither does, both ends are refused, as they always were. docs/stats.md 38.
    """
    saw_deal = dealt if dealt is not None else [True] * len(hands)

    def step(a: Hand, b: Hand, b_dealt: bool) -> str | None:
        """What the pair (a, b) says about both their buttons, or None if the
        two cannot be compared at all."""
        if a.button_seat is None or b.button_seat is None:
            return None
        # "The button advances once per hand" only says something if `b` IS
        # the next hand, and the evidence for that is `b`'s own deal: the
        # frames where the cards go out. A record that never saw one may be
        # the SAME hand as `a`, in which case reading the same button is
        # correct and the pair is no evidence of anything.
        #
        # MEASURED (`scripts/step0_census.py`, 23 recordings): of the 534
        # same-button pairs, 366 -- two thirds, 340 hands whose ONLY demoting
        # fault is this one -- have no observed deal in one of the two, at a
        # median record length of 212 frames, so they are not slivers. The
        # audit was reading a boundary problem as a button problem and
        # refusing both hands of the pair for it. Where the record really is
        # one hand split in two, the repair is in the boundaries; here the
        # honest answer is that the button is UNCORROBORATED, which carries no
        # flag, rather than contradicted.
        # Only the CONTRADICTION is suppressed, not the confirmation. A disc
        # that moved exactly one seat is positive evidence that something
        # advanced, whoever dealt it, and the ambiguity is only in a step of
        # ZERO -- which reads the same whether the pair is one hand or a
        # misread. Suppressing both is measurable: with it, "step becomes one
        # over the later seating" rose from 3 hands to 78 of the 247
        # all-neutral refusals left, which are pairs whose later record saw no
        # deal and whose disc still moved one seat.
        # The ring is the LATER hand's seating, not the union of the two.
        # GG assigns the button by who is sitting when the cards go out, so a
        # seat occupied in the earlier hand and empty in the later one is one
        # the button correctly skips -- and in the union it stayed in the
        # ring, turning that skip into a step of two. A step of two
        # corroborates nothing, so the hand was refused for the dealer
        # following the rules. The earlier button is kept in the ring even
        # when that player has left, or the two could not be compared at all.
        #
        # MEASURED over 23 recordings: 43 of the 333 all-neutral refusals
        # become a step of exactly one under this. Small, and it is the right
        # rule rather than a tuning -- the bulk of the audit's refusals are
        # step ZERO (1026 pairs), which is a boundary question and not this
        # one.
        ring = sorted({s.seat for s in b.seats if s.dealt_in is not False}
                      | {a.button_seat})
        if a.button_seat not in ring or b.button_seat not in ring:
            return None
        moved = (ring.index(b.button_seat) - ring.index(a.button_seat)) % len(ring)
        if moved == 1:
            return "confirm"
        if moved == 0:
            return "contradict" if b_dealt else None
        return "neutral"

    # What each adjacent pair says, once: rel[n] is the relation between hand
    # n and hand n+1. Read twice below -- a hand's own two sides, and, for a
    # contradiction, the OUTER side of each hand in it.
    rel = [step(hands[n], hands[n + 1], saw_deal[n + 1])
           for n in range(len(hands) - 1)]

    flagged: set[int] = set()

    # A step of zero says one of the two buttons is wrong -- the disc cannot
    # stand still between two real hands -- but it does not say WHICH, and
    # refusing both doubles the fault on every one of them. Blame is localised
    # the same way it is everywhere else in this audit, by what the OUTER
    # neighbours say: a hand whose other side steps by exactly one is
    # corroborated by the chain it sits in, because a misread there would have
    # broken that step too, so the error is in its partner. Where both ends
    # are corroborated, or neither is, nothing distinguishes them and both are
    # refused, as before.
    #
    # This is the half of "a step of zero outranks any confirmation from the
    # other side" that was too strong. The claim behind it -- that each hand
    # of such a pair is confirmed on its outer side, so a rule that merely
    # declined to confirm would let every one of them through -- holds only
    # when BOTH are; it was applied to the case where exactly one is, which is
    # precisely the case the step is decidable in.
    for n, r in enumerate(rel):
        if r != "contradict":
            continue
        earlier_ok = n - 1 >= 0 and rel[n - 1] == "confirm"
        later_ok = n + 1 < len(rel) and rel[n + 1] == "confirm"
        if earlier_ok and not later_ok:
            flagged.add(n + 1)
        elif later_ok and not earlier_ok:
            flagged.add(n)
        else:
            flagged.update((n, n + 1))

    # A hand every comparison available to it merely fails to corroborate --
    # every step bigger than one -- is refused on its own account. A step of
    # more than one is not wrong in itself (a player between the two seats may
    # have left), so it confirms nothing rather than contradicting; a hand with
    # such a step on one side and a clean step on the other is left alone.
    for n in range(len(hands)):
        checks = [c for c in ((rel[n - 1] if n else None),
                              (rel[n] if n < len(rel) else None))
                  if c is not None]
        if checks and "confirm" not in checks and "contradict" not in checks:
            flagged.add(n)

    for n in sorted(flagged):
        h = hands[n]
        h.occlusions.append(Occlusion(
            frame_start=h.frame_start, frame_end=h.frame_end,
            region="button",
            cause=CONTRADICTION,
            cost=f"button read as seat {h.button_seat}, which is not one seat "
                 f"on from the hand before or one seat before the hand after; "
                 f"positions in this hand cannot be trusted",
            breaks=POSITION))


def _hero_seat(per_seat: dict[int, list]) -> int | None:
    """The one seat that is the hero, by majority of its own reads, or None.

    Exactly one seat can be the hero. GG renders the hero's own name in
    orange, but the detector fires sporadically on other seats -- measured on
    Purple 17, the true hero scored 60/60 while three others scored 1-11 out
    of ~59. OR-ing across frames made all four hero; the clear winner does not.

    Used at two scopes, and it must be the same rule at both: per hand, for
    `hero_seat`, and per table session, to decide whether there was a hero to
    find at all. A session judged by OR-ing instead kept 46 hands flagged for
    a missing hero off ONE stray frame -- the very failure this vote exists to
    prevent, reintroduced one scope up.
    """
    votes = {idx: sum(r.is_hero for r in reads) / len(reads)
             for idx, reads in per_seat.items() if reads}
    best = max(votes, key=lambda i: votes[i], default=None)
    return None if best is None or votes[best] <= 0.5 else best


# How many frames must agree before a street counts as witnessed for a seat.
# The same two-reads discipline the button and the hole cards already use: one
# frame is a misread, two in a row is the table.
#
# This one is in FRAMES, not seconds, so it got looser in wall-clock terms when
# INGEST_FPS went 2 -> 8: two consecutive reads is 0.25s now, not 1.0s, and a
# flicker that used to need a full second to fool it needs a quarter. It is
# deliberately NOT retuned to hold the old duration, because the 8 fps funnel
# was measured with it exactly as it stands and came out better on both sides
# of the trade -- silent dealt seats 96 -> 70, with complete hands unchanged at
# 46. Converting it to seconds would be tuning a documented parameter to chase
# a number nobody has shown is wrong. If presence ever starts over-reporting,
# this is the first place to look.
PRESENCE_MIN_FRAMES = 2


def _after(session, frame: int, span: int) -> list:
    """The session's observations just after `frame`, at most `span` of them.

    A record is a slice of its session, and the frames on either side of it
    are still evidence about it -- they are simply another hand's. This is
    how a hand sees its own ending, which lands in the next record.
    """
    out = []
    for o in session.observations:
        if o.frame > frame:
            out.append(o)
            if len(out) >= span:
                break
    return out


def _still_in(reads) -> bool | None:
    """Was this seat holding cards at the last frame that could judge it.

    No read at all is unknown, NOT still in. The old fallback
    (`dealt_in is not False`) turned every unjudged plate into a survivor and
    gave 36 clean hands all nine players at showdown; see model.Seat.has_cards.
    """
    lit = [r.has_cards for r in reads if r.has_cards is not None]
    return bool(lit[-1]) if lit else None


def _presence(reads, boards, final_board: int, truncated: bool
              ) -> tuple[bool | None, bool | None, bool | None, bool | None]:
    """Gate B: did this seat still hold cards when each street came down.

    Presence needs no action ORDER, which is why it is available now while
    most of docs/stats.md is not -- a frame showing three board cards says who
    was still in on the flop without saying who bet first. It is what `Saw
    Flop %` and `WTSD` are made of, and those are the two most informative
    stats obtainable before action order lands.

    Three states throughout. None means "could not be observed", and it is NOT
    the same as False:

      the street never came  -> False, the hand ended before it
      the street came and the seat was lit in it -> True
      the street came and the seat was dark in it -> False
      the street came and the seat was never read in it -> None
      the record is truncated and the street is not in it -> None

    Coercing the unobserved to False is the bias CLAUDE.md warns about: it
    would count a street nobody watched as one the player had folded before,
    which is a different claim and a false one.
    """
    def saw(n: int) -> bool | None:
        if final_board < n:
            # The street never came -- unless the record is cut short, in
            # which case we simply did not see whether it did.
            return None if truncated else False
        inside = [r.has_cards for r, b in zip(reads, boards)
                  if b >= n and r.has_cards is not None]
        if len(inside) < PRESENCE_MIN_FRAMES:
            return None
        return any(inside)

    flop, turn, river = saw(3), saw(4), saw(5)
    # Showdown is presence at the river carried to the end: a seat still lit
    # in the last frames of a hand that reached five cards. It is a PROXY --
    # it cannot see cards being turned over, so a river bet that takes the pot
    # uncalled looks the same. Whether two players were left is not decided
    # here; the caller knows the other seats and `queries` requires two.
    show = None
    if river:
        tail = [r.has_cards for r, b in zip(reads, boards)
                if b >= 5 and r.has_cards is not None]
        show = bool(tail[-1]) if tail else None
    elif river is False:
        show = False
    return flop, turn, river, show


def post_deal_button(tables: list[TableState], fps: float
                     ) -> tuple[int | None, str, int, set[int]]:
    """The disc this record's OWN frames show, after its own deal.

    Returns (seat, why, readable, settled): `seat` is None where the
    post-deal span cannot be believed and the caller must fall back, `why`
    names the reason it cannot, `readable` is how many frames of the span
    read a disc at all, and `settled` is the set of values that held for
    BUTTON_HOLD_S -- two of those mean two hands in one record, which is the
    RECORD fault `_validity` reports and not a choice to be made here.

    The reason is returned rather than logged because it is the ranking for
    the work left: the four shapes it distinguishes want four different
    repairs, and `scripts/unexplained_census.py` counts them. That script
    calls THIS function -- it used to carry its own copy of the rule, and
    twice reported the old rule after this one changed (docs/stats.md 41.3).

    The button is read from the frames at and after this hand's DEAL, not
    from the whole record. A record begins at the sweep -- that is where
    hand_boundaries places it, because a hand begins when the previous
    hand's board is cleared -- and the disc does not move until the cards go
    out, so every frame before the deal legitimately shows the PREVIOUS
    hand's button. Taking the modal over all of them lets a long pre-deal
    span outvote the hand's own disc, and the record then reads the button
    one seat behind: exactly the "same button in two consecutive hands"
    signature the audit refuses in pairs, 532 pairs of which only 23 are
    one hand counted twice.

    `_validity`'s settled-button COUNT was taught this already; the button
    the record keeps was not, which is the half that reaches positions and
    every positional stat.

    Where no deal was observed the whole record is used, as before: there is
    then nothing to say which reads are stale.
    Taken from the post-deal span ONLY WHERE THAT SPAN CAN BE VOTED ON, and
    the guard is not a precaution -- it is a measured repair. Without it this
    cost 221 clean hands: bisected over 23 recordings, the button audit went
    from 1309 hands / 523 sole to 1697 / 751 and the clean count from 1089 to
    868, while hole cards held at 1192 and merely lost 109 SOLE hands to the
    button co-occurring with them. A fault spreading into hands it never
    touched is the signature of a thinner, noisier read, not of a changed
    one: where the deal is detected late the tail is a handful of frames and
    can hold the NEXT hand's disc, which reads as no movement against the
    following record and refuses both hands of the pair.

    So the hand's own disc is believed when it SETTLES after the deal -- one
    value, held for BUTTON_HOLD_S, over a span with that many readable
    frames in it -- and otherwise the modal over the whole record stands, as
    it did before any of this. Two settled values mean two hands in one
    record, which the RECORD fault below reports; there is nothing to choose
    between them here.
    A gap is not a change. `_stable_buttons` asks for `hold` CONSECUTIVE
    frames reading one seat, and an unread frame breaks that run exactly as
    a different seat would -- so a disc read thirty times, all of them the
    same seat, with a blank frame every few, never settles, and the record
    falls back to the modal over its stale pre-deal frames. `_runs` steps
    over gaps for this very reason ("the button is occluded by the dealing
    animation at precisely the frame it moves, so treating a gap as a change
    invents the transitions being looked for") and the settle test was not
    taught it.

    MEASURED (`scripts/unexplained_census.py`, 70 artifacts): of the 304
    step-0 pairs that nothing else explains, 201 -- two thirds, 139 hands
    whose only demoting fault is this one -- are a post-deal span that never
    settled. So the unanimous case is added BESIDE the settle, not in place
    of it: where every readable frame after the deal names one seat and
    there are BUTTON_HOLD_S worth of them, that seat is the hand's disc.

    It is deliberately unanimity rather than a modal over the span. A plain
    post-deal modal was measured and refuted (8e17081: 2 clean hands lost, 14
    refusals added), and it fails differently -- it picks a winner between
    two candidates, where this cannot be wrong unless the span holds no
    disagreement at all. The `readable >= hold` floor is what keeps the
    documented failure mode out: where the deal is detected late the tail is
    a handful of frames and can hold the NEXT hand's disc, and a handful does
    not reach two seconds of reads.

    That floor asks one question of two different things -- a SPAN too short
    to vote on, and a span the disc was rarely legible in -- and separating
    them was built, shipped and REVERTED. MEASURED, A/B over a frozen
    70-artifact subset one commit apart: clean 2773 against 2774, and the
    button audit carrying TWELVE more hands, 2427 against 2415. It buys
    nothing and it is not free, and the twelve say why: a disc read a handful
    of times is often read WRONG, so believing those reads makes fresh
    contradictions with the neighbours about as fast as it clears old ones.
    Do not rebuild it. Treat "believe the thin read" as refuted for any
    variant with nothing but the read behind it; a test pins the refusal
    (docs/stats.md 41.6).
    """
    deals = sorted(_deal_indices(_lit_series(tables),
                                 merge=_frames(MERGE_S, fps)))
    from_deal = tables[deals[0]:] if deals else tables
    hold = _frames(BUTTON_HOLD_S, fps)
    reads = [t.dealer_seat for t in from_deal]
    settled = {b for b in _stable_buttons(reads, hold) if b is not None}
    distinct = {r for r in reads if r is not None}
    readable = len(reads) - reads.count(None)
    if len(settled) == 1 and readable >= hold:
        return next(iter(settled)), "settled after the deal", readable, settled
    if len(distinct) == 1 and readable >= hold:
        return (next(iter(distinct)), "one seat, never contradicted",
                readable, settled)
    if not distinct:
        why = "the disc was never read after the deal at all"
    elif len(distinct) == 1:
        why = (f"one seat, but only {readable} readable frames in a span "
               f"of {len(from_deal)} (needs {hold})")
    elif readable < hold:
        why = f"{len(distinct)} seats and only {readable} readable frames"
    else:
        why = f"{len(distinct)} seats read after the deal, no run of {hold}"
    return None, why, readable, settled


# How long an OCR'd name must be before two seat numbers carrying it are read
# as one seat counted twice. GG usernames are unique at a table, so two seats
# of one hand showing the SAME full name is a statement the table cannot make
# -- but a SCRAP of a plate can collide honestly. Measured on the corpus, the
# short duplicates are "87", "nncc", "Qp-t": fragments two different players
# can both be cut down to. Five characters is above every such scrap seen and
# below every real username.
FOLD_MIN_NAME = 5


def _fold_renumbered_seats(
        tables: list[TableState]) -> tuple[dict[int, int], set[int]]:
    """Which seat numbers are one seat read twice, and which names are bled.

    Returns (fold, bled): the numbers to merge away and the number they merge
    into, and the numbers whose NAME cannot be used at all.

    THE REASON THIS EXISTS. `frame.assign_seat_indices` snaps an anchor to its
    calibrated chair, and a seat number then names a chair. Where the snap
    fails the frame RANKS the anchors it read instead, so a plate that goes
    unread shifts the number of every seat after it, and one player comes back
    under two numbers in one hand. MEASURED on six recordings: of the 12,390
    window reads that fell back to ranking, 11,984 were windows CLIPPED at the
    capture edge, where the recovered extents are short and every anchor is
    squashed off the ring -- so the snap could not have worked there and the
    fallback was always going to run.

    The damage is not cosmetic. `registry._compatible` reads two seats in one
    HAND as two people absolutely, however alike their names, so a shifted
    frame splits a regular into several players for good: measured
    2026-12-18, one opponent held six player ids sharing 47 hands, and 27% of
    hands carried one name at two seat numbers.

    THE TEST IS CO-OCCURRENCE, not similarity. A renumbered seat and its
    original are never read in the same frame -- the whole point is that the
    number moved -- whereas two players really sitting at one table are read
    together in every frame that reads them both. So two numbers are folded
    only where they share a full name AND no frame ever shows them both.

    Fixing the numbering itself is the better repair and was tried first:
    re-deriving each seat's number from its anchor, over a session and then
    over one window geometry at a time. Both FAILED on the footage, because a
    clipped window's extents jitter frame to frame and its anchors jitter with
    them -- a 41-hand recording of at most 9 seats came back as 33 hands of up
    to 17. The extents are what is broken; until the window detector recovers
    them at the capture edge, geometry cannot say which chair a plate is in,
    and this reads the name instead.
    """
    names: dict[int, str] = {}
    for t in tables:
        for s in t.seats:
            names.setdefault(s.seat, "")
    for seat in names:
        name, _ = _modal([s.name for t in tables for s in t.seats
                          if s.seat == seat])
        names[seat] = name or ""

    by_name: dict[str, list[int]] = collections.defaultdict(list)
    for seat, name in names.items():
        if len(name) >= FOLD_MIN_NAME:
            by_name[name].append(seat)

    # Side by side in ONE frame, asked of the NAME and not of the numbers. The
    # numbers co-occur by construction -- a shift renames a seat to a number
    # its neighbour was using, so both numbers are present in the shifted
    # frame, just not both carrying this name. Reading the pair of numbers as
    # evidence therefore vetoed every fold it was meant to allow.
    together: set[tuple[str, int, int]] = set()
    for t in tables:
        seen: dict[str, list[int]] = collections.defaultdict(list)
        for st in t.seats:
            if st.name:
                seen[st.name].append(st.seat)
        for name, seats in seen.items():
            seats = sorted(set(seats))
            for i, a in enumerate(seats):
                for b in seats[i + 1:]:
                    together.add((name, a, b))

    counts = collections.Counter(s.seat for t in tables for s in t.seats)
    fold: dict[int, int] = {}
    bled: set[int] = set()
    for name, seats in by_name.items():
        if len(seats) < 2:
            continue
        seats = sorted(seats)
        if any((name, a, b) in together
               for i, a in enumerate(seats) for b in seats[i + 1:]):
            # Read SIDE BY SIDE, so these are two plates and not one seat
            # counted twice -- and two plates at one table cannot carry one
            # username, so the name is wrong on at least one of them. Which
            # one is not knowable: MEASURED 2026-12-19, a 9-max hand read
            # "aQp-thevagos" at three consecutive seats whose stacks were
            # 199.8, 273.7 and 103.0, three real players with the name bled
            # across them. So the name is REFUSED at all of them, the way a
            # card read in two places is refused rather than resolved in the
            # board's favour. The seats stay; only the name goes.
            bled.update(seats)
            continue
        # Keep the number seen in the most frames: it is the reading the rest
        # of the hand agrees with, and the one the other frames shifted off.
        keep = max(seats, key=lambda x: (counts[x], -x))
        for seat in seats:
            if seat != keep:
                fold[seat] = keep
    return fold, bled


def _hand(session: TableSession, g: list[Observation], *, truncated_start: bool,
          truncated_end: bool, fps: float = 1.0, hero_seated: bool = True) -> Hand:
    start, end = g[0].frame, g[-1].frame
    # The recording this hand was read from -- the session's own, except in a
    # session stitched across a stop and restart, where it is the file the
    # record STARTS in (railbird/stitch.py).
    video = g[0].video_id or session.video_id
    # Timed against that file alone. `t_ms` means "where in the source video",
    # and the one record that spans a seam holds frames from two files whose
    # clocks have nothing to do with each other -- a min over both would place
    # the hand at a moment neither video has.
    times = [o.t_ms for o in g if o.t_ms is not None
             and (o.video_id or video) == video]
    tables = [o.table for o in g]

    # A hand begins on empty felt, so a record whose own first frames already
    # show a board began before the deal -- its start is lost whether or not it
    # sits at the edge of the session. Being at the edge is only the cause that
    # was easy to see; a boundary that could not be placed leaves exactly the
    # same record in the middle of a session, and judging those two differently
    # is judging the cause rather than the record.
    #
    # This is the same rule hand_boundaries uses to place a boundary, applied
    # here to judge one. It matters twice, because `truncated_start` also
    # governs `dealt_in`: in a record that starts after the deal, a seat whose
    # plate is dim throughout is a player who folded before the record began,
    # and calling that "never dealt in" is a false statement about the hand,
    # not a missing read. Measured on recording A, 300s: of 7 hands whose
    # button fell outside the dealt ring, 5 held no preflop street at all and
    # a 3-5 card board -- all of them this.
    #
    # Two frames are required where there are two, since a board that is
    # present at the deal is a misread and will not repeat, while a real board
    # cannot shrink once it is out.
    #
    # And the same principle run the other way, which is the repair here: being
    # at the session's edge is a fact about the RECORDING, not about the
    # record. A first record that opens on empty felt and then shows the cards
    # go out holds its own beginning, and `deals` below is that evidence -- the
    # very signal `hand_boundaries` places a boundary on. Where no deal was
    # observed the edge stands, since nothing then says the start was seen.
    deals = sorted(_deal_indices(_lit_series(tables),
                                 merge=_frames(MERGE_S, fps)))
    if tables[0].board and (len(tables) < 2 or tables[1].board):
        truncated_start = True
    elif truncated_start and deals:
        truncated_start = False

    # One question, asked in one place: `post_deal_button` below, which the
    # census calls too. A copy of this rule living in the measuring script is
    # how two changes to it came back unmeasured (docs/stats.md 41.3, 41.5).
    kept, _, _, settled_buttons = post_deal_button(tables, fps)
    if kept is not None:
        button_seat = kept
    else:
        button_seat, _ = _modal([t.dealer_seat for t in tables])
    max_seats, _ = _modal([t.max_seats for t in tables if t.max_seats])

    # Board and pot only grow within a hand, so the fullest reading wins. This
    # also rides out a frame where the board was briefly unreadable.
    board = max((t.board for t in tables), key=len, default=[])
    pots = [t.pot for t in tables if t.pot is not None]
    pot = max(pots) if pots else None

    # Per-seat consensus over the hand's frames: a seat held for N frames gives
    # N reads of one name, and voting across them is the cheapest and largest
    # win available on OCR noise (CLAUDE.md, identity ladder rung 1). The seat
    # number is a WITHIN-session anchor only and is discarded once identities
    # resolve; it says where someone sat, not who they are.
    fold, bled = _fold_renumbered_seats(tables)
    per_seat: dict[int, list] = collections.defaultdict(list)
    # Gate B: the board length standing at the frame each read came from. The
    # reads were already being gathered and the board was already beside them;
    # only the pairing was being thrown away.
    per_seat_board: dict[int, list[int]] = collections.defaultdict(list)
    for t in tables:
        shown = len(t.board)
        if shown in (1, 2):
            shown = 0          # no street deals one or two; this is a misread
        for s in t.seats:
            seat = fold.get(s.seat, s.seat)
            per_seat[seat].append(s)
            per_seat_board[seat].append(shown)

    hero = _hero_seat(per_seat)

    # Does this record show the hand ENDING? A hand ends with one player left
    # or with five cards on the board, and a record holding neither stopped
    # watching early even though it has frames on both sides of itself -- a
    # plate that never dimmed, a river that went unread. 16 of 35 hands on one
    # video are this.
    #
    # It has to be settled before presence, because it changes what a short
    # board MEANS. "Three cards and nobody at showdown" from a concluded
    # record says the hand ended on the flop; from this one it says the turn
    # and river were not watched, which is None and not False. Writing False
    # there put a 0 in WTSD's numerator for a showdown nobody looked at.
    survivors = sum(1 for rs in per_seat.values() if _still_in(rs))
    unconcluded = survivors > 1 and len(board) < 5
    # ...but the evidence that the hand DID end is in the NEXT record, not in
    # this one, and that is a different question from the one above.
    #
    # `hand_boundaries` begins a record at the sweep -- a candidate is moved
    # to the first frame of the run of empty felt before it, because a hand
    # begins when the previous hand's board is cleared. So the frames showing
    # the felt clear and the plates go dark are the next record's opening
    # frames, never this one's, and a hand that concluded perfectly ends its
    # own record with the board still up and two plates still lit. That is
    # exactly the signature the OUTCOME fault below was reading as "stopped
    # watching early", on 2091 hands (docs/stats.md 31). It is the same
    # mistake the settled-button count made before it was taught to start at
    # the deal, and the repair is the same: look past the record's own edge.
    #
    # Accepted only where the board was being READ over the record's last
    # frames. A tail of unread or disagreeing frames means the board may have
    # moved on without us.
    #
    # A board of ZERO is not evidence of anything here, and this said it was.
    # A hand that ended preflop shows empty felt in every frame of itself AND
    # of whatever follows, so "the felt is empty afterwards" is trivially true
    # and says nothing about an ending -- it is the same reason the boundary
    # veto cannot speak for a preflop-only hand (see hand_boundaries). The
    # sweep has to be a CHANGE: cards on the felt at the end of the record,
    # none on it shortly after. MEASURED over 23 recordings: 104 of the 218
    # hands that looked swept had never read a board card, so without this
    # the rule would clear them on no evidence at all.
    tail = g[-TAIL_FRAMES:]
    settled = bool(tail) and not any(o.table.unread for o in tail) and all(
        len(o.table.board) == len(board) for o in tail)
    swept = bool(board) and any(
        not o.table.board and not o.table.unread
        for o in _after(session, end, _frames(SWEEP_S, fps)))
    # The felt cannot speak for a hand that never read a board, and that is
    # where this fault now lives: MEASURED over 23 recordings, 962 of the 1294
    # remaining are boardless records, median 158 frames. Two other signals
    # can, and both are rules rather than detectors, which is the only kind
    # worth clearing a hand on:
    #
    #   the button MOVED    it advances exactly once per hand, so a different
    #                       button after this record means a new hand is
    #                       underway and this one is over. 831 of the 962.
    #   cards were DEALT    plates only light up on a deal, and a hand begins
    #                       when cards go out. 116 more.
    #
    # Only 15 of the 962 have neither, so this bucket is deep and not hard.
    #
    # Both are read the way the rest of the module reads them rather than off
    # a single frame: the button has to SETTLE somewhere else (a misread that
    # holds for two frames is its documented failure mode), and the rise in
    # lit plates has to hold for PRESENCE_MIN_FRAMES. A flicker is not an
    # ending.
    #
    # A hand that is only HALF a hand is not cleared by this. Where a record
    # is the first part of a split, the hand carries on into the next record
    # and neither the button nor the deal arrives within the window; what
    # arrives is more of the same hand.
    nxt = _after(session, end, _frames(ENDING_S, fps))
    moved = any(b is not None and b != button_seat
                for b in _stable_buttons([o.table.dealer_seat for o in nxt],
                                         _frames(BUTTON_HOLD_S, fps)))
    end_lit = _lit_series([o.table for o in g])[-1] if g else 0
    rises = [n for n in _lit_series([o.table for o in nxt]) if n > end_lit]
    dealt = len(rises) >= PRESENCE_MIN_FRAMES
    showed_ending = not unconcluded or (swept and settled) or moved or dealt
    # A LAST record that showed its ending did not end after the observed span.
    # Same principle as the start: the flag was positional, so the final hand
    # of every table session carried it whether or not anything was missing
    # from it, and a hand that reached a five-card board or left one player
    # holding cards is missing nothing. `swept`, `moved` and `dealt` all read
    # frames AFTER the record, of which a final record has none, so what this
    # can clear is exactly the hand that concluded inside its own span.
    if truncated_end and showed_ending:
        truncated_end = False
    # The two are deliberately NOT the same value, and conflating them would
    # undo the reason the OUTCOME tag exists. A sweep right after the record
    # says the HAND ended; it does not say the board was 3 when it did, since
    # a stalled read looks settled. So presence keeps the conservative
    # answer -- the turn is UNKNOWN, not "never came" -- while the fault goes
    # away. The hand then counts in VPIP and PFR, which never asked about the
    # turn, and contributes None rather than a fabricated 0 to Saw Turn and
    # WTSD. Writing False there is the bias CLAUDE.md's occlusion rule exists
    # to stop, and it is why `closed` below also stays on `unconcluded`.

    seats = []
    for idx in sorted(per_seat):
        reads = per_seat[idx]
        # A frame where GG painted an action badge over this seat is a bad
        # witness for the NAME: the badge is drawn across the name plate, so
        # what OCR returns is part badge, part name. Measured over this video,
        # a read taken while a badge was up disagreed with its own seat's
        # modal name 65.1% of the time (54 of 83) against 7.1% without one --
        # nine times worse. They are excluded from the vote rather than
        # dropped: the read still exists, and the badge it was blocked by is
        # the action that badge was painted to announce.
        #
        # Falls back to every read when a badge was up for the whole hand,
        # since a noisy name beats no name at all.
        #
        # The BADGE'S COLOUR counts as a badge being up, not just a badge
        # whose word was read. This said `r.action is None`, which asks
        # whether the pill was legible rather than whether it was there --
        # and the pill is painted over the plate either way. The two channels
        # are far apart: the fuzzy matcher reads a word off 60.7% of badge
        # reads, so around two in five badge-up frames were passing as clean
        # witnesses for the name. seats.py keeps `action_class` separately for
        # exactly this reason -- GG's pill colour survives the rounded border
        # that ruins its text.
        #
        # Widening it cannot cost a name outright, which is what makes it
        # safe to do before it is measured on footage. A false pill -- an
        # avatar ring or a country flag in the same band, and 37 of those
        # reached the badge matcher in one sample -- is STATIC, so it is up in
        # every frame of the hand, every read is excluded, and the fallback
        # returns exactly the vote taken today. A real pill is transient, so
        # the clean minority survives to win the vote.
        clean = [r for r in reads
                 if r.action is None and r.action_class is None]
        name, agree = _modal([r.name for r in (clean or reads)])
        if idx in bled:
            # The same username read at this seat AND at another seat of the
            # same table in the same frame. One of those plates is not this
            # player and nothing says which, so this hand contributes no name
            # here. `registry.observe` skips a seat with no name, which is the
            # point: a bled read that reached resolution became a second
            # identity for a real opponent, and then two seats of one hand
            # vetoed ever putting the two back together.
            name, agree = None, None
        # The starting stack is the one worth recording, since everything
        # after it is mid-action -- but read it from the opening run rather
        # than from whichever frame happened to be first.
        stack, stack_agree = _opening_stack([r.stack for r in reads])
        # A plate lights up when its player is dealt in and dims when they are
        # out. Never lit across the whole hand means they were never dealt --
        # a player who sat down mid-orbit and is waiting for the blinds -- but
        # only if we actually watched the deal; otherwise it is unknowable.
        lit = [r.has_cards for r in reads if r.has_cards is not None]
        ever = any(lit)
        if ever:
            dealt_in = True
        elif not lit or truncated_start:
            dealt_in = None
        else:
            dealt_in = False
        still_in = _still_in(reads)
        presence = _presence(reads, per_seat_board[idx], len(board),
                             truncated_start or truncated_end or unconcluded)
        seen = collections.Counter(
            tuple(r.hole_cards) for r in reads if r.hole_cards)
        # The fullest reading wins, the same rule the board uses: a hole-card
        # pair cannot shrink during a hand, so seeing two cards is strictly
        # better evidence than seeing one, however often the one was seen. A
        # plain modal vote over whole tuples let ('4c',) outvote ('Tc','4c')
        # and the hand was then flagged partial for a card that HAD been read.
        # Measured over 300 frames: 10 of 21 problem seat-hands are this,
        # mixing one- and two-card readings; the other 11 never show a second
        # card at all and are a detection miss, not a counting one.
        #
        # Two things about the persistence test below, both measured.
        #
        # It counts FRAMES, not seconds, and that is the whole repair. The
        # constant it used was MIN_CARD_S = 2.0 seconds, written when the
        # ingest sampled at 1-2 fps, where it meant the two agreeing frames
        # its own note asks for. At the 8 fps the ingest runs now it demanded
        # SIXTEEN frames of the identical pair -- more than the exposures that
        # same note measures as real (3 frames at a fast showdown, 6-14 for
        # the hero's own cards), so a pair that WAS read was thrown away and
        # the seat came back holding one card. That is the shape of the
        # evidence: of 1355 half-read seats, 280 had shown two cards in some
        # frame, and 811 are the hero's. PRESENCE_MIN_FRAMES was deliberately
        # left in frames for exactly this reason when INGEST_FPS went 2 -> 8;
        # this one was in seconds and nobody noticed it tighten eightfold.
        #
        # And the flop in FLIGHT is refused by a rule rather than by that
        # threshold. During the deal two board cards sit close together and
        # can group as a pair whose centroid falls near a seat; at 1 fps that
        # lasted one frame of thirty-one, but at 8 fps the animation itself
        # spans several frames, so no frame count separates it any more. What
        # does: those cards end up ON THE BOARD, and a hole card cannot be in
        # two places at once. So a candidate pair whose every card is in this
        # hand's board is dropped however often it was read -- it is the board
        # misattributed to a chair, not a hand.
        #
        # The board rule applies to a PAIR only. MEASURED: applied to a single
        # card as well it says the board is right and the seat is wrong, which
        # is the one thing a duplicate read does NOT tell us -- a card in two
        # places means one of the reads is wrong, not which. A lone card that
        # matches a board card therefore stays, and the hand carries the
        # contradiction instead of having it quietly resolved in the board's
        # favour.
        board_set = set(board)
        cards = None
        for width in range(MAX_HOLE_CARDS, 0, -1):
            floor = MIN_CARD_FRAMES if width > 1 else _frames(
                MIN_LONE_CARD_S, fps)
            same = {t: n for t, n in seen.items()
                    if len(t) == width
                    and not (width > 1 and board_set and set(t) <= board_set)}
            if not same:
                continue
            top = max(same, key=lambda t: (same[t], t))
            if same[top] >= floor:
                cards = top
                break
        seats.append(Seat(
            seat=idx,
            name_raw=name,
            name_confidence=agree,
            stack=stack,
            stack_confidence=stack_agree,
            hole_cards=list(cards) if cards else None,
            is_hero=(idx == hero),
            dealt_in=dealt_in,
            # Still holding cards at the last frame we could judge. A seat that
            # folds is dim from then on, so this is the END state, whereas
            # dealt_in is whether they were in the hand at all.
            has_cards=still_in,
            is_dealer=idx == button_seat,
            saw_flop=presence[0],
            saw_turn=presence[1],
            saw_river=presence[2],
            saw_showdown=presence[3],
        ))

    hand = Hand(
        hand_id=hand_id(video, session.table_session_id, start),
        video_id=video,
        table_session_id=session.table_session_id,
        table=session.table,
        frame_start=start,
        frame_end=end,
        t_start_ms=min(times) if times else None,
        t_end_ms=max(times) if times else None,
        confidence=min((s.name_confidence for s in seats
                        if s.name_confidence is not None), default=None),
        max_seats=max_seats,
        hero_seat=hero,
        button_seat=button_seat,
        seats=seats,
        board=list(board),
        pot=pot,
        occlusions=_occlusions(g),
    )

    # The blinds are derived from the button and the ring rather than read off
    # the felt, so reconstruct needs both. `dealt_in` is True only where a
    # plate was actually seen lit; a seat whose deal was never witnessed is
    # left out, which declines to name blinds rather than guessing them.
    acts, gaps = actions_mod.reconstruct(
        tables, [o.frame for o in g], session.table,
        button_seat=button_seat,
        dealt_in=[st.seat for st in seats if st.dealt_in],
        # Opening stacks bound what a seat can commit. Taken from the hand's
        # own per-seat consensus, since a single misread stack would otherwise
        # raise its own ceiling and let itself through.
        stacks={st.seat: st.stack for st in seats if st.stack is not None},
        pot=pot,
        # Only a record that saw the hand end can have its last street's
        # checks deduced; see actions._eliminate_checks. Running out of frames
        # is the obvious way to miss the ending and not the common one: a
        # record can hold frames on both sides of itself and still never show
        # the hand finishing, which is `unconcluded` above. 24 of 35 hands on
        # one video, against 6 truncated, and eliminating anything on their
        # last street deduces from a street still in progress.
        closed=not truncated_end and not unconcluded)
    hand.actions = acts

    # The second channel, run over the same frames. It needs no button and no
    # badge, which is why it reaches hands Gate A never will: a stack is
    # painted continuously while a badge lasts a second. Measured on three
    # videos at 2 fps it reconciles with the pot on 83 of 171 testable clean
    # hands against the badge channel's 26, and names the last preflop
    # aggressor in agreement with the badges on 81.8% of the hands where both
    # speak. See commitments.py for the whole measurement.
    #
    # At 8 fps, decimated back to STACK_FPS, two of those videos give 38 of 68
    # clean hands reconciled against 34 of 72 at 2 fps -- better, because the
    # hand boundaries are better, so more hands have a usable preflop span and
    # a true first-flop caption to check against. Agreement with the badges is
    # unchanged at 67% on this pair. Handing it the full 8 fps instead gives
    # 20; that is what STACK_FPS is for.
    hand.commitments = commitments_mod.reconstruct(
        tables, [o.frame for o in g],
        dealt_in=[st.seat for st in seats if st.dealt_in],
        sb=session.table.sb, bb=session.table.bb, ante=session.table.ante,
        # It decimates to its own rate; it needs to know what it is starting
        # from. See commitments.STACK_FPS.
        fps=fps)

    # The same channel on the streets after preflop. It was preflop-only for
    # no reason but scope (docs/stats.md 11.2, item 5): the board length gives
    # the street boundaries, and a postflop street opens with nobody owing
    # anything, so a fall IS a commitment and no button or position is needed
    # to read the levels. This is what the ~40 stats blocked on AGGRESSOR were
    # waiting for -- per-street money names who bet first.
    hand.street_commitments = commitments_mod.reconstruct_streets(
        tables, [o.frame for o in g], fps=fps)

    for gap in gaps:
        hand.occlusions.append(Occlusion(
            frame_start=gap.frame_start, frame_end=gap.frame_end,
            region="actions", cause=gap.reason,
            cost="actions are a lower bound, not a transcript"))
    # Count the settled buttons from this hand's own DEAL, not from its first
    # frame. A record begins at the sweep -- that is where hand_boundaries
    # places it, because a hand begins when the previous hand's board is
    # swept -- and the disc does not move until the cards go out. So the
    # opening frames of every record legitimately read the PREVIOUS hand's
    # button, and counting them made "the button settles in two places" fire
    # on hands that hold exactly one. Measured on a five-hand synthetic span
    # with a 2.5s dealing gap: four of five records flagged, every one of
    # them a single clean hand.
    #
    # It does not blunt the rule it guards. A record that really holds two
    # hands holds two DEALS, so the count still starts at the first of them
    # and still sees both buttons. Where no deal was observed at all the
    # whole record is counted, as before -- there is then nothing to say
    # which reads are stale.
    hand.validity, faults = _validity(hand, truncated_start, truncated_end,
                                      buttons=len(settled_buttons) or 1,
                                      hero_seated=hero_seated,
                                      showed_ending=showed_ending)
    for cause, cost, breaks in faults:
        hand.occlusions.append(Occlusion(
            frame_start=start, frame_end=end, region="hand",
            cause=cause, cost=cost, breaks=breaks))
    return hand


def _occlusions(g: list[Observation]) -> list[Occlusion]:
    """Everything the frames reported as blocked, collapsed into spans.

    Occluded hands are RECORDED and FLAGGED, never dropped: a missing hand and
    an unreadable hand look identical once written and mean different things.
    This records what was blocked; _validity decides what it cost.
    """
    occ: list[Occlusion] = []
    spans: dict[str, list[int]] = collections.defaultdict(list)
    for o in g:
        for note in o.table.notes:
            spans[note].append(o.frame)
    for note, frames in sorted(spans.items()):
        region, _, cause = note.partition(": ")
        occ.append(Occlusion(frame_start=min(frames), frame_end=max(frames),
                             region=region, cause=cause or None))
    return occ


INCOMPLETE = "incomplete record"
CONTRADICTION = "contradictory record"

# What a fault BREAKS, as opposed to what it cost. `cost` says what was lost;
# this says who should care, from a closed set, so that a query can ask for
# the records it can actually use instead of only the perfect ones.
#
# SUPERSEDED as a rule, kept as the record of what it costs: every tag now
# demotes (see DEMOTES below). What follows is why only RECORD and ACTIONS
# used to. The reasoning is the
# occlusion rule in CLAUDE.md turned on itself: occlusion is not random, it
# follows particular tables and seats, so excluding hands on grounds that do
# not affect the question being asked biases exactly the per-position
# denominators the rule exists to protect. A hand whose hero hole card went
# unread tells you everything about how the opponents bet; dropping it from
# an opponent's VPIP buys nothing and costs a biased sample.
#
# Nothing is discarded either way -- every fault is still written to
# `occlusions`, with this tag beside it, so any of these can be filtered on
# directly and the decision is reversible.
RECORD = "record"       # not one hand, or self-contradictory: trust none of it
ACTIONS = "actions"     # who acted, in what order, for how much
IDENTITY = "identity"   # which player sat at a seat
CARDS = "cards"         # hole cards or board: review and showdown
HERO = "hero"           # which seat was the hero's
# How the hand ENDED -- who was still in at the finish, who took it down.
# The betting up to that point can be perfectly good, so this used not to
# demote (it does now, see DEMOTES): demoting it threw away the VPIP and PFR of long, well-read hands
# whose river card simply went unread. What it breaks is the showdown end of
# Gate B -- WTSD, Fold River, Saw Showdown -- which must read such a hand as
# unknown rather than as "nobody got there".
OUTCOME = "outcome"
# WHERE a seat sat relative to the button, and so the order of the betting.
# The actions themselves can be perfectly well observed -- who put in what,
# and when -- while the button that turns them into positions and into a
# clockwise cycle is a seat out. Used not to demote for that reason (it does
# now, see DEMOTES): a hand with
# a suspect button still witnesses its own betting, and VPIP and PFR do not
# ask where anyone sat. What it blocks is everything that does -- stats.
# positions refuses outright, which takes down steal, blind defence and the
# positional splits with it.
POSITION = "position"
BREAKS = (RECORD, ACTIONS, IDENTITY, CARDS, HERO, OUTCOME, POSITION)

# DECIDED (2026-12-12, by the user): a hand carrying ANY fault counts in NO
# statistic. Only a record with nothing wrong with it at all is `ok`, so
# `WHERE validity = 'ok'` -- which every stat in db/battery.py, db/queries.py
# and db/hero.py already funnels through -- now means "perfectly good hand"
# rather than "good enough for what is being asked".
#
# This overrules the per-tag reasoning above and the measurement that backed
# it, and the reasoning is kept rather than deleted because it is still true
# about the COST: the hands this drops are mostly hands whose betting was read
# perfectly and whose hero hole card, or one seat plate, was not, and dropping
# them does bias the denominators in the direction CLAUDE.md's occlusion rule
# warns about. The user's position is that a biased-but-clean sample beats a
# larger one they cannot vouch for, and that the answer is to UNFLAG hands
# rather than to tolerate flags. Do not re-litigate it; make flags rarer.
#
# The tags are not dead. Nothing is discarded -- every fault is still written
# to `occlusions` with its tag -- so the per-flag cost stays measurable
# (`scripts/flag_census.py`, docs/stats.md 24) and that census is what says
# which detector to fix next. `stats.positions` still reads the POSITION tag
# directly, which is now belt and braces rather than the only gate.
DEMOTES = BREAKS


def _validity(hand: Hand, truncated_start: bool, truncated_end: bool,
              buttons: int = 1,
              *, hero_seated: bool = True,
              showed_ending: bool | None = None
              ) -> tuple[str, list[tuple[str, str]]]:
    """Judge the finished record, not the frames that produced it.

    `partial` is not `invalid`, and neither follows from the mere presence of an
    occlusion: a window clipped by the screen edge, or the button hidden for one
    frame of thirty, costs nothing if the field was read anyway. Validity asks
    what is actually MISSING from the record, so that `WHERE validity = 'ok'`
    means something. Everything blocked is still listed in `occlusions`.

    Two kinds of fault are reported, and they are not the same thing. An
    INCOMPLETE record is missing something and says so. A CONTRADICTORY one
    holds a field that cannot be true, which means some read is wrong without
    saying which. Both make a hand `partial` -- the hand is still real evidence
    and is never dropped -- but they want different repairs, so they are
    labelled differently rather than pooled.
    """
    faults: list[tuple[str, str, str]] = []
    if truncated_start:
        faults.append((INCOMPLETE, "hand begins before the observed span",
                       ACTIONS))
    if truncated_end:
        faults.append((INCOMPLETE, "hand ends after the observed span",
                       ACTIONS))
    if hand.button_seat is None:
        faults.append((INCOMPLETE, "button seat never read", ACTIONS))
    # The button advances exactly once per hand, so a record whose frames show
    # it settled in two places holds two hands. This is a rule, not a
    # threshold, and it is the only direct test for a merge there is.
    #
    # It is caught here rather than in hand_boundaries because the boundary
    # that would have separated them could not be placed: a new hand begins on
    # empty felt and there was no empty felt to put it on, usually because the
    # board was misread as present right through the deal. Flagging beats
    # guessing a split -- every action in the record is real, it is the
    # grouping that is wrong, so `WHERE validity = 'ok'` keeps it out of the
    # stats while nothing is thrown away.
    if buttons > 1:
        faults.append((CONTRADICTION,
                       f"the button settles in {buttons} places, so this is "
                       f"more than one hand in one record", RECORD))
    # Only a missing hero the table actually HAD is a fault. A session spent
    # watching a table -- waiting for a seat, or filming it -- has no hero in
    # any of its hands, and flagging all of them says the parse failed when it
    # read everything there was. Measured on one such recording: 69 of 75
    # hands flagged for this alone, 100% of the session, while 367 of 373 seat
    # stacks read cleanly.
    #
    # The caller decides `hero_seated` over the whole table session, so a hero
    # who sits down PART WAY through one still flags the hands before they
    # arrived. That is the conservative direction -- it over-flags a few hands
    # rather than hiding a real miss -- and it is the honest limit of a signal
    # that cannot tell "absent" from "unread" within a single hand.
    if hand.hero_seat is None and hero_seated:
        faults.append((INCOMPLETE, "hero seat never read", HERO))
    # Only a seat that was IN the hand. `dealt_in is False` is a chair we
    # watched decline the deal -- a player waiting for the blinds, or sitting
    # out -- and such a seat puts no money in, takes no action and appears in
    # no denominator, so whether its name read is not a fact about this hand.
    # Measured on the four A/B clips: 10 of the 11 unreadable seats were never
    # dealt in, 8 of them watched declining, so the fault was mostly voiding
    # whole hands over a name nothing needed (docs/stats.md 62).
    unread = [s.seat for s in hand.seats
              if s.name_raw is None and s.dealt_in is not False]
    if unread:
        faults.append((INCOMPLETE, "seats present but unreadable: "
                       + ", ".join(str(i) for i in unread), IDENTITY))
    # One card of a two-card hand is not a hand. It is kept -- it is real
    # evidence of what was exposed -- but it must not read as complete.
    half = [s.seat for s in hand.seats if s.hole_cards and len(s.hole_cards) < 2]
    if half:
        faults.append((INCOMPLETE, "only one of two hole cards read at seats: "
                       + ", ".join(str(i) for i in half), CARDS))
    # A board is dealt 3 then 1 then 1, so it is 0, 3, 4 or 5 cards and never
    # anything else. The board kept is the FULLEST seen across the hand, so a
    # count of 1 or 2 does not mean a street was caught mid-deal -- it means
    # cards were there and were never read. Measured: the two hands this
    # catches are the one a tournament overlay sat across, and one of them was
    # being reported `ok` with a third of its flop missing.
    if len(hand.board) in (1, 2):
        # ACTIONS, not CARDS: the board is what says which street an action
        # belongs to, so a board that cannot be read leaves every action after
        # it attributed to a street that may be wrong. Missing hole cards cost
        # only the review; a missing board costs the betting record.
        faults.append((INCOMPLETE,
                       f"board shows {len(hand.board)} cards, which no street "
                       f"deals", ACTIONS))
    # A record that never judged a seat's plate does not know what became of
    # that player, and a hand whose outcome is unknown for some of its players
    # is not a complete hand.
    #
    # This is the fragment detector. Measured before it existed: 204 of 880
    # clean hands (23%) spanned ten sampled frames or fewer -- five seconds at
    # 2 fps, where a real nine-handed hand runs twenty to sixty. They carried
    # 1,840 dealt seats into every stat denominator while contributing 167
    # actions between them, which drags VPIP down by diluting it with players
    # who were never observed doing anything.
    #
    # It is expressed as "whose fate is unknown" rather than as a minimum
    # frame count on purpose. A threshold would be a tuned parameter standing
    # in for the thing actually wanted; this asks the question directly, and
    # a short record that DID see everyone fold is a real hand and stays `ok`.
    #
    # It could not be written until Seat.has_cards became three-state: it
    # defaulted to True, so every unjudged plate arrived as a survivor and
    # this test caught nothing at all.
    #
    # AND IN THE FORM IT WAS FIRST WRITTEN IT STILL CAUGHT NOTHING. The
    # condition was `dealt_in is True and has_cards is None`, and `_hand`
    # cannot produce that pair: `dealt_in` is True only where `any(lit)`, and
    # a non-empty `lit` is exactly what makes `_still_in` return a bool rather
    # than None. So the two halves excluded each other and the rule was
    # unreachable for every hand this module builds -- verified by driving a
    # session whose seat 4 is never judged through build_hands: the seat comes
    # back dealt_in=None, has_cards=None, and no fault mentions it.
    # tests/test_tracker.py pins that, so the dead form cannot come back.
    #
    # What the prose says is "plate never read", and that is the condition
    # used now: a plate nothing ever judged, in a hand that did not watch the
    # player decline the deal. `dealt_in is False` is a seat we WATCHED sit
    # out, which is knowledge, not a gap.
    #
    # Tagged OUTCOME rather than ACTIONS, so it records without demoting. Two
    # reasons, and neither is a preference about flag rates. The claim is
    # about what became of a player, which is what OUTCOME names and what the
    # showdown end of Gate B already gates on. And the fragments this was
    # built to catch are caught by the live rule below -- a record with no
    # action of any kind -- so demoting here a second time would mostly
    # demote long, well-read hands with one dark plate in them, which is the
    # trade the OUTCOME tag was introduced to stop making.
    unjudged = [s.seat for s in hand.seats
                if s.has_cards is None and s.dealt_in is not False]
    if unjudged:
        faults.append((INCOMPLETE,
                       "plate never read, so the hand's outcome is unknown "
                       "for seats: " + ", ".join(str(i) for i in unjudged),
                       OUTCOME))
    # A hand ends with one player holding cards, or with a showdown on a
    # five-card board. Anything else means this record stopped before the hand
    # resolved -- or that a plate never dimmed, or the river card was never
    # read, and there is no way here to tell those apart.
    #
    # Measured on one 635s recording: only 11 of 35 records show a hand
    # concluding, and none of the causes is rare -- genuine one-to-six-frame
    # fragments, boards never read at all (one record runs 161 frames with an
    # empty board and four lit plates, and 80 seconds of nine-handed poker
    # certainly saw a flop), and plates that stay lit.
    #
    # Tagged OUTCOME rather than RECORD after measuring what demoting costs:
    # it took the clean rate from 60% to 23%, and much of what it removed was
    # long well-read hands -- 169 frames, 10 actions, a board of four --
    # whose betting is fine and whose river card was simply missed.
    # `showed_ending` is `_hand`'s answer, and it knows something this
    # function cannot see: whether the felt was swept just after the record
    # ended, which is where a hand's ending lands. Passed in rather than
    # recomputed. A caller with no frames -- a synthetic record, or a hand
    # read back off an artifact -- gets the question asked of the record
    # alone, which is what this did for every caller before.
    survivors = [s.seat for s in hand.seats if s.has_cards is True]
    if showed_ending is None:
        showed_ending = not (len(survivors) > 1 and len(hand.board) < 5)
    if not showed_ending and not truncated_end:
        faults.append((CONTRADICTION,
                       f"{len(survivors)} players still holding cards with no "
                       f"showdown (board of {len(hand.board)}), so this record "
                       f"does not show the hand ending", OUTCOME))
    # A record in which NOBODY was seen to do anything did not witness the
    # hand at all. There is no threshold in this: a hand of poker cannot
    # happen with zero voluntary actions, because somebody has to put the
    # last chip in or fold. This is what a true fragment looks like -- one to
    # three frames, every plate lit, nothing else -- and unlike the rule
    # above it DOES demote, because an empty betting record is exactly what a
    # stat denominator must not be counting.
    #
    # "Nobody was seen to do anything" has to mean BOTH channels, though, and
    # it did not: it asked `actions` alone, which is the badge channel and the
    # narrower of the two by a wide margin -- the bet label is unreadable on
    # roughly 60% of lit seat-frames, which is why commitments.py exists. A
    # record whose badges all fell between samples but whose money reconciles
    # against an independently-read pot caption HAS witnessed the hand, and
    # the battery can already use it: `_pfr` recovers raises from an unshared
    # rung and `committed_pf` is read straight off this channel, both gated on
    # the same `trusted`. Demoting it put those hands behind `validity = 'ok'`
    # and threw away the stats the money channel was built to supply.
    #
    # `trusted` ALONE WOULD NOT DO, and it is worth saying why, because it
    # reads like enough. It means the summed commitments agree with a pot
    # caption read from different pixels -- but a record that opens on a fresh
    # pot and witnesses nothing agrees TRIVIALLY: every commitment is zero,
    # the caption shows the dead money, and the sum reconciles. That is
    # precisely the sliver this rule is the detector for, so gating on
    # `trusted` by itself would have hidden exactly the records it must keep
    # visible, in the one fault in `_validity` that fires on a record having
    # witnessed nothing at all.
    #
    # So the money channel has to have seen money MOVE, not merely add up:
    # some seat above one big blind, which is `raises`. Below that the
    # channel cannot tell a blind from a limp (see commitments._ladder), so
    # it is not a witness to anything there and the record stays demoted.
    witnessed = [a for a in hand.actions if a.kind not in ("post", "ante")]
    c = hand.commitments
    money = c is not None and c.trusted and c.raises > 0
    if hand.seats and not witnessed and not money:
        faults.append((INCOMPLETE,
                       "no action of any kind was observed, so this record "
                       "did not witness the hand", ACTIONS))
    # The same card cannot be in two places at once. This does not say WHICH
    # read is wrong, only that one of them is, so the hand must stop reading
    # as complete.
    seen = collections.Counter(hand.board)
    for s in hand.seats:
        seen.update(s.hole_cards or [])
    twice = sorted(c for c, n in seen.items() if n > 1 and "?" not in c)
    if twice:
        faults.append((CONTRADICTION,
                       "card read in two places at once: " + ", ".join(twice),
                       RECORD))

    if not hand.seats or hand.table is None:
        return "invalid", faults or [(INCOMPLETE, "no seats read", RECORD)]
    demoting = [f for f in faults if f[2] in DEMOTES]
    return ("partial" if demoting else "ok"), faults


def track(states: list[FrameState], video_id: str, *,
          fps: float = 1.0,
          rejoin_gap_s: float | None = REJOIN_GAP_S
          ) -> tuple[list[TableSession], list[Hand]]:
    """Frame states -> table sessions and hands.

    `fps` is the rate the states were SAMPLED at, not the video's own rate. It
    converts the wall-clock tolerances at the top of this module into frame
    counts; getting it wrong does not crash anything, it quietly fragments
    hands (see the note on SESSION_GAP_S).

    `rejoin_gap_s` closes the seams SESSION_GAP_S opened where the window
    detector merely lost a table for a few seconds and the roster and the
    stacks say it carried on -- `stitch.rejoin_within`, which is the same
    test the file-boundary join uses. `None` turns it off and leaves every
    split exactly where `table_sessions` put it. It is ON, at REJOIN_GAP_S,
    on the measurement in that constant's note: 634 of 2,558 within-file
    seams close, 1,119 session-edge flags go with them and 89 more hands come
    out clean.
    """
    sessions = table_sessions(states, video_id, fps=fps)
    if rejoin_gap_s is not None:
        # Imported here: stitch reads TableSession from this module, so at
        # module scope this would be a cycle.
        from .stitch import rejoin_within
        sessions, _ = rejoin_within(sessions, fps=fps, max_gap_s=rejoin_gap_s)
    hands: list[Hand] = []
    for s in sessions:
        hands.extend(build_hands(s, fps=fps))
    hands.sort(key=lambda h: (h.frame_start, h.table_session_id))
    return sessions, hands
