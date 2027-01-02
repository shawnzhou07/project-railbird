"""Video in, hand records out. The Python API behind the CLI and the web app.

This is the only place that knows the whole order of operations, so the CLI,
the web worker and a notebook all get the same parse.

Progress is reported through a callback rather than printed, because the web
app needs it on the `videos` row and the CLI needs it on a terminal, and
neither should be baked in here.
"""

from __future__ import annotations

import collections
import math
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .evidence import collect as collect_evidence
from . import replay
from .export import read_hands, write_hands
from .frame import FrameState, read_frames
from .model import Hand
from .registry import Player, apply, link, observe, resolve
from . import stitch
from .tracker import (REJOIN_GAP_S, TableSession, build_hands,
                      table_sessions, track)
from .video import INGEST_FPS, VideoInfo, iter_frames, probe

Progress = Callable[["ParseProgress"], None]


@dataclass
class ParseProgress:
    frames_done: int
    frames_total: int | None
    t_ms: int
    tables_seen: int

    @property
    def fraction(self) -> float | None:
        if not self.frames_total:
            return None
        return min(1.0, self.frames_done / self.frames_total)


@dataclass
class ParseResult:
    # None after a `rebuild`, which never opens the video and so cannot
    # probe it. Every caller that reads it has the video in hand already.
    video: VideoInfo | None
    sessions: list[TableSession]
    hands: list[Hand]
    frames_read: int
    # Sampled frames in which at least one table window was detected. Zero
    # here means the detector never saw a table in the whole recording, which
    # is a failed parse however cleanly it ran -- see `saw_no_tables`.
    frames_with_tables: int = 0
    evidence_kept: int = 0
    # Empty when identity resolution is switched off. Nothing else depends on
    # it -- see the scope note in CLAUDE.md and the seam in registry.py.
    players: list[Player] = field(default_factory=list)

    @property
    def saw_no_tables(self) -> bool:
        """True when frames were read but no table window was ever found.

        Worth its own flag because it is indistinguishable from success at
        every other layer: the parse completes, writes an empty artifact and
        reports done. Two full recordings were ingested that way, and the only
        symptom was an empty row in the browser with no error on it.
        """
        return self.frames_read > 0 and self.frames_with_tables == 0

    @property
    def validity_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for h in self.hands:
            out[h.validity] = out.get(h.validity, 0) + 1
        return out


# How many raw frames one worker task may carry. Batching is what amortises
# tesseract's ~75ms startup over more than one frame (see frame.read_frames),
# but a batch is held in memory twice -- once in the parent until the task is
# submitted, once in the child -- so it is sized in BYTES rather than frames:
# the corpus runs from 1436x1052 (4.5 MB a frame) to 2346x1736 (12 MB), and a
# fixed count of eight would mean 36 MB on one recording and 98 MB on another.
BATCH_BYTES = 48 << 20
BATCH_MAX = 8


# How long a span one worker reads on its own, in seconds of footage.
#
# MEASURED 2026-12-25 on 30s of recording 6.37.43 PM, 240 frames, same digest
# both ways: one worker burned 92.5s of CPU and eight workers burned 178.3s --
# 1.93x the CPU for byte-identical output. The pool was not doing extra work,
# it was doing the SAME work twice, because `ocr._CACHE` lives in a process and
# the frames were handed out in four-frame batches. Worker k saw frames
# 32i+4k..32i+4k+4, so between its batches the footage moved on 28 frames --
# three and a half seconds at 8 fps -- and the 75% of crops that are
# byte-identical to one already read (ocr.ocr_batch) were identical to a crop
# in ANOTHER worker's cache. Eight workers therefore bought 3.2x wall, not 8x.
#
# The repair is to hand each worker a long CONTIGUOUS span and let it decode
# its own frames, so its cache sees consecutive footage the way a single
# process does. Raising BATCH_BYTES instead was measured and is not the same
# thing: a batch is held in memory twice, so 64 frames a batch is 768 MB a
# batch, and ten in flight is the whole machine.
#
# Decode moves into the workers with it, which is a small bonus -- 11ms of the
# ~100ms a frame cost, and it was serial in the parent.
#
# A/B over one 300s span of recording 2026-12-16 9.07.46 PM, 2400 frames,
# digest caf119ab1e511b477312a7a1 both ways:
#
#                        wall     CPU
#     frame batches     311s    1788s
#     spans             223s    1271s     -28% wall, -29% CPU
SPAN_MIN_S = 20.0
# Spans per worker. More than one, because a worker that draws a busy span is
# otherwise the one everybody waits for: on the A/B below, SEVEN spans over
# eight workers ran 249s against a 178s average, 40% of the wall spent on one
# straggler, and cutting the same footage into fifteen took it to 223s for the
# same CPU. The cache does not pay for it, because a pool process is reused
# and `ocr._CACHE` outlives the span that filled it.
SPANS_PER_WORKER = 4
# A span's results are held whole -- a future cannot stream -- so a very long
# recording is cut into more spans than the rule above asks for rather than
# into bigger ones.
#
# It is also what PROGRESS is reported in. A span's frames all arrive at once,
# so the bar moves in steps of this size and says nothing at all until the
# first span lands: at 1600 frames that was four minutes of a parse looking
# hung before the first tick, on a machine whose owner has been caught out by
# a parse that really was asleep. 240 frames is thirty seconds of footage at
# INGEST_FPS, which keeps the cache locality that matters -- the crops that
# repeat are seconds apart, not minutes -- and costs about 4% more CPU than
# spans four times as long (measured: 15 spans 1271s, 30 spans 1329s).
SPAN_MAX_FRAMES = 240


def _read_span(job):
    """Worker body: decode a contiguous span and read every frame of it.

    Must be module level so it can be pickled to a subprocess. The worker
    opens the video itself, so the parent never holds a raw frame and the
    child's OCR cache sees consecutive footage.

    The parent's `VideoInfo` is handed over with the job. Without it every
    span re-probed the file, and `probe` HASHES THE WHOLE RECORDING: one
    span per 30s of footage means 120 full reads and SHA-256s of a
    multi-gigabyte file per hour of footage, in the workers, competing with
    the OCR they are there to do.
    """
    path, fps, start, duration, base, info = job
    items: list = []
    stamps: list[int] = []
    for i, t_ms, buf in iter_frames(path, fps=fps, start=start,
                                    duration=duration, info=info):
        items.append((buf.copy(), base + i))
        stamps.append(t_ms)
    states = read_frames(items)
    for state, t_ms in zip(states, stamps):
        state.t_ms = t_ms
    return states


def _spans(start: float, span: float, fps: float, workers: int
           ) -> list[tuple[float, float, int]]:
    """Cut [start, start+span) into contiguous pieces, one per worker task.

    Each piece is (its own start, its duration, the global index of its first
    sampled frame). Piece boundaries land on the sampling grid, so the frames
    are the ones a single continuous read would have produced -- VERIFIED by
    digest, 128 of 128 frames identical in t_ms and pixels across a split.
    """
    if span <= 0:
        return [(start, span, 0)]
    want = max(1, min(int(math.ceil(span / SPAN_MIN_S)),
                      workers * SPANS_PER_WORKER))
    per = span / want
    if per * fps > SPAN_MAX_FRAMES:
        want = max(1, int(math.ceil(span * fps / SPAN_MAX_FRAMES)))
        per = span / want
    # On the grid: a span holds a whole number of sampled frames, so the next
    # one begins exactly where this one's samples stop.
    step = max(1, int(round(per * fps)))
    out = []
    base = 0
    total = int(math.ceil(span * fps))
    while base < total:
        n = min(step, total - base)
        out.append((start + base / fps, n / fps, base))
        base += n
    return out or [(start, span, 0)]


def read_states(path: str | Path, *, fps: float = INGEST_FPS, start: float = 0.0,
                duration: float | None = None, info: VideoInfo | None = None,
                on_progress: Progress | None = None,
                workers: int | None = None) -> Iterator[FrameState]:
    """Sample a video and read every frame, in video order.

    Frames are independent, and reading one is dominated by OCR, so they are
    farmed out to a process pool. Frames are fed in lazily and only `workers`
    of them are in flight at once, so memory stays flat on a long recording
    rather than growing with its length.
    """
    info = info or probe(path)
    span = duration if duration is not None else max(0.0, info.duration - start)
    total = int(span * fps) if span else None
    frames = iter_frames(path, fps=fps, start=start, duration=duration, info=info)

    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))

    done = 0
    batch_size = max(1, min(BATCH_MAX,
                            BATCH_BYTES // max(1, info.width * info.height * 3)))

    def _batches():
        held: list = []
        for item in frames:
            held.append(item)
            if len(held) >= batch_size:
                yield held
                held = []
        if held:
            yield held

    if workers == 1:
        for held in _batches():
            states = read_frames([(f, i) for i, _t, f in held])
            for state, (_i, t_ms, _f) in zip(states, held):
                state.t_ms = t_ms
                done += 1
                if on_progress:
                    on_progress(ParseProgress(done, total, t_ms,
                                              len(state.tables)))
                yield state
        return

    # The parent decodes nothing: each worker opens the video at its own span.
    # `frames` above is only consulted on the single-worker path, so it is
    # closed here rather than left to decode a video nobody reads.
    frames.close()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # NOT pool.map. Executor.map builds every future before it yields the
        # first result, so it drains this generator to the end of the video
        # before any frame comes back. Submitting into a bounded window keeps
        # the promise the docstring makes: with spans the bound is on RESULTS
        # rather than on raw frames, which is why a span is capped in frames.
        inflight: collections.deque = collections.deque()
        window = max(2, workers + 2)

        def _finish():
            nonlocal done
            states = inflight.popleft().result()
            for state in states:
                done += 1
                if on_progress:
                    on_progress(ParseProgress(done, total, state.t_ms or 0,
                                              len(state.tables)))
            return states

        for s_start, s_dur, base in _spans(start, span, fps, workers):
            inflight.append(pool.submit(
                _read_span, (str(path), fps, s_start, s_dur, base, info)))
            # Results are taken in submission order, so frames still come out
            # in video order however the workers interleave.
            if len(inflight) >= window:
                yield from _finish()
        while inflight:
            yield from _finish()


def _resume(notes: Path | None, phase) -> tuple[list, int]:
    """The frames a dead parse already read, and how many there were.

    The notes file is rewritten from what was readable before anything is
    appended to it. A parse killed mid-write leaves a line half-finished and
    a gzip stream with no trailer; appending after either would bury the good
    frames behind a broken one.
    """
    if notes is None or not notes.exists():
        return [], 0
    prior, report = replay.load(notes)
    if not prior:
        return [], 0
    phase(f"resuming after {len(prior)} frames already read")
    if report.truncated:
        replay.write_states(notes, prior)
    return prior, len(prior)


def parse(path: str | Path, *, out: str | Path | None = None,
          fps: float = INGEST_FPS,
          start: float = 0.0, duration: float | None = None,
          on_progress: Progress | None = None,
          workers: int | None = None,
          link_players: bool = True,
          rejoin_gap_s: float | None = REJOIN_GAP_S,
          evidence_dir: str | Path | None = None,
          resume: bool = False,
          on_phase=None) -> ParseResult:
    """Parse a video into hand records, optionally writing the JSONL artifact.

    `link_players=False` disables opponent identity resolution entirely; the
    parse is otherwise identical and every seat keeps player_id = None.

    `fps` exists so the sampling rate stays measurable -- the choice of
    INGEST_FPS is a measurement and has to be repeatable. Nothing in the
    product sets it: the CLI and the web app offer no rate to choose, on
    ingest or on re-ingest.

    `resume=True` picks a dead parse up where it stopped. The frames already
    in the notes file are taken as read and the video is opened at the next
    one, which is the whole saving: frame reading is nearly all of the cost,
    and five of the fifteen recordings in the data directory died partway and
    kept nothing. It is deliberately opt-in -- silently continuing a file
    found on disk would make "parse this video" mean something different
    depending on what a previous run left behind.

    `on_phase(name)` names the stage about to run. Reading frames is only the
    first of five, and it is the only one `on_progress` covers -- the evidence
    pass alone re-decodes the whole video. A caller that reports progress but
    not phase shows a bar at 100% and then nothing for minutes.
    """
    def phase(name: str) -> None:
        if on_phase is not None:
            on_phase(name)

    info = probe(path)
    phase("reading frames")
    # Written as they are read, not after. Frame reading is nearly the whole
    # cost of a parse -- dozens of tesseract calls per frame -- and five of
    # the fifteen recordings in the data directory died mid-parse and kept
    # nothing at all. Streamed to the notes file, those frames survive the
    # crash and `cli rebuild` finishes the job without the video. The same
    # file is what makes a parsed recording re-measurable afterwards
    # (railbird/replay.py).
    notes = replay.notes_path(out) if out is not None else None
    states, from_notes = _resume(notes, phase) if resume else ([], 0)
    # Where the video is opened, which is NOT `start`: that is the user's
    # offset into the recording and is still what the evidence pass needs.
    seek = start + from_notes / fps
    left = None if duration is None else max(0.0, duration - from_notes / fps)
    with replay.Writer(notes, append=from_notes > 0,
                       parser_version=PARSER_VERSION) as notebook:
        if left is None or left > 0:
            for state in read_states(path, fps=fps, start=seek, duration=left,
                                     info=info, on_progress=on_progress,
                                     workers=workers):
                # Frame indices count SAMPLED frames from the start of the
                # parse, so a resumed frame carries on the run's numbering
                # rather than restarting at zero -- hand ids are derived from
                # them, and two hands numbered alike is not a thing to fix
                # downstream.
                state.frame_index += from_notes
                states.append(state)
                notebook.write(state)
    phase("tracking hands")
    sessions, hands = track(states, info.video_id, fps=fps,
                            rejoin_gap_s=rejoin_gap_s)
    for h in hands:
        h.parser_version = PARSER_VERSION
    # Identity resolution runs BEFORE the artifact is written, so player_id is
    # part of the canonical record and the database stays derivable from it.
    phase("resolving identity")
    players = link(hands) if link_players else []

    # Second pass, before the artifact is written so the crops are referenced
    # from it. Only the regions worth keeping are re-read.
    kept = 0
    if evidence_dir is not None:
        phase("saving evidence crops")
        kept = collect_evidence(
            path, hands, states, evidence_dir, fps=fps, start=start, info=info,
            workers=workers,
            on_progress=lambda d, t: phase(f"saving evidence crops ({d}/{t})"))
    if out is not None:
        phase("writing artifact")
        write_hands(out, hands)
    return ParseResult(video=info, sessions=sessions, hands=hands,
                       frames_read=len(states), players=players,
                       frames_with_tables=sum(1 for s in states if s.tables),
                       evidence_kept=kept)



def rebuild(notes: str | Path, *, out: str | Path | None = None,
            fps: float = INGEST_FPS, link_players: bool = True,
            rejoin_gap_s: float | None = REJOIN_GAP_S
            ) -> tuple[ParseResult, replay.Report]:
    """Re-run the tracker over a parse's notes, with no video in sight.

    Everything after frame reading -- hand boundaries, table sessions, the
    action and commitment channels, identity -- is a pure function of the
    FrameStates, and `parse` now writes those as it reads them. So a CV change
    downstream of the frame, and there have been many, can be applied to a
    recording already parsed for the cost of a gunzip rather than by decoding
    the video again. Measured on this corpus: the ten parsed recordings are
    4h 23m of footage at roughly 0.34x realtime, so about ninety minutes of
    machine time that a rebuild does not spend.

    Two things it deliberately does not do, both because they need the pixels:
    no evidence crops, and nothing re-read at a different `fps` -- the notes
    hold the frames that were sampled, at the rate they were sampled. A
    rebuild at a different rate is a re-parse, and this refuses rather than
    quietly producing one that claims otherwise.

    Returns the result and the drift report, which is not optional output: a
    notes file predates today's dataclasses by definition, and what it turned
    out to be missing is part of reading any number that comes out of it.
    """
    notes = Path(notes)
    report = replay.Report(path=str(notes))
    states = list(replay.iter_states(notes, report))
    if not states:
        raise ValueError(f"{notes}: no frame states; nothing to rebuild from")
    video_id = notes.name.split(".")[0]
    sessions, hands = track(states, video_id, fps=fps,
                            rejoin_gap_s=rejoin_gap_s)
    for h in hands:
        h.parser_version = PARSER_VERSION
    players = link(hands) if link_players else []
    if out is not None:
        write_hands(out, hands)
    return ParseResult(
        video=None, sessions=sessions, hands=hands, frames_read=len(states),
        players=players,
        frames_with_tables=sum(1 for s in states if s.tables),
        evidence_kept=0), report


def rebuild_capture(recordings: list[stitch.Recording], *,
                    out_dir: str | Path | None = None,
                    fps: float = INGEST_FPS, link_players: bool = True,
                    rejoin_gap_s: float | None = REJOIN_GAP_S
                    ) -> tuple[dict[str, ParseResult], stitch.StitchReport,
                               list[replay.Report]]:
    """Rebuild several recordings TOGETHER, joining a table across their seams.

    One playing session is not always one file: the recording gets stopped and
    started again while the table carries on. Rebuilt one file at a time, the
    seam reads as the end of a table session -- the hand in progress is cut in
    two and flagged, the last hand before the stop has no successor to be paid
    out of, and `hand_no` restarts in the middle of a session that never
    ended. Rebuilt together, the spans are joined where the money says no hand
    was played in the gap, and all of that falls out of `build_hands` as
    normal. railbird/stitch.py is the decision; this is the plumbing.

    Deliberately a REBUILD and not a parse: the whole join is downstream of the
    frame, so it runs off the stored notes at the cost of a gunzip and no
    recording has to be ingested again.

    Returns one ParseResult per video_id -- each hand keeps the file it was
    read from, so the artifacts stay per-recording and canonical -- plus the
    stitch report and each recording's drift report.
    """
    per_recording: list[tuple[stitch.Recording, list[TableSession]]] = []
    within: list[stitch.Seam] = []
    drift: list[replay.Report] = []
    frames: dict[str, tuple[int, int]] = {}
    empty: list[str] = []
    for rec in recordings:
        report = replay.Report(path=str(rec.notes))
        states = list(replay.iter_states(rec.notes, report))
        drift.append(report)
        if not states:
            # Skipped, not fatal. One unreadable notes file used to cost only
            # itself, because recordings were rebuilt one at a time; it must
            # not now cost the rest of its capture.
            empty.append(rec.video_id)
            continue
        frames[rec.video_id] = (len(states),
                                sum(1 for s in states if s.tables))
        spans = table_sessions(states, rec.video_id, fps=fps)
        if rejoin_gap_s is not None:
            # Within each file first, then across the files below. The two
            # seams are different questions -- a detector dropout and a stop
            # and restart -- and closing the within-file one first means the
            # cross-file join sees whole spans to compare.
            spans, rejoined = stitch.rejoin_within(spans, fps=fps,
                                                   max_gap_s=rejoin_gap_s)
            within.extend(rejoined.seams)
        per_recording.append((rec, spans))
        # The FrameState wrappers are finished with; the TableStates inside the
        # observations are what the tracker reads from here, and they are
        # shared rather than copied. A capture is several recordings held at
        # once, so this is the difference that keeps it to one recording's
        # worth of frames plus the parsed spans.
        del states

    if not per_recording:
        raise ValueError("no frame states in this capture; nothing to rebuild "
                         "from: " + ", ".join(r.video_id for r in recordings))
    sessions, stitched = stitch.stitch(per_recording, fps=fps)
    stitched.within = within
    for video_id in empty:
        stitched.refused.append(f"{video_id}: no frame states in its notes, "
                                f"so it was left out of this capture")
    hands: list[Hand] = []
    for session in sessions:
        hands.extend(build_hands(session, fps=fps))
    hands.sort(key=lambda h: (h.video_id, h.frame_start, h.table_session_id))
    for h in hands:
        h.parser_version = PARSER_VERSION
    # Over the whole capture at once, which is strictly better than per file
    # for the same reason `relink` exists -- and `relink` still supersedes it.
    players = link(hands) if link_players else []

    results: dict[str, ParseResult] = {}
    for rec in recordings:
        if rec.video_id not in frames:
            continue
        mine = [h for h in hands if h.video_id == rec.video_id]
        read, with_tables = frames[rec.video_id]
        if out_dir is not None:
            write_hands(Path(out_dir) / f"{rec.video_id}.jsonl", mine)
        results[rec.video_id] = ParseResult(
            video=None,
            sessions=[s for s in sessions if s.video_id == rec.video_id],
            hands=mine, frames_read=read, players=players,
            frames_with_tables=with_tables, evidence_kept=0)
    return results, stitched, drift


def relink(out_dir: str | Path,
           decisions=None) -> tuple[list[Hand], list[Player]]:
    """Re-resolve identity across EVERY artifact in `out_dir`, as one corpus.

    `decisions` is the person's manual verdicts on pairs of names
    (`registry.Decisions`). They live in the database rather than in the
    artifacts, so they are passed in: this module knows nothing about a
    connection, and the artifacts stay the canonical parse.

    `parse` resolves within the video it is parsing, because that is all it has
    in front of it. An opponent met in two recordings therefore comes out of
    two parses as two player_ids, and no amount of per-video work can join
    them -- the join needs both videos visible at once, which only something
    corpus-wide can arrange.

    So resolution runs twice, at two scopes, and that is deliberate rather than
    wasteful: the per-video pass keeps each JSONL meaningful on its own, and
    this pass supersedes it with ids that hold across the corpus. Both are the
    same `resolve`, so neither is a special case of identity logic.

    Returns the hands with corpus-wide player_ids applied, ready to load. The
    artifacts on disk are NOT rewritten: they are the canonical parse, and the
    identities here are derived from them -- deterministically, by re-running
    this -- which is what keeps the database disposable. The seam holds: this
    is the only cross-video identity step and it lives behind the same
    `registry` import as everything else.
    """
    hands: list[Hand] = []
    for artifact in sorted(Path(out_dir).glob("*.jsonl")):
        hands.extend(read_hands(artifact))
    players = resolve(observe(hands), decisions=decisions)
    apply(hands, players)
    return hands, players


def _parser_version() -> str:
    """The commit the parse ran at, so an artifact is attributable to code.

    This was the literal string "v1-0" and never moved, which made the field
    worse than empty: every artifact in `out/` claimed the same parser while
    the CV underneath it changed daily, so "was this hand parsed before or
    after the button fix" was unanswerable -- and re-parse measurement is the
    entire reason layer 1 is a text artifact.

    Falls back to "v1-0-unknown" outside a git checkout rather than failing:
    a parse must not depend on git being present.
    """
    import subprocess
    try:
        r = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "describe",
             "--always", "--dirty", "--abbrev=12"],
            capture_output=True, text=True, timeout=5)
        rev = r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        rev = ""
    return f"v1-{rev}" if rev else "v1-0-unknown"


PARSER_VERSION = _parser_version()
