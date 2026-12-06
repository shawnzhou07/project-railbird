"""Video in, hand records out. The Python API behind the CLI and the web app.

This is the only place that knows the whole order of operations, so the CLI,
the web worker and a notebook all get the same parse.

Progress is reported through a callback rather than printed, because the web
app needs it on the `videos` row and the CLI needs it on a terminal, and
neither should be baked in here.
"""

from __future__ import annotations

import collections
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .evidence import collect as collect_evidence
from .export import read_hands, write_hands
from .frame import FrameState, read_frame
from .model import Hand
from .registry import Player, apply, link, observe, resolve
from .tracker import TableSession, track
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
    video: VideoInfo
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


def _read_one(job):
    """Worker body. Must be module level so it can be pickled to a subprocess."""
    index, t_ms, shape, buf = job
    import numpy as _np
    state = read_frame(_np.frombuffer(buf, _np.uint8).reshape(shape), index)
    state.t_ms = t_ms
    return state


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
    if workers == 1:
        for index, t_ms, frame in frames:
            state = read_frame(frame, index)
            state.t_ms = t_ms
            if on_progress:
                on_progress(ParseProgress(index + 1, total, t_ms, len(state.tables)))
            yield state
        return

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # NOT pool.map. Executor.map builds every future before it yields the
        # first result, so it drains this generator to the end of the video
        # before any frame comes back -- holding one raw frame per SAMPLED
        # FRAME in the parent. At 1 fps that is ~12 MB x 700 frames for a
        # twelve-minute recording, which exhausted memory, had the pool's
        # children killed under it, and left the parse hung with its progress
        # still on zero. Submitting into a bounded window keeps the promise
        # the docstring makes.
        inflight: collections.deque = collections.deque()
        window = max(2, workers * 2)

        def _finish():
            nonlocal done
            state = inflight.popleft().result()
            done += 1
            if on_progress:
                on_progress(ParseProgress(done, total, state.t_ms or 0,
                                          len(state.tables)))
            return state

        for i, t, f in frames:
            inflight.append(pool.submit(_read_one, (i, t, f.shape, f.tobytes())))
            # Results are taken in submission order, so frames still come out
            # in video order however the workers interleave.
            if len(inflight) >= window:
                yield _finish()
        while inflight:
            yield _finish()


def parse(path: str | Path, *, out: str | Path | None = None,
          fps: float = INGEST_FPS,
          start: float = 0.0, duration: float | None = None,
          on_progress: Progress | None = None,
          workers: int | None = None,
          link_players: bool = True,
          evidence_dir: str | Path | None = None,
          on_phase=None) -> ParseResult:
    """Parse a video into hand records, optionally writing the JSONL artifact.

    `link_players=False` disables opponent identity resolution entirely; the
    parse is otherwise identical and every seat keeps player_id = None.

    `fps` exists so the sampling rate stays measurable -- the choice of
    INGEST_FPS is a measurement and has to be repeatable. Nothing in the
    product sets it: the CLI and the web app offer no rate to choose, on
    ingest or on re-ingest.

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
    states = list(read_states(path, fps=fps, start=start, duration=duration,
                              info=info, on_progress=on_progress,
                              workers=workers))
    phase("tracking hands")
    sessions, hands = track(states, info.video_id, fps=fps)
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
            on_progress=lambda d, t: phase(f"saving evidence crops ({d}/{t})"))
    if out is not None:
        phase("writing artifact")
        write_hands(out, hands)
    return ParseResult(video=info, sessions=sessions, hands=hands,
                       frames_read=len(states), players=players,
                       frames_with_tables=sum(1 for s in states if s.tables),
                       evidence_kept=kept)


def relink(out_dir: str | Path) -> tuple[list[Hand], list[Player]]:
    """Re-resolve identity across EVERY artifact in `out_dir`, as one corpus.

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
    players = resolve(observe(hands))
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
