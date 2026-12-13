"""Replay a parse's per-frame notes, so a recording is re-measurable without it.

Every parse writes `out/<video_id>.notes.jsonl.gz` beside its artifact: one
`FrameState` per line, holding everything `tracker`, `actions` and
`commitments` read -- board, pot, button, and per seat the name and stack
boxes, the badge, the commitment and whether the plate was lit. Nothing in the
tree read those files, so re-measuring a tracker change meant re-extracting
frames from the video: one recording at a time, out of 60 GB of them. Read
them and all ten recordings are replayable at the cost of a gunzip.

SCHEMA DRIFT IS THE WHOLE PROBLEM, and it is why this is not three lines.
Artifacts are kept and regenerated as the CV improves (CLAUDE.md), so a notes
file on disk was written by whatever the dataclasses looked like that day,
while `FrameState.from_dict` is strict -- it passes every key straight into
`TableState(**t)` and `SeatState(**s)`, so one field added or renamed since
raises TypeError on line 1. Dropping the unknowns quietly is worse: a field
the tracker reads going missing moves every number downstream and says
nothing. So unknown fields are dropped and REPORTED, and a field the tracker
depends on going missing is an error rather than a default.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .frame import FrameState, SeatState, TableState

# What a replay cannot do without. Not every field of the dataclass -- most
# are optional and a parse that never read one legitimately omits it -- but
# the ones tracker.hand_boundaries, _hand and the commitment reader index
# directly. Missing, they would silently read as "nothing there", which the
# boundary detectors take as positive evidence that a hand ended.
REQUIRED_TABLE = ("seats", "board", "pot", "dealer_seat")
REQUIRED_SEAT = ("seat", "anchor", "has_cards")


@dataclass
class Report:
    """What the file turned out to hold. Printed, not just counted."""

    path: str
    frames: int = 0
    tables: int = 0
    seats: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    absent: list[str] = field(default_factory=list)
    # Set when the file ends mid-stream, which is what a parse killed in
    # flight leaves behind. The frames before the cut are real and are
    # yielded; the cut itself is reported rather than passed off as the end
    # of the recording, because "the parse stopped here" and "the recording
    # ended here" are different facts about the footage.
    truncated: str | None = None
    # Window reads whose stored TableId was None and whose stored TITLE TEXT
    # parses now. The notes keep the text beside the verdict, so a fix to the
    # title parser reaches footage already parsed -- which is the whole reason
    # the text is in there. Counted rather than silent: a replay that names
    # 16k tables the original parse could not is a different reading of the
    # same frames and the reader has to know.
    retitled: int = 0
    # The file's first line, which is a header rather than a frame: it names
    # the notes format and the parser that wrote the file. Read, not skipped,
    # because "which code produced these frames" is the question a replay is
    # usually being run to answer.
    header: dict = field(default_factory=dict)

    def summary(self) -> str:
        out = [f"{self.path}: {self.frames} frames, {self.tables} table-reads, "
               f"{self.seats} seat-reads"]
        for key, n in sorted(self.dropped.items(), key=lambda kv: -kv[1]):
            out.append(f"  dropped unknown field {key!r} on {n} records")
        for key in self.absent:
            out.append(f"  field {key!r} never present; defaulted")
        if self.retitled:
            out.append(f"  re-read {self.retitled} window titles the parse "
                       f"that wrote this could not name")
        if self.header.get("parser_version"):
            out.append(f"  written by parser {self.header['parser_version']}")
        if self.truncated:
            out.append(f"  TRUNCATED: {self.truncated} -- the parse that "
                       f"wrote this did not finish, so these frames are the "
                       f"start of the recording and not all of it")
        return "\n".join(out)


def _fields(cls) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def _keep(raw: dict, cls, report: Report, where: str) -> dict:
    known = _fields(cls)
    out = {}
    for key, value in raw.items():
        if key in known:
            out[key] = value
        else:
            tag = f"{where}.{key}"
            report.dropped[tag] = report.dropped.get(tag, 0) + 1
    return out


def _open(path: Path):
    """gzip or plain, decided by content rather than by the name."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def iter_states(path: str | Path,
                report: Report | None = None) -> Iterator[FrameState]:
    """One FrameState per line, with unknown fields dropped and reported.

    Streams. A long recording holds tens of thousands of frame states and
    there is no reason for the caller to have them all at once -- `tracker`
    does, but that is its choice to make.
    """
    path = Path(path)
    rep = report if report is not None else Report(path=str(path))
    rep.path = str(path)
    seen_table: set[str] = set()
    seen_seat: set[str] = set()
    with _open(path) as fh:
        for n, line in enumerate(_lines(fh, path, rep), 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                # The LAST line of a truncated file is the one the writer was
                # in the middle of. Anywhere else, a line that is not JSON is
                # corruption and still raises.
                if rep.truncated:
                    rep.truncated = f"{rep.truncated}; last line incomplete"
                    break
                raise ValueError(f"{path}:{n}: not JSON: {exc}") from exc
            # Line 1 is a header, not a frame. Every notes file on disk
            # opens with one -- {"notes_version": .., "parser_version": ..,
            # "ingest_version": ..} -- and none of those keys belong to
            # FrameState, so passing it through `_keep` left an empty dict
            # and `FrameState(**{})` raised on the first line of every real
            # file in the data directory.
            if n == 1 and "tables" not in raw and _looks_like_header(raw):
                rep.header = raw
                continue
            tables = []
            for t in raw.pop("tables", []):
                t = _keep(t, TableState, rep, "table")
                seen_table |= set(t)
                missing = [k for k in REQUIRED_TABLE if k not in t]
                if missing:
                    raise ValueError(
                        f"{path}:{n}: table record has no "
                        + ", ".join(repr(k) for k in missing)
                        + " -- the tracker reads those, and defaulting them "
                          "would read as an empty table rather than as an "
                          "unread one")
                seats = []
                for s in t.pop("seats", []):
                    s = _keep(s, SeatState, rep, "seat")
                    seen_seat |= set(s)
                    missing = [k for k in REQUIRED_SEAT if k not in s]
                    if missing:
                        raise ValueError(
                            f"{path}:{n}: seat record has no "
                            + ", ".join(repr(k) for k in missing))
                    seats.append(s)
                t["seats"] = seats
                tables.append(t)
            raw = _keep(raw, FrameState, rep, "frame")
            raw["tables"] = tables
            state = FrameState.from_dict(raw)
            rep.retitled += _retitle(state)
            rep.frames += 1
            rep.tables += len(state.tables)
            rep.seats += sum(len(t.seats) for t in state.tables)
            yield state
    rep.absent = sorted(
        [f"table.{k}" for k in _fields(TableState) - seen_table - {"seats"}]
        + [f"seat.{k}" for k in _fields(SeatState) - seen_seat])


def _retitle(state: FrameState) -> int:
    """Parse the stored title text again where the stored verdict was None.

    A notes file holds both what the title bar SAID and what the parser made
    of it, and the second one goes stale every time the parser improves. The
    text does not. So a replay asks the current parser again, and only where
    the old answer was "no table at all" -- a read that already has an
    identity is left exactly as the parse recorded it, because overruling it
    here would quietly rewrite history rather than extend it.

    This is what makes the title fix retroactive: 26% of one recording's
    window reads carried a perfectly readable title that the old regex refused
    for want of the "[N]" group, and every one of them dropped its window out
    of its table session. Re-reading the text costs a regex per read and no
    video at all.
    """
    from .title import parse_title          # cv2 lives under this import
    n = 0
    for t in state.tables:
        if t.table is None and t.title_text:
            table = parse_title(t.title_text)
            if table is not None:
                t.table = table
                n += 1
    return n


HEADER_KEYS = ("notes_version", "parser_version", "ingest_version")


def _looks_like_header(raw: dict) -> bool:
    """A header names the format and the writer; a frame names a frame.

    Tested on the keys rather than on position alone, so a frame record that
    somehow lost its tables is still an error rather than being swallowed as
    a header.
    """
    return bool(raw) and all(k in HEADER_KEYS for k in raw)


def _lines(fh, path: Path, rep: Report) -> Iterator[str]:
    """The file's lines, surviving a gzip stream that was never closed.

    A parse killed in flight -- five of the fifteen recordings in the data
    directory went that way -- leaves a notes file with flushed frames and no
    trailer, and the gzip reader raises EOFError on the tail rather than
    returning the frames before it. Those frames are the entire reason the
    file is written as it is read, so they are yielded and the cut is put in
    the report.
    """
    while True:
        try:
            line = fh.readline()
        except (EOFError, OSError) as exc:
            rep.truncated = f"{type(exc).__name__} at line {rep.frames + 1}"
            return
        if not line:
            return
        yield line


def load(path: str | Path) -> tuple[list[FrameState], Report]:
    """Every state in the file, and what the file turned out to hold."""
    rep = Report(path=str(path))
    return list(iter_states(path, rep)), rep


def notes_path(artifact: str | Path) -> Path:
    """The notes file beside an artifact: out/x.jsonl -> out/x.notes.jsonl.gz"""
    artifact = Path(artifact)
    if artifact.name.endswith(".notes.jsonl.gz"):
        return artifact
    return artifact.with_suffix("").with_suffix(".notes.jsonl.gz") \
        if artifact.name.endswith(".jsonl") \
        else Path(str(artifact) + ".notes.jsonl.gz")


# ----------------------------------------------------------------- writing
#
# The reader above was written first, against notes files an older parser had
# left behind, and the sentence at the top of this module -- "every parse
# writes" -- was not true when it was written: nothing in the tree wrote one.
# Measured consequence: ten recordings whose frames had already been read
# could only be re-measured by decoding 60 GB of video again.
#
# The write streams, and that is the point rather than an optimisation.
# `pipeline.parse` reads every frame before the tracker sees any of them, and
# frame reading is nearly all of the cost -- dozens of tesseract calls each.
# A parse interrupted at 90% used to leave nothing at all: five of the
# fifteen recordings in the data directory failed exactly that way, with
# "the server stopped while this was parsing. Nothing was kept." Written as
# they are read, the frames survive the crash, and `cli rebuild` turns them
# into an artifact without the video.


class Writer:
    """Append FrameStates to a notes file as they are read.

    Used as a context manager, and a no-op when the path is None so the
    caller does not branch: a parse with nowhere to write its artifact has
    nowhere to write its notes either.
    """

    # 2 (2026-12-12): seats carry every candidate badge read
    # (`action_texts`) and every card read carries its rank, suit, template
    # score and box (`board_reads`, `hole_reads`). Version 1 notes replay
    # unchanged -- the fields are additive and optional, and `replay.Report`
    # lists them as absent rather than defaulting them silently.
    NOTES_VERSION = 2

    def __init__(self, path: str | Path | None, *, append: bool = False,
                 parser_version: str | None = None):
        self.path = Path(path) if path is not None else None
        self._mode = "at" if append else "wt"
        self._parser_version = parser_version
        self._fh = None
        self.frames = 0

    def __enter__(self) -> "Writer":
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Not "wb": the whole value of this file is being able to open
            # what a dead parse left behind, and a gzip stream closed by
            # SIGKILL is still readable up to its last flushed member.
            self._fh = gzip.open(self.path, self._mode, encoding="utf-8")
            if self._mode == "wt":
                # One header line, as every notes file in the data directory
                # already carries. It says which code read these frames,
                # which is what tells a reader whether a replay of them is
                # stale.
                self._fh.write(json.dumps(
                    {"notes_version": self.NOTES_VERSION,
                     "parser_version": self._parser_version}) + "\n")
                self._fh.flush()
        return self

    def write(self, state: FrameState) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(dataclasses.asdict(state),
                                  sort_keys=True) + "\n")
        self.frames += 1
        # Flushed per frame, for the same reason. A frame costs dozens of OCR
        # calls; a flush costs nothing beside it.
        self._fh.flush()

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def write_states(path: str | Path, states) -> int:
    """Write a whole sequence at once. Returns the number written."""
    with Writer(path) as w:
        for state in states:
            w.write(state)
        return w.frames
