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

    def summary(self) -> str:
        out = [f"{self.path}: {self.frames} frames, {self.tables} table-reads, "
               f"{self.seats} seat-reads"]
        for key, n in sorted(self.dropped.items(), key=lambda kv: -kv[1]):
            out.append(f"  dropped unknown field {key!r} on {n} records")
        for key in self.absent:
            out.append(f"  field {key!r} never present; defaulted")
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
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: not JSON: {exc}") from exc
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
            rep.frames += 1
            rep.tables += len(state.tables)
            rep.seats += sum(len(t.seats) for t in state.tables)
            yield state
    rep.absent = sorted(
        [f"table.{k}" for k in _fields(TableState) - seen_table - {"seats"}]
        + [f"seat.{k}" for k in _fields(SeatState) - seen_seat])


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
