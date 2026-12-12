"""Ground truth: hands a human checked by hand, read and written.

One file per recording, `truth/<video_id>.txt`, in a format a person can read
and edit in a text editor. This module is the only place that knows that
format -- reader and writer together, because a format with two
implementations drifts.

Why a hand is keyed on TABLE + TIMESTAMP and never on hand_id
-------------------------------------------------------------
`hand_id` digests `frame_start`, so every id in the corpus changes whenever
boundary work moves a deal -- which has happened twice already. A label keyed
on it would orphan itself the first time the tracker improved, which is
exactly when the ground truth matters most. Pool, table number and position
in the recording survive a re-parse; the file name carries the video id,
which does not change either.

`match` therefore allows a few seconds of slack: a boundary shift of one or
two sampled frames moves the recorded start of a hand without making it a
different hand.

Why saving backs up rather than appends
---------------------------------------
The original review page's own header said it rewrote the file on each save,
and the hands in it are the only ground truth in the project. So every save
copies the previous bytes to `truth/backups/<video_id>.<utc>.txt` first, and
the new file is written to a temp file and moved into place, so a crash
mid-write cannot leave a half file either. The entries themselves are merged
rather than replaced: saving one hand never touches the others.

The format
----------
    # comment lines, kept out of the data
    video <video_id>

    hand <pool> <table_no> at <mm:ss.s>
      board Jh 4d Qs
      preflop
        s3 post 0.5             # bluffer111
        s7 raise 3              # SlyShark_188
      flop
        s7 check                # SlyShark_188
      name s7 SlyShark_188

The `#` on an action line is DECORATION -- a reminder of who sat there, taken
from the parse when the line was written. Only a `name sN` line is an
authoritative correction, which is why a nine-handed hand carries three of
them: the reviewer typed the three the OCR got wrong.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .model import Hand

HEADER = (
    "# railbird verified hands. Written by the review page; edit by\n"
    "# hand if you must. Every save backs the previous file up to\n"
    "# backups/ first, so a bad save can be undone.\n"
)

STREETS = ["preflop", "flop", "turn", "river"]

# The column the `#` comment starts in, measured off the two files the
# original page wrote: 4 spaces of indent, the body padded to 24, then "# ".
ACTION_INDENT = 4
COMMENT_COL = 24

# Milliseconds of slack when pairing a label against a parsed hand. One or
# two sampled frames of boundary movement must not orphan a label.
SLACK_MS = 4000

# Reading is deliberately more tolerant than writing. The file is meant to be
# edited by hand, and the lost original was tolerant in these exact ways --
# recovered from the dropped stash and matched here so anything it would have
# written still reads:
#
#   indentation ignored, blank lines skipped, `#` stripped MID-line
#   keywords and the `at` separator case-insensitive, `S4` as well as `s4`
#   a video name may contain spaces
#   a table name may be any number of words; the last one is the number
#   three time shapes: `34.2`, `00:34.2`, `12:05`
_VIDEO = re.compile(r"^video\s+(.+)$", re.I)
# Non-greedy name plus a greedy `at` would split on an `at` INSIDE the name,
# so the separator is anchored to the last one on the line.
_HAND = re.compile(r"^hand\s+(.+)\s+at\s+(\S+)$", re.I)
_BOARD = re.compile(r"^board\s+(.*)$", re.I)
_NAME = re.compile(r"^name\s+s(\d+)\s+(.*)$", re.I)
_UNSURE = re.compile(r"^unsure\s+s(\d+)\s*$", re.I)
_ACTION = re.compile(r"^s(\d+)\s+([A-Za-z_-]+)\s*(\S+)?\s*$", re.I)
_TIME = re.compile(r"^(?:(\d+):)?(?:(\d+):)?(\d+(?:\.\d+)?)$")

# An amount these actions cannot be read without. A `bet` with no number is a
# line someone left half-typed, and recording it as "bet, amount unknown"
# would put a hole in the one file that is supposed to have none.
NEEDS_AMOUNT = {"post", "ante", "call", "bet", "raise"}


class TruthError(ValueError):
    """A truth file that could not be read. Carries the line number.

    Raised rather than skipped: a file a person typed into is not a place to
    guess, and a silently dropped label is a label that stops counting
    without saying so.
    """


@dataclass(frozen=True)
class TruthAction:
    street: str
    seat: int
    kind: str
    amount: float | None = None
    # The "# name" comment. Decoration; see the module docstring.
    label: str | None = None


@dataclass
class TruthHand:
    """One hand a person checked. `pool`/`table_no`/`t_ms` are its key."""

    pool: str
    # A string, like TableId.table_no: int() would make "08" and "8" the
    # same table.
    table_no: str
    t_ms: int
    board: list[str] = field(default_factory=list)
    actions: list[TruthAction] = field(default_factory=list)
    # Seat -> corrected name. Only seats the reviewer actually typed.
    names: dict[int, str] = field(default_factory=dict)
    # Seats the reviewer could not read either. Excluded from scoring for
    # this hand rather than counted against the parse: a reviewer who cannot
    # tell must not be made to guess, and a guess in here is worse than a
    # gap, because nothing downstream can tell the two apart.
    unsure: set[int] = field(default_factory=set)

    @property
    def key(self) -> tuple[str, str]:
        return (self.pool, self.table_no)

    def label_for(self, seat: int) -> str | None:
        """The best name this record knows for a seat: a correction first,
        then whatever the comment on one of its action lines said."""
        if seat in self.names:
            return self.names[seat]
        for a in self.actions:
            if a.seat == seat and a.label:
                return a.label
        return None


@dataclass
class TruthFile:
    video_id: str
    hands: list[TruthHand] = field(default_factory=list)

    def find(self, pool: str, table_no: str, t_ms: int,
             slack_ms: int = SLACK_MS) -> TruthHand | None:
        """The checked hand at this table and roughly this time, if any.

        Nearest within the slack rather than first within it, so two hands a
        few seconds apart cannot be picked in file order.
        """
        near = [h for h in self.hands
                if h.key == (pool, table_no) and abs(h.t_ms - t_ms) <= slack_ms]
        return min(near, key=lambda h: abs(h.t_ms - t_ms)) if near else None


# ----------------------------------------------------------------------
# Timestamps. "23:05.5" is mm:ss.s; an hour-long recording needs h:mm:ss.s,
# and both are read.
# ----------------------------------------------------------------------

def format_timestamp(t_ms: int) -> str:
    tenths = round(t_ms / 100)
    s, tenth = divmod(tenths, 10)
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    stamp = f"{m}:{sec:02d}.{tenth}"
    return f"{h}:{m:02d}:{sec:02d}.{tenth}" if h else stamp


def parse_timestamp(raw: str) -> int:
    m = _TIME.match(raw.strip())
    if not m:
        raise TruthError(f"not a timestamp: {raw!r}")
    # Trailing groups are the small units, so a two-part stamp is mm:ss and a
    # bare number is seconds.
    h, mins, secs = m.group(1), m.group(2), m.group(3)
    if mins is None:
        h, mins = None, h
    return round((int(h or 0) * 3600 + int(mins or 0) * 60
                  + float(secs)) * 1000)


def _money(v: float | None) -> str:
    """Amounts print trimmed -- "1" and "0.5", not "1.00" -- matching the
    files the original page wrote."""
    return "" if v is None else f"{v:g}"


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------

def parse_text(text: str, video_id: str | None = None) -> TruthFile:
    """Parse a truth file. `video_id` is a fallback for a file with no
    `video` line, e.g. one the user created by hand."""
    out = TruthFile(video_id=video_id or "")
    hand: TruthHand | None = None
    street = "preflop"

    for n, raw in enumerate(text.splitlines(), start=1):
        line, _, comment = raw.partition("#")
        line, comment = line.strip(), comment.strip() or None
        if not line:
            continue
        try:
            if m := _VIDEO.match(line):
                out.video_id = m.group(1).strip()
            elif m := _HAND.match(line):
                hand = TruthHand(*_table(m.group(1)),
                                 t_ms=parse_timestamp(m.group(2)))
                street = "preflop"
                out.hands.append(hand)
            elif hand is None:
                raise TruthError(f"{line.split()[0]!r} before any `hand` line")
            elif m := _BOARD.match(line):
                hand.board = m.group(1).split()
            elif m := _NAME.match(line):
                hand.names[int(m.group(1))] = m.group(2).strip()
            elif m := _UNSURE.match(line):
                hand.unsure.add(int(m.group(1)))
            elif line.lower() in STREETS:
                street = line.lower()
            elif m := _ACTION.match(line):
                kind, amount = m.group(2).lower(), m.group(3)
                if amount is None and kind in NEEDS_AMOUNT:
                    raise TruthError(f"{kind!r} needs an amount")
                hand.actions.append(TruthAction(
                    street=street, seat=int(m.group(1)), kind=kind,
                    amount=float(amount) if amount is not None else None,
                    label=comment))
            else:
                raise TruthError(f"cannot read {line!r}")
        except TruthError as e:
            raise TruthError(f"line {n}: {e}") from None
        except ValueError as e:
            raise TruthError(f"line {n}: {e}") from None
    return out


def parse_file(path: str | Path) -> TruthFile:
    path = Path(path)
    try:
        return parse_text(path.read_text(encoding="utf-8"),
                          video_id=path.stem)
    except TruthError as e:
        raise TruthError(f"{path.name}: {e}") from None


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

def _table(name: str) -> tuple[str, str]:
    """Split a table name into pool and number.

    The last word is the number and everything before it is the pool, so a
    pool whose name is two words still reads. The original treated the whole
    thing as one opaque name; keeping them separate is what lets a label pair
    with a parsed hand, whose TableId has the two apart.
    """
    words = name.split()
    if len(words) < 2:
        raise TruthError(f"table needs a pool and a number: {name!r}")
    return " ".join(words[:-1]), words[-1]


def format_hand(hand: TruthHand) -> str:
    lines = [f"hand {hand.pool} {hand.table_no} "
             f"at {format_timestamp(hand.t_ms)}"]
    if hand.board:
        lines.append(f"  board {' '.join(hand.board)}")
    for street in STREETS:
        acts = [a for a in hand.actions if a.street == street]
        if not acts:
            continue
        lines.append(f"  {street}")
        for a in acts:
            body = f"s{a.seat} {a.kind}"
            if a.amount is not None:
                body += f" {_money(a.amount)}"
            # A correction wins over the comment the line was
            # written with: `name sN` is the authoritative field,
            # so a file must never show a seat's old read beside
            # its corrected name.
            label = hand.names.get(a.seat) or a.label
            pad = " " * ACTION_INDENT
            lines.append(f"{pad}{body.ljust(COMMENT_COL)}# {label}".rstrip()
                         if label else f"{pad}{body}")
    for seat in sorted(hand.names):
        lines.append(f"  name s{seat} {hand.names[seat]}")
    for seat in sorted(hand.unsure):
        lines.append(f"  unsure s{seat}")
    return "\n".join(lines)


def format_file(tf: TruthFile) -> str:
    parts = [HEADER, f"video {tf.video_id}\n"]
    for hand in sorted(tf.hands, key=lambda h: (h.t_ms, h.pool, h.table_no)):
        parts.append(format_hand(hand) + "\n")
    return "\n".join(parts)


def save_hand(path: str | Path, video_id: str, hand: TruthHand,
              slack_ms: int = SLACK_MS) -> Path | None:
    """Merge one checked hand into a truth file. Returns the backup written.

    The existing file is parsed first, so a file this module cannot read
    stops the save instead of being overwritten by it; its bytes are then
    copied to `backups/` before anything is replaced. An entry for the same
    table at roughly the same time is replaced -- re-checking a hand corrects
    it rather than duplicating it -- and anything else is left alone.
    """
    path = Path(path)
    existing = parse_file(path) if path.exists() else TruthFile(video_id)
    existing.video_id = video_id

    backup = _backup(path) if path.exists() else None
    prior = existing.find(hand.pool, hand.table_no, hand.t_ms, slack_ms)
    if prior is not None:
        existing.hands[existing.hands.index(prior)] = hand
    else:
        existing.hands.append(hand)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(format_file(existing), encoding="utf-8")
    os.replace(tmp, path)
    return backup


def delete_hand(path: str | Path, pool: str, table_no: str, t_ms: int,
                slack_ms: int = SLACK_MS) -> Path | None:
    """Drop one checked hand, keeping a backup. Returns the backup, or None
    when there was nothing to drop."""
    path = Path(path)
    if not path.exists():
        return None
    tf = parse_file(path)
    prior = tf.find(pool, table_no, t_ms, slack_ms)
    if prior is None:
        return None
    backup = _backup(path)
    tf.hands.remove(prior)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(format_file(tf), encoding="utf-8")
    os.replace(tmp, path)
    return backup


def _backup(path: Path) -> Path:
    """Copy a truth file's bytes aside, named by the time it was taken.

    Bytes rather than a re-serialization: the point of a backup is to hold
    what was there, including anything this module would not write back.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    folder = path.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{path.stem}.{stamp}{path.suffix}"
    n = 1
    while target.exists():   # two saves inside one second
        target = folder / f"{path.stem}.{stamp}-{n}{path.suffix}"
        n += 1
    target.write_bytes(path.read_bytes())
    return target


# ----------------------------------------------------------------------
# From a parsed hand: what the review form starts out holding
# ----------------------------------------------------------------------

def from_parse(hand: Hand) -> TruthHand:
    """The parse, in truth shape, to prefill the review form.

    Prefilling is what makes the review cheap: the reviewer corrects the
    handful of lines that are wrong instead of retyping the hand. Nothing
    here is a correction -- `names` is left EMPTY on purpose, so a hand saved
    untouched records no name claims, and the read names ride along as the
    `# label` decoration only.
    """
    names = {s.seat: s.name_raw for s in hand.seats if s.name_raw}
    actions = [
        TruthAction(street=a.street, seat=a.seat, kind=a.kind,
                    amount=a.amount, label=names.get(a.seat))
        for a in sorted(hand.actions,
                        key=lambda a: (STREETS.index(a.street), a.seq))
    ]
    return TruthHand(pool=hand.table.pool, table_no=hand.table.table_no,
                     t_ms=hand.t_start_ms or 0, board=list(hand.board),
                     actions=actions)
