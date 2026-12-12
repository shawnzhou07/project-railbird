"""Score a parse against the hands a person checked by eye.

`truth.py` is the format and the writer: it reads and writes what the review
page saves. This is the other half -- it takes those records and the artifact
and says where the parse agrees with them.

It is the only measurement in this project that is not the parser marking its
own homework. Every other number -- hands reconciled, replays that close,
commitments that balance against a caption -- is self-consistency, and a
reading can be perfectly self-consistent and wrong. A person who watched the
recording is the one witness that is independent of the pixels.

THREE VERDICTS, NOT TWO
-----------------------
The badge channel is a LOWER BOUND, not a transcript: a chip label is legible
on about 13% of lit seat-frames (see `actions.py`), so a parse that misses an
action is the ordinary case, and it is NOT the same fault as a parse that
reports the wrong one. Scored together, every real error would be buried
under the misses. So each line of truth lands as one of

    agreed      the parse says the same thing
    missing     the parse says nothing here -- not witnessed
    WRONG       the parse says something else, or reports an action the hand
                did not contain

and the report keeps the three apart. Only WRONG is a defect in the reading.
`missing` is the sampling limit, which is already measured elsewhere and is
not what ground truth is for.

HOW ACTIONS ARE PAIRED, and why not by position
-----------------------------------------------
Per SEAT, and in order within that seat -- never by position in the street.
Two actions inside one sampling interval are seen as a single state change
and the order of simultaneous changes across seats is not observed at all
(`actions.py`, first paragraph). Holding the parse to the truth's ordering
would therefore report an ordering fault the record never claimed. What the
parse IS held to is the kind and the amount, which it does claim.

WHAT IS NOT COMPARED
--------------------
Anything derived: no stats, no positions, no commitments, no pot shape. Those
are functions of the board, the actions and the names, so scoring them here
would report one underlying fault twice and make the error count meaningless.
Get these three right and everything downstream is checkable by its own
arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import truth as T
from .model import Hand

AGREED, MISSING, WRONG = "agreed", "missing", "WRONG"

# A person reading a screen does not produce OCR noise, so the only tolerance
# needed on an amount is for float formatting.
CENT = 0.005


@dataclass
class Finding:
    verdict: str
    field: str
    expected: str
    got: str

    def line(self) -> str:
        if self.verdict == AGREED:
            return f"  ok      {self.field}: {self.expected}"
        if self.verdict == MISSING:
            return f"  --      {self.field}: {self.expected}  (not witnessed)"
        return f"  WRONG   {self.field}: want {self.expected}, got {self.got}"


def pair(tf: T.TruthFile, hands: list[Hand],
         slack_ms: int = T.SLACK_MS) -> list[tuple[T.TruthHand, Hand | None]]:
    """Each checked hand beside the parsed hand it describes, or None.

    The lookup runs from the label to the parse via `TruthFile.find`, which
    is the same key and the same slack the writer uses, so a label can never
    be scored against a hand the writer would not have overwritten.

    A label with no parsed hand is kept in the list with None rather than
    dropped. It is a real result: either the re-parse moved the boundary
    further than the slack allows, or it stopped producing that hand at all,
    and silently reporting one fewer hand would hide both.
    """
    out = []
    for th in tf.hands:
        found = None
        for h in hands:
            if h.table is None or h.t_start_ms is None:
                continue
            if (h.table.pool, h.table.table_no) != (th.pool, th.table_no):
                continue
            cand = T.TruthFile(tf.video_id, [th]).find(
                h.table.pool, h.table.table_no, h.t_start_ms, slack_ms)
            if cand is None:
                continue
            if found is None or (abs(th.t_ms - h.t_start_ms)
                                 < abs(th.t_ms - found.t_start_ms)):
                found = h
        out.append((th, found))
    return out


def compare(th: T.TruthHand, hand: Hand) -> list[Finding]:
    """Score one parsed hand against its label."""
    out: list[Finding] = []
    out.extend(_board(th, hand))
    out.extend(_names(th, hand))
    for street in T.STREETS:
        want = [a for a in th.actions if a.street == street]
        got = [a for a in (hand.actions or []) if a.street == street]
        out.extend(_street(street, want, got, th.unsure))
    return out


def _board(th: T.TruthHand, hand: Hand) -> list[Finding]:
    """The board is compared as a PREFIX of what the parse read.

    A label written while watching the turn records three cards; the parse
    may legitimately have five. Longer is not a disagreement -- a different
    card at a shared position is.
    """
    if not th.board:
        return []
    want, got = list(th.board), list(hand.board or [])
    if not got:
        return [Finding(MISSING, "board", " ".join(want), "-")]
    if got[:len(want)] != want:
        return [Finding(WRONG, "board", " ".join(want), " ".join(got))]
    return [Finding(AGREED, "board", " ".join(want), " ".join(got))]


def _names(th: T.TruthHand, hand: Hand) -> list[Finding]:
    """Only seats the reviewer actually typed a name for.

    `TruthHand.names` is the authoritative half; the `# name` comments on
    action lines are decoration the writer round-trips, and a reviewer who
    did not correct a seat has not endorsed what the parse read there. Using
    the comments would turn the parse's own output into its own ground truth.

    A typed name is scored even for a seat also marked `unsure`: the
    checkbox says "I could not read this seat", and typing a name anyway
    overrides it. If this is ever extended to check the parse against the
    `# label` decoration, that extension MUST skip `th.unsure`, or a seat
    the reviewer explicitly could not read scores WRONG against the parse.
    """
    out = []
    for seat, name in sorted(th.names.items()):
        got = next((s.name_raw for s in hand.seats if s.seat == seat), None)
        if not got:
            out.append(Finding(MISSING, f"name s{seat}", name, "-"))
        elif got != name:
            out.append(Finding(WRONG, f"name s{seat}", name, got))
        else:
            out.append(Finding(AGREED, f"name s{seat}", name, got))
    return out


def _street(street: str, want: list[T.TruthAction], got,
            unsure: set[int] | None = None) -> list[Finding]:
    """A seat written `unsure` is skipped, not scored.

    `unsure sN` says the reviewer could not make that seat out. Scoring it
    would read silence in the truth as a denial, so the parse's actions for
    that seat would come back WRONG against a label that claims nothing --
    exactly inverting what the field is for.
    """
    out: list[Finding] = []
    skip = unsure or set()
    for seat in sorted({a.seat for a in want} | {a.seat for a in got}):
        if seat in skip:
            continue
        mine = [a for a in want if a.seat == seat]
        theirs = [a for a in got if a.seat == seat]
        for i in range(max(len(mine), len(theirs))):
            w = mine[i] if i < len(mine) else None
            g = theirs[i] if i < len(theirs) else None
            field = f"{street} s{seat}"
            if w is None:
                out.append(Finding(WRONG, field, "-", _act(g.kind, g.amount)))
            elif g is None:
                out.append(Finding(MISSING, field, _act(w.kind, w.amount), "-"))
            elif g.kind != w.kind or not _same(g.amount, w.amount):
                out.append(Finding(WRONG, field, _act(w.kind, w.amount),
                                   _act(g.kind, g.amount)))
            else:
                out.append(Finding(AGREED, field, _act(w.kind, w.amount),
                                   _act(g.kind, g.amount)))
    return out


def _act(kind: str, amount: float | None) -> str:
    return kind if amount is None else f"{kind} {amount:g}"


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < CENT


def report(tf: T.TruthFile, hands: list[Hand], *, verbose: bool = False
           ) -> tuple[str, int]:
    """The whole scoring, as text, and the number of WRONG findings.

    The count returned is WRONG alone, so a caller can exit non-zero on a
    real disagreement without a sampling miss failing the run.
    """
    lines: list[str] = []
    tally = {AGREED: 0, MISSING: 0, WRONG: 0}
    unmatched = 0

    for th, hand in pair(tf, hands):
        if hand is None:
            unmatched += 1
            lines.append(f"{th.pool} {th.table_no} at "
                         f"{T.format_timestamp(th.t_ms)}: NO PARSED HAND "
                         f"within {T.SLACK_MS / 1000:g}s")
            continue
        found = compare(th, hand)
        for f in found:
            tally[f.verdict] += 1
        bad = [f for f in found if f.verdict != AGREED]
        head = (f"{th.pool} {th.table_no} at {T.format_timestamp(th.t_ms)}"
                f"  [{hand.hand_id}]")
        lines.append(head)
        for f in (found if verbose else bad):
            lines.append(f.line())
        if not bad:
            lines.append("  everything checked agrees")

    lines.append("")
    lines.append(f"{len(tf.hands)} checked hand(s), {unmatched} with no "
                 f"parsed hand")
    lines.append(f"  agreed  {tally[AGREED]}")
    lines.append(f"  missing {tally[MISSING]}   (the parse said nothing -- "
                 f"the badge channel is a lower bound, not a defect)")
    lines.append(f"  WRONG   {tally[WRONG]}   (the parse said something else)")
    return "\n".join(lines), tally[WRONG]
