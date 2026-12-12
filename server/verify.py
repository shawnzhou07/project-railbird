"""Manual hand review: the API behind "check these hands by hand".

A parse that nothing checks is a parse nobody can measure. This is the one
place in the app where a person tells it what a hand ACTUALLY was, and what
they type lands in `truth/<video_id>.txt` -- the format in railbird/truth.py,
readable in a text editor, and the only thing in the project that is not
derived from the CV.

Three things shape the endpoints.

A review has to be cheap or it does not happen, so the form arrives PREFILLED
from the parse. The reviewer corrects the handful of lines that are wrong
instead of retyping a nine-handed hand. Nothing prefilled counts as a
correction until it is saved.

A hand is addressed by `hand_id` here, because that is what the browser has
and what the artifact is keyed on -- but what gets WRITTEN is the table and
the timestamp. hand_id digests frame_start and changes whenever boundary work
moves a deal; see the note in railbird/truth.py.

Saving must not be able to lose anything. These hands are the only ground
truth there is, and they were written by hand. Every save keeps a backup and
replaces the file atomically; see truth.save_hand.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Body, HTTPException

from railbird import truth
from railbird.export import read_hands
from railbird.render import render

def _truth_path(paths, video_id: str) -> Path:
    """Named by the video id, which -- unlike a hand id -- never changes."""
    safe = Path(video_id).name
    if not safe or safe != video_id or "/" in video_id:
        raise HTTPException(400, "invalid video id")
    return paths.truth / f"{safe}.txt"


def _read_truth(paths, video_id: str) -> truth.TruthFile:
    path = _truth_path(paths, video_id)
    if not path.exists():
        return truth.TruthFile(video_id=video_id)
    try:
        return truth.parse_file(path)
    except truth.TruthError as e:
        # A file the person edited by hand into something unreadable. Say so
        # rather than show an empty review queue, which would read as "you
        # have checked nothing" and invite a save that overwrites it.
        raise HTTPException(409, str(e)) from None


def _artifact(paths, video_id: str) -> Path:
    path = (paths.out / f"{Path(video_id).name}.jsonl").resolve()
    if not path.is_relative_to(paths.out.resolve()):
        raise HTTPException(400, "invalid video id")
    if not path.exists():
        raise HTTPException(404, f"artifact missing: {path.name}")
    return path


def _find(paths, video_id: str, hand_id: str):
    for h in read_hands(_artifact(paths, video_id)):
        if h.hand_id == hand_id:
            return h
    raise HTTPException(404, "hand not in artifact")


def _hand_view(hand) -> dict:
    """One hand, as the review form needs it.

    `seats` carries the name the OCR read with its confidence, because that
    is the field most worth correcting and the confidence says which ones to
    look at first.
    """
    return {
        "hand_id": hand.hand_id,
        "pool": hand.table.pool,
        "table_no": hand.table.table_no,
        "t_start_ms": hand.t_start_ms,
        "validity": hand.validity,
        "confidence": hand.confidence,
        "board": list(hand.board),
        "pot": hand.pot,
        "hero_seat": hand.hero_seat,
        "button_seat": hand.button_seat,
        "text": render(hand),
        "seats": [{"seat": s.seat, "name": s.name_raw,
                   "name_confidence": s.name_confidence,
                   "stack": s.stack, "is_hero": s.is_hero,
                   "is_dealer": s.is_dealer}
                  for s in sorted(hand.seats, key=lambda s: s.seat)],
    }


def _truth_view(t: truth.TruthHand) -> dict:
    return {
        "pool": t.pool, "table_no": t.table_no, "t_ms": t.t_ms,
        "board": list(t.board),
        "actions": [{"street": a.street, "seat": a.seat, "kind": a.kind,
                     "amount": a.amount, "label": a.label}
                    for a in t.actions],
        "names": {str(k): v for k, v in sorted(t.names.items())},
        "unsure": sorted(t.unsure),
    }


def _from_body(body: dict, fallback: truth.TruthHand) -> truth.TruthHand:
    """Build the record to save from what the browser posted.

    Table and timestamp come from the PARSE, never from the body: they are
    the key, and a client that got them wrong would file the label against
    the wrong hand -- silently, since nothing downstream can tell.
    """
    board = body.get("board") or []
    if isinstance(board, str):
        board = board.split()
    actions = []
    for i, a in enumerate(body.get("actions") or []):
        try:
            street = str(a["street"])
            if street not in truth.STREETS:
                raise HTTPException(400, f"action {i}: unknown street "
                                         f"{street!r}")
            amount = a.get("amount")
            actions.append(truth.TruthAction(
                street=street, seat=int(a["seat"]),
                kind=str(a["kind"]).strip(),
                amount=None if amount in (None, "") else float(amount),
                label=(a.get("label") or None)))
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(400, f"action {i}: {e}") from None
    names = {}
    for seat, name in (body.get("names") or {}).items():
        name = (name or "").strip()
        if not name:
            continue              # cleared field: not a claim, so not written
        try:
            names[int(seat)] = name
        except (TypeError, ValueError):
            raise HTTPException(400, f"bad seat {seat!r}") from None
    unsure = set()
    for seat in body.get("unsure") or []:
        try:
            unsure.add(int(seat))
        except (TypeError, ValueError):
            raise HTTPException(400, f"bad seat {seat!r}") from None
    # A seat cannot be both named and unreadable. The name wins: typing one is
    # a deliberate act and leaving a checkbox on is not.
    unsure -= set(names)
    return truth.TruthHand(pool=fallback.pool, table_no=fallback.table_no,
                           t_ms=fallback.t_ms, board=[str(c) for c in board],
                           actions=actions, names=names, unsure=unsure)


def build(paths, session_lookup):
    """Return a router bound to this app's data directory.

    `paths` and the session lookup are injected rather than imported so this
    module stays testable against a temp directory -- the review page is the
    one surface here that WRITES user data, so it needs tests that cannot
    reach the real corpus.
    """
    r = APIRouter()

    @r.get("/api/verify/{video_id}")
    def queue(video_id: str):
        """Every hand in the recording, flagged with whether it is checked.

        Ordered as the session page orders them, by position in the
        recording. Flagged hands are included: an invalid hand is often
        exactly the one worth looking at, and checking it by hand is how a
        wrong flag gets caught.
        """
        session = session_lookup(video_id)
        if session is None:
            raise HTTPException(404, "no such session")
        tf = _read_truth(paths, video_id)
        hands = []
        for h in read_hands(_artifact(paths, video_id)):
            checked = tf.find(h.table.pool, h.table.table_no,
                              h.t_start_ms or 0)
            hands.append({
                "hand_id": h.hand_id,
                "pool": h.table.pool,
                "table_no": h.table.table_no,
                "t_start_ms": h.t_start_ms,
                "frame_start": h.frame_start,
                "validity": h.validity,
                "board": " ".join(h.board),
                "n_seats": len(h.seats),
                "checked": checked is not None,
                "corrections": 0 if checked is None else len(checked.names),
                "unsure": 0 if checked is None else len(checked.unsure),
            })
        # A label whose hand the current parse no longer produces. Shown
        # rather than dropped: it means a boundary moved under the ground
        # truth, which is a thing to know about, not to hide.
        paired = {(h["pool"], h["table_no"], h["t_start_ms"] or 0)
                  for h in hands if h["checked"]}
        orphans = [_truth_view(t) for t in tf.hands
                   if not any(t.pool == p and t.table_no == n
                              and abs(t.t_ms - ms) <= truth.SLACK_MS
                              for p, n, ms in paired)]
        return {"session": session, "hands": hands,
                "checked": sum(1 for h in hands if h["checked"]),
                "orphans": orphans,
                "truth_file": str(_truth_path(paths, video_id))}

    @r.get("/api/verify/{video_id}/{hand_id}")
    def one(video_id: str, hand_id: str):
        """One hand to check: the parse, and the form prefilled from it.

        `truth` is what was saved before, when it was; `prefill` is always
        the parse. The browser shows the saved version when there is one so a
        correction is not silently re-asked, and offers the prefill to start
        over from.
        """
        hand = _find(paths, video_id, hand_id)
        tf = _read_truth(paths, video_id)
        saved = tf.find(hand.table.pool, hand.table.table_no,
                        hand.t_start_ms or 0)
        return {"video_id": video_id, "hand": _hand_view(hand),
                "prefill": _truth_view(truth.from_parse(hand)),
                "truth": None if saved is None else _truth_view(saved)}

    @r.post("/api/verify/{video_id}/{hand_id}")
    def save(video_id: str, hand_id: str, body: dict = Body(...)):
        hand = _find(paths, video_id, hand_id)
        record = _from_body(body, truth.from_parse(hand))
        path = _truth_path(paths, video_id)
        _read_truth(paths, video_id)      # refuse to write over an unreadable file
        backup = truth.save_hand(path, video_id, record)
        return {"ok": True, "truth_file": str(path),
                "backup": None if backup is None else str(backup),
                "truth": _truth_view(record)}

    @r.delete("/api/verify/{video_id}/{hand_id}")
    def unsave(video_id: str, hand_id: str):
        """Drop one hand's label. Keeps a backup, like every other write."""
        hand = _find(paths, video_id, hand_id)
        backup = truth.delete_hand(_truth_path(paths, video_id),
                                   hand.table.pool, hand.table.table_no,
                                   hand.t_start_ms or 0)
        if backup is None:
            raise HTTPException(404, "that hand was not checked")
        return {"ok": True, "backup": str(backup)}

    @r.get("/api/verify/{video_id}/file/raw")
    def raw(video_id: str):
        """The truth file as text. The format is meant to be read, and seeing
        it is how you trust that the page wrote what you typed."""
        path = _truth_path(paths, video_id)
        return {"path": str(path),
                "text": path.read_text(encoding="utf-8")
                        if path.exists() else ""}

    return r
