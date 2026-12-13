"""Replaying a parse's per-frame notes, and surviving the schema moving.

No video and no pixels. The fixtures are written the way a parse writes them
-- `asdict(FrameState)`, one per line, gzipped -- and then aged: a field the
dataclasses have since dropped, and a field they have since gained.
"""
import gzip
import json
from dataclasses import asdict

import pytest

from railbird.frame import FrameState, SeatState, TableState
from railbird.model import TableId
from railbird.replay import Report, iter_states, load, notes_path
from railbird.tracker import build_hands, table_sessions

T = TableId(game="NLHA", pool="Purple", table_no="17", sb=0.25, bb=0.5,
            ante=0.1)
FLOP = ["Ah", "7c", "2d"]


def _state(index, *, board, lit, dealer, pot):
    seats = [SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                       stack=100.0, stack_text="100", has_cards=i < lit)
             for i in range(9)]
    table = TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                       title_text="t", table=T, max_seats=9, layout="nine",
                       seats=seats, board=list(board), pot=pot,
                       dealer_seat=dealer)
    return FrameState(frame_index=index, width=2346, height=1736,
                      tables=[table], t_ms=index * 125)


def _write(path, states, *, age=None, gzipped=True):
    rows = [asdict(s) for s in states]
    if age:
        age(rows)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    opener = gzip.open if gzipped else open
    with opener(path, "wt", encoding="utf-8") as fh:
        fh.write(text)


def _a_hand():
    rows = [_state(i, board=[], lit=2, dealer=1, pot=3.3) for i in range(20)]
    rows += [_state(20 + i, board=[], lit=9, dealer=1, pot=3.3)
             for i in range(60)]
    rows += [_state(80 + i, board=FLOP, lit=5, dealer=1, pot=9.0)
             for i in range(60)]
    return rows


def test_a_recording_is_replayable_without_its_video(tmp_path):
    """The point of the whole module: the tracker runs off the notes, so a
    boundary change is re-measurable on all ten recordings instead of only on
    whichever one gets re-extracted from 60 GB of video."""
    p = tmp_path / "vid.notes.jsonl.gz"
    _write(p, _a_hand())
    states, rep = load(p)
    assert rep.frames == 140 and rep.tables == 140 and rep.seats == 140 * 9
    assert not rep.dropped, rep.dropped

    hands = []
    for s in table_sessions(states, "vid", fps=8.0):
        hands.extend(build_hands(s, fps=8.0))
    assert hands, "replayed states produced no hands"
    assert hands[-1].board == FLOP


def test_a_field_the_dataclasses_have_since_dropped_is_reported(tmp_path):
    """`FrameState.from_dict` passes every key into `SeatState(**s)`, so one
    field removed since the file was written raises TypeError on line 1.
    Dropping it is right; dropping it SILENTLY is not, because the same code
    path would hide a field the tracker reads going missing."""
    def age(rows):
        for r in rows:
            for t in r["tables"]:
                t["felt_hash"] = "deadbeef"
                for s in t["seats"]:
                    s["avatar_hash"] = "cafe"

    p = tmp_path / "old.notes.jsonl.gz"
    _write(p, _a_hand(), age=age)
    states, rep = load(p)
    assert len(states) == 140
    assert rep.dropped["table.felt_hash"] == 140
    assert rep.dropped["seat.avatar_hash"] == 140 * 9
    assert "felt_hash" in rep.summary() and "avatar_hash" in rep.summary()


def test_a_field_the_tracker_reads_going_missing_is_an_error(tmp_path):
    """The opposite drift, and the dangerous one. An absent `has_cards` reads
    as a seat nobody is sitting at, and `hand_boundaries` takes a zero lit
    count as positive evidence that a hand ended -- so the hand count would
    move and nothing would say why."""
    def age(rows):
        for r in rows:
            for t in r["tables"]:
                for s in t["seats"]:
                    del s["has_cards"]

    p = tmp_path / "broken.notes.jsonl.gz"
    _write(p, _a_hand(), age=age)
    with pytest.raises(ValueError, match="has_cards"):
        load(p)


def test_a_table_record_missing_the_board_is_an_error(tmp_path):
    def age(rows):
        for r in rows:
            for t in r["tables"]:
                del t["board"]

    p = tmp_path / "noboard.notes.jsonl.gz"
    _write(p, _a_hand(), age=age)
    with pytest.raises(ValueError, match="board"):
        load(p)


def test_gzip_is_decided_by_content_not_by_the_name(tmp_path):
    """A file that was gunzipped by hand, or one named .gz that is not, both
    turn up on a machine where someone has been poking at the artifacts."""
    plain = tmp_path / "vid.notes.jsonl.gz"
    _write(plain, _a_hand()[:3], gzipped=False)
    assert len(load(plain)[0]) == 3

    zipped = tmp_path / "vid.notes.jsonl"
    _write(zipped, _a_hand()[:3], gzipped=True)
    assert len(load(zipped)[0]) == 3


def test_a_truncated_line_says_where(tmp_path):
    p = tmp_path / "cut.notes.jsonl"
    _write(p, _a_hand()[:3], gzipped=False)
    with open(p, "a") as fh:
        fh.write('{"frame_index": 3, "width"\n')
    with pytest.raises(ValueError, match=r"cut.notes.jsonl:4"):
        load(p)


def test_it_streams(tmp_path):
    """A long recording is tens of thousands of states; the caller decides
    whether to hold them."""
    p = tmp_path / "vid.notes.jsonl.gz"
    _write(p, _a_hand())
    rep = Report(path=str(p))
    it = iter_states(p, rep)
    next(it)
    assert rep.frames == 1


def test_the_notes_sit_beside_the_artifact(tmp_path):
    assert notes_path("out/f8f9af35.jsonl").name == "f8f9af35.notes.jsonl.gz"
    assert notes_path("out/f8f9af35.notes.jsonl.gz").name \
        == "f8f9af35.notes.jsonl.gz"


def test_a_title_the_old_parser_refused_is_read_again_from_the_notes(tmp_path):
    """The reason the notes keep the title TEXT and not only the verdict.

    The parser that wrote these frames refused any title without its "[N]"
    group, so 26% of one recording's window reads were stored with no TableId
    at all -- each one dropping its window out of its table session, and a
    table absent for three seconds starting a new one. The text beside the
    verdict is what makes that fixable without the video: the replay asks the
    current parser again, and only where the stored answer was None.
    """
    rows = _a_hand()

    def age(raw):
        for r in raw:
            for t in r["tables"]:
                t["title_text"] = "NLHA Red 12 - $0.10 / $0.25 "
                t["table"] = None          # what the old regex recorded

    p = tmp_path / "vid.notes.jsonl.gz"
    _write(p, rows, age=age)
    states, rep = load(p)

    assert rep.retitled == len(rows), "every refused title re-read"
    assert "re-read" in rep.summary()
    table = states[0].tables[0].table
    assert table is not None
    assert (table.pool, table.table_no, table.bb) == ("Red", "12", 0.25)

    # And the hands come back, in ONE session rather than none.
    hands = []
    sessions = table_sessions(states, "vid", fps=8.0)
    assert len(sessions) == 1
    for s in sessions:
        hands.extend(build_hands(s, fps=8.0))
    assert hands


def test_a_read_that_already_has_a_table_is_never_overruled(tmp_path):
    """Extending the record, not rewriting it.

    A stored TableId is what the parse SAW. Re-reading the text over the top
    of it would make a replay disagree with the artifact it came from for
    reasons nothing records, so the re-read fires only where the stored answer
    was "no table at all".
    """
    rows = _a_hand()

    def age(raw):
        for r in raw:
            for t in r["tables"]:
                t["title_text"] = "NLHA Red 99 - $0.10 / $0.25 [8]"

    p = tmp_path / "vid.notes.jsonl.gz"
    _write(p, rows, age=age)
    states, rep = load(p)
    assert rep.retitled == 0
    assert states[0].tables[0].table.table_no == "17"
