"""A parse's notes are enough to rebuild its hands, with no video.

The point of writing them is not tidiness: frame reading is nearly the whole
cost of a parse, five of the fifteen recordings in the data directory died
mid-parse and kept nothing at all, and the ten that succeeded could only be
re-measured by decoding 60 GB of video again. These tests pin the two
properties that buy all of that back -- the frames are on disk as they are
read, and the tracker over them produces the same hands as the tracker over
the states in memory.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import replay
from railbird.frame import FrameState, SeatState, TableState
from railbird.model import TableId
from railbird.pipeline import rebuild
from railbird.tracker import track

T = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]


def _seat(i, name, stack, *, lit=True, dealer=False):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=name, name_text=name,
                     stack=stack, stack_text=f"{stack} BB", is_hero=False,
                     is_dealer=dealer, action=None, has_cards=lit)


def _states():
    """One table, a hand that reaches a flop and ends."""
    rows = []
    for f in range(1, 31):
        board = FLOP if f > 15 else []
        seats = [_seat(1, "alice", 100.0, dealer=True),
                 _seat(2, "bob", 98.0),
                 _seat(3, "carol", 97.0, lit=f < 20)]
        rows.append(FrameState(
            frame_index=f, t_ms=f * 125, width=1436, height=1052,
            tables=[TableState(slot=0, bbox=(0, 0, 700, 500), clipped=(),
                               title_text="", table=T, max_seats=9,
                               layout="", seats=seats, board=list(board),
                               pot=4.5, dealer_seat=1)]))
    return rows


def test_the_notes_rebuild_the_hands_the_frames_produced(tmp_path):
    """The whole claim, in one assertion: everything after the frame is a
    pure function of the FrameStates, so a rebuild is not an approximation
    of a parse -- it is the same computation with the pixels already read."""
    states = _states()
    notes = tmp_path / "v1.notes.jsonl.gz"
    assert replay.write_states(notes, states) == len(states)

    _, direct = track(states, "v1", fps=8.0)
    result, report = rebuild(notes, out=tmp_path / "v1.jsonl",
                             fps=8.0, link_players=False)

    assert report.frames == len(states)
    assert result.frames_read == len(states)
    assert [h.hand_id for h in result.hands] == [h.hand_id for h in direct]
    assert [h.board for h in result.hands] == [h.board for h in direct]
    assert (tmp_path / "v1.jsonl").exists()


def test_the_frames_are_on_disk_before_the_parse_finishes(tmp_path):
    """A parse interrupted at 90% used to keep nothing. The writer flushes
    per frame so that what was read survives the process that read it."""
    notes = tmp_path / "v1.notes.jsonl.gz"
    states = _states()
    with replay.Writer(notes) as w:
        for state in states[:5]:
            w.write(state)
        # Mid-write, as a crashed parse would leave it: the gzip stream has
        # no trailer, so a plain reader raises on the tail instead of
        # returning what is there.
        readable, report = replay.load(notes)
        assert len(readable) == 5
        assert report.truncated, "a cut-off file must say so, not look complete"


def test_a_notes_file_with_no_states_is_an_error_not_an_empty_parse(tmp_path):
    """Zero hands from an empty file would look like a recording with no
    poker in it, which is a different claim."""
    notes = tmp_path / "v1.notes.jsonl.gz"
    replay.write_states(notes, [])
    try:
        rebuild(notes)
    except ValueError as exc:
        assert "nothing to rebuild" in str(exc)
    else:
        raise AssertionError("an empty notes file must not rebuild silently")
