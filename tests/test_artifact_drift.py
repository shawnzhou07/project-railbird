"""An artifact must outlive the build that wrote it.

The JSONL is canonical and the database is derived from it (CLAUDE.md), which
only means anything if a reader can still read an artifact written by a
different parser. It could not: the parsed corpus carries
`SeatCommitment.basis`, `Commitments.basis`, `Hand.ingest_version` and
`Hand.build_version`, and `cls(**d)` raised TypeError on the first line of the
first file -- so loading, rebuilding and every measurement failed on a field
nothing in this build reads.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import model as m
from railbird.export import read_hands, write_hands
from railbird.model import Hand, Seat, SeatCommitment, Commitments, TableId

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand():
    return Hand(hand_id="h1", video_id="v", table_session_id="s", table=TABLE,
                frame_start=0, frame_end=9, max_seats=9,
                seats=[Seat(seat=0, dealt_in=True)],
                commitments=Commitments(
                    seats=[SeatCommitment(seat=0, amount=3.0)], trusted=True))


def test_a_field_this_build_does_not_know_is_dropped_rather_than_fatal(tmp_path):
    """The exact drift found in the corpus, reproduced field for field."""
    d = _hand().to_dict()
    d["ingest_version"] = "zfxd8t"
    d["build_version"] = "7"
    d["commitments"]["basis"] = "stack"
    d["commitments"]["seats"][0]["basis"] = "felt"
    path = tmp_path / "drifted.jsonl"
    path.write_text(json.dumps(d) + "\n", encoding="utf-8")

    m.UNKNOWN_FIELDS.clear()
    hand = next(read_hands(path))
    assert hand.hand_id == "h1"
    assert hand.commitments.seats[0].amount == 3.0
    # Ignored, and visibly so: a reader can say what it threw away.
    assert m.UNKNOWN_FIELDS == {
        "Hand.ingest_version": 1, "Hand.build_version": 1,
        "Commitments.basis": 1, "SeatCommitment.basis": 1}


def test_a_field_this_build_EXPECTS_and_the_artifact_lacks_still_raises(tmp_path):
    """The opposite direction is not symmetrical and must not be patched.

    An unknown field is a value nothing here can consume; a MISSING required
    one is a record that cannot answer a question this code asks of it, and
    filling it in with a default would invent the answer.
    """
    d = _hand().to_dict()
    del d["hand_id"]
    path = tmp_path / "short.jsonl"
    path.write_text(json.dumps(d) + "\n", encoding="utf-8")
    with pytest.raises(TypeError):
        next(read_hands(path))


def test_a_round_trip_through_the_artifact_adds_nothing(tmp_path):
    path = tmp_path / "clean.jsonl"
    m.UNKNOWN_FIELDS.clear()
    write_hands(path, [_hand()])
    assert next(read_hands(path)).hand_id == "h1"
    assert m.UNKNOWN_FIELDS == {}
