"""The ground-truth file format: read, written, and not lost.

The two fixtures at the bottom are the ACTUAL files the original review page
wrote, byte for byte, recovered from the user's machine. They are the only
ground truth the project has, and the whole point of the round-trip test is
that the rebuilt page can still read them and writes the same shape back --
if that stops being true the two hands someone checked by hand stop counting.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import truth
from railbird.model import Action, Hand, Seat, TableId

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _body(text: str) -> str:
    """The data part of a truth file: everything after the comment header."""
    return "\n".join(ln for ln in text.splitlines()
                     if not ln.startswith("#")).strip() + "\n"


# The first of the two recovered files. Keep it exactly as it is.
RECOVERED = """\
# railbird verified hands. Written by the review page; edit by
# hand if you must, but the app rewrites this file on each save.

video 12e9cddcbf559339

hand Purple 10 at 23:05.5
  board Jh 4d Qs
  preflop
    s3 post 0.5             # bluffer111
    s4 post 1               # DOHK1XOT
    s5 fold                 # nncc
    s6 fold                 # KOORA3
    s7 raise 3              # SlyShark_188
    s8 fold                 # pamtru
    s1 raise 11             # AAONETWO
    s2 fold                 # _mastodont_
    s3 fold                 # bluffer111
    s4 fold                 # DOHK1XOT
    s7 call 11              # SlyShark_188
  flop
    s7 check                # SlyShark_188
    s1 bet 8.3              # AAONETWO
    s7 fold                 # SlyShark_188
  name s2 _mastodont_
  name s5 nncc
  name s7 SlyShark_188
"""


def test_recovered_file_round_trips_byte_for_byte():
    """What the old page wrote, this one must write identically.

    Only the header differs, deliberately: the old one promised to rewrite
    the file on every save, which is the behaviour being replaced.
    """
    tf = truth.parse_text(RECOVERED)
    assert tf.video_id == "12e9cddcbf559339"
    assert len(tf.hands) == 1

    h = tf.hands[0]
    assert (h.pool, h.table_no) == ("Purple", "10")
    assert h.t_ms == 1385500                      # 23:05.5
    assert h.board == ["Jh", "4d", "Qs"]
    assert len(h.actions) == 14
    assert [a.street for a in h.actions].count("flop") == 3
    # Only the three the reviewer typed are corrections; the rest are the
    # parse's own reads riding along as comments.
    assert h.names == {2: "_mastodont_", 5: "nncc", 7: "SlyShark_188"}
    assert h.label_for(3) == "bluffer111" and 3 not in h.names

    assert _body(truth.format_file(tf)) == _body(RECOVERED)
    print("recovered file           round-trips byte for byte")


def test_amounts_and_timestamps_keep_their_shape():
    """The format is read by a person, so "1" must not become "1.00"."""
    assert truth.format_timestamp(1385500) == "23:05.5"
    assert truth.format_timestamp(0) == "0:00.0"
    assert truth.format_timestamp(3_725_400) == "1:02:05.4"   # over an hour
    assert truth.parse_timestamp("23:05.5") == 1385500
    assert truth.parse_timestamp("1:02:05.4") == 3_725_400

    hand = truth.TruthHand(pool="Purple", table_no="08", t_ms=1000,
                           actions=[truth.TruthAction("preflop", 3, "post", 0.5),
                                    truth.TruthAction("preflop", 4, "post", 1.0),
                                    truth.TruthAction("flop", 4, "bet", 8.3),
                                    truth.TruthAction("flop", 3, "fold", None)])
    out = truth.format_hand(hand)
    assert "s3 post 0.5" in out and "s4 post 1\n" in out + "\n"
    assert "s4 bet 8.3" in out and out.rstrip().endswith("s3 fold")
    print("amounts, timestamps      trimmed and human")


def test_table_no_stays_a_string():
    """CLAUDE.md: int() makes "08" and "8" the same table, and they are not."""
    tf = truth.parse_text("video v\nhand Purple 08 at 1:00.0\n  preflop\n"
                          "    s1 fold\n")
    assert tf.hands[0].table_no == "08"
    assert tf.find("Purple", "8", 60000) is None
    assert tf.find("Purple", "08", 60000) is not None
    print("table number             stays a string")


def test_match_allows_slack_and_takes_the_nearest():
    """A boundary shift of a frame or two must not orphan a label.

    And where two hands at one table fall inside the slack, the nearer one
    wins -- picking the first in file order would pair a label with whichever
    neighbour happened to be written first.
    """
    tf = truth.TruthFile("v", [
        truth.TruthHand("Purple", "08", 60000),
        truth.TruthHand("Purple", "08", 62000),
    ])
    assert tf.find("Purple", "08", 61400).t_ms == 62000
    assert tf.find("Purple", "08", 60600).t_ms == 60000
    assert tf.find("Purple", "08", 70000) is None        # past the slack
    assert tf.find("Purple", "24", 60000) is None        # other table
    print("match                    4s slack, nearest wins")


def test_unreadable_file_names_its_line():
    for bad in ("video v\n  board Ah\n",            # before any hand
                "video v\nhand Purple 08 at nope\n",
                "video v\nhand Purple 08 at 1:00.0\n  preflop\n    nonsense\n"):
        with pytest.raises(truth.TruthError) as e:
            truth.parse_text(bad)
        assert "line " in str(e.value)
    print("unreadable file          refused with a line number")


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------

def test_save_backs_up_and_merges(tmp_path):
    """Saving one hand keeps the others and keeps the previous bytes.

    This is the behaviour the old page did not have. Its own header said it
    rewrote the file on every save, and with two hand-checked hands in the
    whole project there was nothing to restore from if it wrote the wrong
    thing.
    """
    path = tmp_path / "12e9cddcbf559339.txt"
    path.write_text(RECOVERED)
    before = path.read_bytes()

    second = truth.TruthHand("Purple", "24", 90000,
                             actions=[truth.TruthAction("preflop", 1, "fold")])
    backup = truth.save_hand(path, "12e9cddcbf559339", second)

    assert backup.read_bytes() == before          # byte-for-byte, not re-serialized
    assert backup.parent.name == "backups"
    tf = truth.parse_file(path)
    assert len(tf.hands) == 2
    # The hand that was already there is untouched.
    old = tf.find("Purple", "10", 1385500)
    assert old.names == {2: "_mastodont_", 5: "nncc", 7: "SlyShark_188"}
    assert [h.t_ms for h in tf.hands] == [90000, 1385500]   # ordered by time
    print("save                     backs up, merges, orders")


def test_rechecking_a_hand_replaces_it(tmp_path):
    """A second verdict on one hand corrects it rather than duplicating it,
    and the slack means a re-parse that moved the boundary still lands on the
    same entry."""
    path = tmp_path / "v.txt"
    truth.save_hand(path, "v", truth.TruthHand("Purple", "08", 60000,
                                               names={1: "first"}))
    truth.save_hand(path, "v", truth.TruthHand("Purple", "08", 61500,
                                               names={1: "second"}))
    tf = truth.parse_file(path)
    assert len(tf.hands) == 1
    assert tf.hands[0].names == {1: "second"} and tf.hands[0].t_ms == 61500
    print("re-check                 replaces, does not duplicate")


def test_save_refuses_a_file_it_cannot_read(tmp_path):
    """An unreadable file is someone's hand-editing, not a blank slate."""
    path = tmp_path / "v.txt"
    path.write_text("video v\nhand Purple 08 at WHAT\n")
    with pytest.raises(truth.TruthError):
        truth.save_hand(path, "v", truth.TruthHand("Purple", "24", 1000))
    assert "WHAT" in path.read_text()             # still there
    print("save                     refuses over an unreadable file")


def test_delete_keeps_a_backup(tmp_path):
    path = tmp_path / "v.txt"
    truth.save_hand(path, "v", truth.TruthHand("Purple", "08", 60000))
    truth.save_hand(path, "v", truth.TruthHand("Purple", "24", 90000))
    assert truth.delete_hand(path, "Purple", "08", 60000) is not None
    assert [h.table_no for h in truth.parse_file(path).hands] == ["24"]
    assert truth.delete_hand(path, "Purple", "08", 60000) is None
    print("delete                   keeps a backup, idempotent")


# ----------------------------------------------------------------------
# Prefill
# ----------------------------------------------------------------------

def test_prefill_claims_no_names():
    """The form starts from the parse, but the parse is not ground truth.

    A hand saved without touching anything must record ZERO name
    corrections, or every OCR read would be laundered into truth by a
    reviewer clicking save -- which would make the file worthless for
    measuring the OCR.
    """
    hand = Hand(hand_id="h", video_id="v", table_session_id="s", table=TABLE,
                frame_start=0, frame_end=9, t_start_ms=1385500,
                max_seats=9, hero_seat=1, board=["Jh", "4d", "Qs"],
                seats=[Seat(seat=3, name_raw="bluffer111", name_confidence=0.9),
                       Seat(seat=7, name_raw="SlyShark_1BB", name_confidence=0.4)],
                actions=[Action("preflop", 0, 3, "post", 0.5),
                         Action("flop", 1, 7, "check")])
    t = truth.from_parse(hand)
    assert t.names == {}
    assert (t.pool, t.table_no, t.t_ms) == ("Purple", "08", 1385500)
    assert t.board == ["Jh", "4d", "Qs"]
    # The reads ride along as decoration, so the file stays readable.
    assert [a.label for a in t.actions] == ["bluffer111", "SlyShark_1BB"]
    assert t.label_for(7) == "SlyShark_1BB"
    print("prefill                  carries reads, claims nothing")
