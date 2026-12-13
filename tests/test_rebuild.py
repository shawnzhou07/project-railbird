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
from types import SimpleNamespace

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
    for f in range(30):          # 0-based, as read_states numbers them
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


# ------------------------------------------------- what the artifact keeps
#
# Everything the newest stats read is computed inside `track`, which both
# `parse` and `rebuild` call -- but it only reaches a stat if it survives the
# round trip through the JSONL, and `Hand.from_dict` now DROPS fields it does
# not recognise. That tolerance is what let the corpus load at all, and it is
# also exactly how a nested field could start vanishing without a word. So
# the things a re-parse is being run FOR get a test of their own.

def test_the_artifact_keeps_everything_the_new_stats_read():
    from railbird.model import (Commitments, Hand, PotResult, SeatCommitment,
                                SeatNet, Step)

    h = Hand(hand_id="h", video_id="v", table_session_id="s", table=T,
             frame_start=0, frame_end=9, hero_seat=3)
    h.commitments = Commitments(
        trusted=True, raises=2, aggressor_seat=1,
        seats=[SeatCommitment(seat=1, amount=9.0, rung=2, settled_frame=7,
                              steps=[Step(frame=3, amount=3.0),
                                     Step(frame=7, amount=9.0)])])
    h.street_commitments = [Commitments(
        trusted=True, seats=[SeatCommitment(seat=1, amount=4.0)])]
    h.pot_result = PotResult(trusted=True, nets=[SeatNet(seat=1, net=12.5)])

    back = Hand.from_dict(h.to_dict())

    assert back.hero_seat == 3
    # The trajectory: the levels a seat passed through and when. This is what
    # names every rung's raiser instead of only the top one, and it is the
    # whole reason a re-parse is worth running.
    steps = back.commitments.seats[0].steps
    assert [(s.frame, s.amount) for s in steps] == [(3, 3.0), (7, 9.0)]
    assert back.commitments.raises == 2
    assert back.commitments.aggressor_seat == 1
    # The money on the later streets, which the postflop battery reads.
    assert back.street_commitments[0].seats[0].amount == 4.0
    # And who won, which every rate in the money family reads.
    assert back.pot_result.trusted is True
    assert back.pot_result.nets[0].net == 12.5
    # And where the hand sat in its table session. The order was implicit in
    # the file and in t_start_ms; it has to survive the round trip, because
    # the payout of a hand is read off the NEXT one's stacks.
    h.hand_no = 14
    assert Hand.from_dict(h.to_dict()).hand_no == 14


# ------------------------------------------------------------- resuming

def test_a_resumed_parse_reads_only_the_frames_it_has_not_got(tmp_path,
                                                              monkeypatch):
    """The saving is the whole point: a parse that died at frame 20 of 30
    must open the video at 20, not at 0."""
    from railbird import pipeline

    states = _states()
    out = tmp_path / "v1.jsonl"
    notes = replay.notes_path(out)
    replay.write_states(notes, states[:20])

    opened = {}

    def fake_read_states(path, *, fps, start, duration, info, on_progress,
                         workers):
        opened["start"] = start
        # The tail, renumbered as a fresh read would be: frame_index counts
        # sampled frames from where the video was opened.
        for i, st in enumerate(states[20:]):
            st.frame_index = i
            yield st

    monkeypatch.setattr(pipeline, "read_states", fake_read_states)
    monkeypatch.setattr(pipeline, "probe",
                        lambda p: SimpleNamespace(video_id="v1", duration=30.0,
                                                  width=1436, height=1052))

    result = pipeline.parse("nonexistent.mov", out=out, fps=8.0,
                            link_players=False, resume=True)

    assert opened["start"] == 20 / 8.0, "the video must be opened at the cut"
    assert result.frames_read == 30
    # Numbering continues across the join: hand ids are derived from frame
    # indices, and two hands numbered alike is not a downstream problem.
    back, _ = replay.load(notes)
    assert len(back) == 30
    assert [s.frame_index for s in back] == list(range(30))


# -------------------------------------------------------- ingest in place

def test_ingest_reads_a_folder_of_recordings_and_leaves_them_there(tmp_path):
    """The point of the command: the file is parsed where it already is.

    Twenty-three recordings on the same disk as the data directory were being
    copied into it by a browser upload before the first frame was read.
    """
    from railbird.cli import _video_files

    (tmp_path / "a.mov").write_bytes(b"")
    (tmp_path / "b.MP4").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not a recording")
    (tmp_path / "sub").mkdir()

    found = _video_files([str(tmp_path)])

    assert [p.name for p in found] == ["a.mov", "b.MP4"]
    assert all(p.parent == tmp_path for p in found), "no copy, no move"


def test_the_first_line_is_a_header_and_not_a_frame(tmp_path):
    """Every notes file in the data directory opens with one, and reading it
    as a frame raised TypeError on line 1 of all ten of them: its keys are
    unknown to FrameState, so the record arrived empty."""
    import gzip
    import json

    notes = tmp_path / "v1.notes.jsonl.gz"
    replay.write_states(notes, _states()[:3])

    with gzip.open(notes, "rt") as fh:
        first = json.loads(fh.readline())
    assert first["notes_version"] == replay.Writer.NOTES_VERSION
    assert "parser_version" in first

    states, report = replay.load(notes)
    assert len(states) == 3, "the header must not be counted as a frame"
    assert report.frames == 3
    assert report.header["notes_version"] == replay.Writer.NOTES_VERSION


def test_a_header_from_an_older_writer_is_read_not_rejected(tmp_path):
    """The real files carry an `ingest_version` this writer does not."""
    import gzip
    import json

    notes = tmp_path / "v1.notes.jsonl.gz"
    with gzip.open(notes, "wt") as fh:
        fh.write(json.dumps({"notes_version": 1,
                             "parser_version": "v1-0550671949bb-dirty",
                             "ingest_version": "1.06"}) + "\n")
        for st in _states()[:2]:
            fh.write(json.dumps(__import__("dataclasses").asdict(st)) + "\n")

    states, report = replay.load(notes)
    assert len(states) == 2
    assert report.header["ingest_version"] == "1.06"
    assert "0550671949bb" in report.summary()


def test_a_mid_batch_player_load_keeps_the_other_recordings_identities():
    """A batch loads each recording's own identities as it goes, and must not
    clear the ones it was not given.

    `load_players` clears every consensus alias by design: identity is
    resolved corpus-wide, so a partial call with the clear on would delete
    the identities of every recording it does not mention. A batch calls it
    per recording precisely because the seats just loaded need a `players`
    row to point at, and the relink at the END of the batch is what clears
    and rewrites.
    """
    from railbird.db.load import connect, load_players
    from railbird.registry import Player, Observation

    conn = connect(":memory:")
    first = [Player(player_id="p1", name="Fish_Slayer88", confidence=1.0,
                    observations=[Observation(table_session_id="s0",
                                              hand_id="h0", seat=1,
                                              reads=["Fish_Slayer88"])])]
    second = [Player(player_id="p2", name="LuckyJoker_2475", confidence=1.0,
                     observations=[Observation(table_session_id="s1",
                                               hand_id="h1", seat=2,
                                               reads=["LuckyJoker_2475"])])]
    load_players(conn, first)
    load_players(conn, second, replace_aliases=False)
    names = {r[0] for r in conn.execute("SELECT name FROM player_aliases")}
    assert names == {"Fish_Slayer88", "LuckyJoker_2475"}, names

    # The corpus relink at the end of the batch is the one that clears.
    load_players(conn, second)
    names = {r[0] for r in conn.execute("SELECT name FROM player_aliases")}
    assert names == {"LuckyJoker_2475"}, names
    conn.close()
    print("mid-batch player load    ok (adds; the relink clears)")


def test_badge_candidates_and_card_reads_survive_the_notes(tmp_path):
    """The inputs to the two weakest decisions in the parse are on disk.

    `action` is `parse_action`/`match_action` applied to a pill's text, and a
    card's rank and suit are a template score and a hue applied to a glyph.
    Both were decided before anything was written down, so improving either
    one meant decoding the footage again. These are the raw reads behind
    them, and this pins that a round trip through the notes keeps them.
    """
    from railbird.cards import Card

    card = Card(rank="A", suit="h", confidence=0.81, rel=(0.4, 0.5),
                box=(10, 20, 30, 40))
    seat = SeatState(seat=1, anchor=(0.5, 0.9), name="alice", name_text="alice",
                     stack=100.0, stack_text="100 BB", is_hero=False,
                     is_dealer=True, action="fold", action_text="FOLD",
                     action_texts=["FOLD", "F0LD", "9"], action_class="passive",
                     has_cards=True, hole_cards=["Ah"], hole_reads=[card])
    state = FrameState(
        frame_index=0, t_ms=0, width=1436, height=1052,
        tables=[TableState(slot=0, bbox=(0, 0, 700, 500), clipped=(),
                           title_text="", table=T, max_seats=9, layout="",
                           seats=[seat], board=["Ah"], board_reads=[card],
                           pot=4.5, dealer_seat=1)])

    notes = tmp_path / "v2.notes.jsonl.gz"
    replay.write_states(notes, [state])
    back, report = replay.load(notes)

    got = back[0].tables[0]
    assert got.board_reads == [card]
    assert got.seats[0].hole_reads == [card]
    assert got.seats[0].action_texts == ["FOLD", "F0LD", "9"]
    assert got.seats[0].action_text == "FOLD"
    assert not report.dropped


def test_notes_written_before_those_fields_still_replay(tmp_path):
    """Version 1 notes are most of the corpus and must not need a re-parse to
    be readable -- which is the entire point of the change that added them."""
    import gzip
    import json

    old = _states()[:3]
    lines = [json.dumps({"notes_version": 1, "parser_version": "v1-old"})]
    for s in old:
        raw = json.loads(json.dumps(_asdict(s)))
        for t in raw["tables"]:
            t.pop("board_reads")
            for seat in t["seats"]:
                seat.pop("hole_reads")
                seat.pop("action_texts")
                seat.pop("action_text")
        lines.append(json.dumps(raw))
    notes = tmp_path / "v1old.notes.jsonl.gz"
    with gzip.open(notes, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    states, report = replay.load(notes)
    assert len(states) == 3
    assert not report.dropped
    assert states[0].tables[0].board_reads == []
    assert states[0].tables[0].seats[0].action_texts == []
    # Reported as never present, rather than defaulted in silence.
    assert "table.board_reads" in report.absent
    assert "seat.action_texts" in report.absent


def _asdict(state):
    import dataclasses
    return dataclasses.asdict(state)
