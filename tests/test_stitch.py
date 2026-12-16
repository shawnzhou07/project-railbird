"""Joining a table across a recording that stopped and restarted.

Synthetic spans, no pixels and no video. Every case here is a decision the
join has to get right on footage shawn has not uploaded yet: the current
corpus holds no two recordings that are halves of one playing session (the
tightest seam in 23 files is 29 minutes), so these are the only evidence that
the rule behaves.
"""

import dataclasses
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.frame import FrameState, SeatState, TableState
from railbird.model import TableId
import pytest

from railbird.stitch import (REJOIN_GAP_S, Recording, capture_groups,
                             continues, rejoin_within, stitch)
from railbird.tracker import build_hands, table_sessions, track

T = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)
NAMES = {1: "Fish_Slayer88", 2: "DuzyAleWariat", 3: "nitreg", 4: "callbot"}
EPOCH = dt.datetime(2026, 12, 11, 20, 0, 0, tzinfo=dt.timezone.utc)


def _seat(i, stack, *, lit=True, dealer=False, name=None):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=name or NAMES[i],
                     name_text=name or NAMES[i], stack=stack, stack_text="",
                     is_hero=(i == 1), is_dealer=dealer, has_cards=lit)


def _states(rows, *, fps=8.0):
    """rows: list of (board, pot, dealer, {seat: stack}) in frame order."""
    out = []
    for i, (board, pot, dealer, stacks) in enumerate(rows, start=1):
        seats = [_seat(s, v, dealer=(s == dealer)) for s, v in stacks.items()]
        out.append(FrameState(
            frame_index=i, width=100, height=100, t_ms=int(i / fps * 1000),
            tables=[TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                               title_text="", table=T, max_seats=9, layout="",
                               seats=seats, board=list(board), pot=pot,
                               dealer_seat=dealer)]))
    return out


FULL = {1: 50.0, 2: 50.0, 3: 50.0, 4: 50.0}


def _span(video_id, rows, *, started_at, duration_s=60.0, fps=8.0):
    """One recording's worth of frames, tracked into its table sessions."""
    rec = Recording(video_id=video_id, notes=Path(f"{video_id}.notes.jsonl.gz"),
                    started_at=started_at, duration_s=duration_s)
    return rec, table_sessions(_states(rows, fps=fps), video_id, fps=fps)


def _hand_rows(stacks, *, dealer=1, board=(), n=24):
    return [(board, 1.5, dealer, dict(stacks)) for _ in range(n)]


def test_a_tight_seam_with_the_money_holding_is_one_session():
    """Nothing was paid out across the seam, so no hand finished in it."""
    a_rec, a = _span("aaaa", _hand_rows(FULL), started_at=EPOCH)
    b_rec, b = _span("bbbb", _hand_rows(FULL),
                     started_at=EPOCH + dt.timedelta(seconds=70))
    ok, why = continues(a[0], b[0], a_rec, b_rec)
    assert ok, why
    sessions, report = stitch([(a_rec, a), (b_rec, b)], fps=8.0)
    assert len(sessions) == 1
    assert len(report.seams) == 1
    assert report.seams[0].video_before == "aaaa"


def test_a_stack_that_rose_means_a_pot_was_paid_off_camera():
    """The one rule that makes a join safe: a completed hand pays somebody."""
    a_rec, a = _span("aaaa", _hand_rows(FULL), started_at=EPOCH)
    paid = {**FULL, 2: 56.0}
    b_rec, b = _span("bbbb", _hand_rows(paid),
                     started_at=EPOCH + dt.timedelta(seconds=70))
    ok, why = continues(a[0], b[0], a_rec, b_rec)
    assert not ok
    assert "HIGHER" in why
    sessions, report = stitch([(a_rec, a), (b_rec, b)], fps=8.0)
    assert len(sessions) == 2
    assert not report.seams


def test_bets_in_flight_across_the_seam_still_join():
    """A seam that cuts a hand in half leaves the seats in it SHORTER, which
    is the case the join exists for -- it must not read falling stacks as a
    reason to refuse."""
    a_rec, a = _span("aaaa", _hand_rows(FULL), started_at=EPOCH)
    betting = {**FULL, 1: 44.0, 2: 44.0}
    b_rec, b = _span("bbbb", _hand_rows(betting),
                     started_at=EPOCH + dt.timedelta(seconds=70))
    ok, why = continues(a[0], b[0], a_rec, b_rec)
    assert ok, why


def test_a_different_lineup_is_not_the_same_session():
    a_rec, a = _span("aaaa", _hand_rows(FULL), started_at=EPOCH)
    rows = [(b, p, d, s) for b, p, d, s in _hand_rows(FULL)]
    states = _states(rows)
    for fs in states:
        for seat in fs.tables[0].seats:
            seat.name = seat.name_text = f"other{seat.seat}"
    b_rec = Recording(video_id="bbbb", notes=Path("bbbb.notes.jsonl.gz"),
                      started_at=EPOCH + dt.timedelta(seconds=70),
                      duration_s=60.0)
    b = table_sessions(states, "bbbb", fps=8.0)
    ok, why = continues(a[0], b[0], a_rec, b_rec)
    assert not ok
    assert "roster" in why


def test_a_long_seam_is_refused_even_when_everything_agrees():
    """The same players still sitting an hour later is a lineup, not a
    continuous session -- hands were played in between and nothing here saw
    them. Measured on the corpus: exactly this shape, Purple 15, 6 of 8 seats
    and 5 of 6 stacks agreeing across a 72-minute seam."""
    a_rec, a = _span("aaaa", _hand_rows(FULL), started_at=EPOCH)
    b_rec, b = _span("bbbb", _hand_rows(FULL),
                     started_at=EPOCH + dt.timedelta(minutes=72))
    ok, why = continues(a[0], b[0], a_rec, b_rec)
    assert not ok
    assert "limit" in why


def test_a_table_rejoined_in_the_same_recording_is_still_a_new_session():
    """The within-recording rule is untouched (CLAUDE.md): there the gap is
    the user's own doing and hands certainly were played in it."""
    rows = _hand_rows(FULL, n=24)
    states = _states(rows)
    later = _states(rows)
    for fs in later:                       # 100 frames on, same table, same money
        fs.frame_index += 124
        fs.t_ms += 15_500
    rec = Recording(video_id="aaaa", notes=Path("aaaa.notes.jsonl.gz"),
                    started_at=EPOCH, duration_s=60.0)
    sessions = table_sessions(states + later, "aaaa", fps=8.0)
    assert len(sessions) == 2
    out, report = stitch([(rec, sessions)], fps=8.0)
    assert len(out) == 2
    assert not report.seams


def test_captures_chain_only_files_that_run_end_to_start():
    recs = [Recording("a", Path("a"), EPOCH, 600.0),
            Recording("b", Path("b"), EPOCH + dt.timedelta(seconds=630), 600.0),
            Recording("c", Path("c"), EPOCH + dt.timedelta(hours=5), 600.0),
            Recording("d", Path("d"), None, 600.0)]
    groups = capture_groups(recs)
    chained = [[r.video_id for r in g] for g in groups]
    assert ["a", "b"] in chained
    assert ["c"] in chained
    assert ["d"] in chained          # no clock, so it stands alone


def test_the_joined_session_numbers_its_hands_straight_through():
    """What the join is FOR: one session, one `hand_no` sequence, and the hand
    before the stop gets a successor to be paid out of."""
    def orbit(dealer, stacks, board=()):
        # Felt clears, cards go out, a board arrives: one hand.
        return ([((), 0.0, dealer, dict(stacks))] * 4
                + _hand_rows(stacks, dealer=dealer, n=16)
                + _hand_rows(stacks, dealer=dealer, board=board, n=16))

    a_rows = orbit(1, FULL, board=("Ah", "Kd", "7c"))
    b_rows = orbit(2, FULL, board=("2h", "9d", "Js"))
    a_rec, a = _span("aaaa", a_rows, started_at=EPOCH, duration_s=5.0)
    b_rec, b = _span("bbbb", b_rows,
                     started_at=EPOCH + dt.timedelta(seconds=8), duration_s=5.0)

    apart = build_hands(a[0], fps=8.0) + build_hands(b[0], fps=8.0)
    assert [h.hand_no for h in apart] == [1, 1]
    # Nothing to be paid out of, and both ends of both records at an edge.
    assert all(h.pot_result is None for h in apart)
    before = [len([o for o in h.occlusions if o.breaks]) for h in apart]

    sessions, report = stitch([(a_rec, a), (b_rec, b)], fps=8.0)
    assert len(report.seams) == 1
    joined = build_hands(sessions[0], fps=8.0)
    assert [h.hand_no for h in joined] == list(range(1, len(joined) + 1))
    assert len({h.hand_no for h in joined}) == len(joined)
    # Each hand is still attributed to the file it was read from, and its
    # t_ms still points into THAT file rather than at a corpus clock.
    assert {h.video_id for h in joined} == {"aaaa", "bbbb"}
    for h in joined:
        assert h.t_start_ms is not None and h.t_end_ms >= h.t_start_ms
        assert h.t_end_ms <= 60_000
    # One table session, drawn from two recordings.
    assert len({h.table_session_id for h in joined}) == 1
    # And the point of all of it: the hand before the stop now has a successor,
    # so the money channel can look for its payout, and it is no longer flagged
    # for ending after the observed span.
    assert joined[0].pot_result is not None
    after = [len([o for o in h.occlusions if o.breaks]) for h in joined]
    assert after[0] < before[0], (before, after)


def test_rebuild_capture_writes_one_artifact_per_recording():
    """It is a REBUILD: the join runs off the stored notes, so no recording has
    to be ingested again. The artifacts stay per-file and canonical, with each
    hand under the recording it was read from, while the table session they
    share spans both."""
    import tempfile

    from railbird import replay
    from railbird.export import read_hands
    from railbird.pipeline import rebuild_capture

    def orbit(dealer, board):
        return ([((), 0.0, dealer, dict(FULL))] * 4
                + _hand_rows(FULL, dealer=dealer, n=16)
                + _hand_rows(FULL, dealer=dealer, board=board, n=16))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        recs = []
        for vid, start, dealer, board in [
                ("aaaa", EPOCH, 1, ("Ah", "Kd", "7c")),
                ("bbbb", EPOCH + dt.timedelta(seconds=8), 2,
                 ("2h", "9d", "Js"))]:
            notes = out / f"{vid}.notes.jsonl.gz"
            replay.write_states(notes, _states(orbit(dealer, board)))
            recs.append(Recording(video_id=vid, notes=notes, started_at=start,
                                  duration_s=5.0))
        results, stitched, drift = rebuild_capture(recs, out_dir=out, fps=8.0,
                                                   link_players=False)
        assert len(stitched.seams) == 1, stitched.refused
        assert len(drift) == 2
        assert sorted(results) == ["aaaa", "bbbb"]
        for rec in recs:
            written = read_hands(out / f"{rec.video_id}.jsonl")
            assert written, rec.video_id
            assert {h.video_id for h in written} == {rec.video_id}
        sessions = {h.table_session_id
                    for vid in results for h in results[vid].hands}
        assert len(sessions) == 1


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    raise SystemExit(1 if failed else 0)


# --- the within-recording seam: a table the DETECTOR lost -------------------
#
# Different case from everything above: one file, no stop and restart, and a
# table that simply stops being detected for a few seconds because something
# was drawn over it. `tracker.SESSION_GAP_S` splits the span after three
# seconds of absence, which flags both halves at the seam.

def _dropout_states(rows_a, rows_b, *, blank_frames, fps=8.0):
    """One recording in which the table vanishes between two runs of frames."""
    states = _states(rows_a, fps=fps)
    blank = [FrameState(frame_index=len(states) + i, width=100, height=100,
                        t_ms=int((len(states) + i) / fps * 1000), tables=[])
             for i in range(1, blank_frames + 1)]
    tail = _states(rows_b, fps=fps)
    offset = len(states) + blank_frames
    tail = [dataclasses.replace(s, frame_index=s.frame_index + offset,
                                t_ms=int((s.frame_index + offset) / fps * 1000))
            for s in tail]
    return states + blank + tail


def _dropout(rows_a, rows_b, *, blank_frames, fps=8.0, video_id="aaaa"):
    """...split the way `table_sessions` splits it, with no rejoin."""
    return table_sessions(_dropout_states(rows_a, rows_b,
                                          blank_frames=blank_frames, fps=fps),
                          video_id, fps=fps)


def test_a_short_dropout_with_the_money_holding_is_one_session():
    """Three seconds of a dialog over the table is not a new table session."""
    spans = _dropout(_hand_rows(FULL), _hand_rows(FULL), blank_frames=40)
    assert len(spans) == 2, "the tracker should have split it"
    joined, report = rejoin_within(spans, fps=8.0)
    assert len(joined) == 1
    assert len(report.seams) == 1
    assert report.seams[0].gap_s == pytest.approx(41 / 8.0)
    # The join keeps the id the span already had, so nothing downstream sees
    # a session appear or disappear.
    assert joined[0].table_session_id == spans[0].table_session_id
    assert len(joined[0].observations) == sum(len(s.observations)
                                              for s in spans)


def test_a_stack_that_rose_across_a_dropout_keeps_the_spans_apart():
    """A pot was paid while the table was hidden, so a hand was played."""
    after = {**FULL, 2: 70.0}
    spans = _dropout(_hand_rows(FULL), _hand_rows(after), blank_frames=40)
    joined, report = rejoin_within(spans, fps=8.0)
    assert len(joined) == 2
    assert not report.seams
    assert "HIGHER after the seam" in report.refused[0]


def test_a_long_dropout_is_a_table_that_was_left():
    """Past REJOIN_GAP_S the stacks cannot tell 'not played' from 'not watched'."""
    spans = _dropout(_hand_rows(FULL), _hand_rows(FULL),
                     blank_frames=int(8 * (REJOIN_GAP_S + 10)))
    joined, report = rejoin_within(spans, fps=8.0)
    assert len(joined) == 2
    assert "past the" in report.refused[0]


def test_falling_stacks_across_a_dropout_are_the_case_the_rejoin_is_for():
    """The hand in progress being bet. Must never read as a refusal."""
    after = {**FULL, 2: 44.0, 3: 44.0}
    spans = _dropout(_hand_rows(FULL), _hand_rows(after), blank_frames=40)
    joined, report = rejoin_within(spans, fps=8.0)
    assert len(joined) == 1, report.refused


def test_the_rejoin_removes_the_edge_flags_the_split_created():
    """The point of the exercise: two edges become none."""
    spans = _dropout(_hand_rows(FULL), _hand_rows(FULL), blank_frames=40)

    def edges(sessions):
        return sum(1 for s in sessions for h in build_hands(s, fps=8.0)
                   for o in h.occlusions
                   if o.cost and "observed span" in o.cost)

    before = edges(spans)
    after = edges(rejoin_within(spans, fps=8.0)[0])
    assert before == 4, before
    assert after == 2, after


def test_the_rejoin_is_on_by_default_in_track():
    """Measured at 60s on 70 recordings; it must not quietly default off."""
    assert REJOIN_GAP_S == 60.0
    states = _dropout_states(_hand_rows(FULL), _hand_rows(FULL),
                             blank_frames=40)
    assert len(track(states, "aaaa", fps=8.0)[0]) == 1
    assert len(track(states, "aaaa", fps=8.0, rejoin_gap_s=None)[0]) == 2
