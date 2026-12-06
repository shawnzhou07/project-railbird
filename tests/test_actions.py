"""Action reconstruction from persistent felt state.

No pixels. Each case is one the real 60-frame slice produced, reduced to the
shortest sequence that reproduces it -- including the two bugs that mattered:
a blind read as a bet, and big blinds compared against dollars.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.actions import reconstruct, street_of
from railbird.frame import SeatState, TableState
from railbird.model import TableId

# $0.25/$0.50 with a $0.10 ante: one big blind is $0.50, so on the felt the
# small blind reads "0.5 BB" and the big blind "1 BB".
T = TableId("NLHA", "Purple", "01", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]


def _seat(i, *, committed=None, lit=True, action=None):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                     stack=None, stack_text="", is_hero=False, is_dealer=False,
                     action=action, committed=committed, has_cards=lit)


def _table(seats, board=()):
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(), title_text="",
                      table=T, max_seats=9, layout="", seats=list(seats),
                      board=list(board))


def _run(rows, board_per_row=None):
    tables = [_table(r, (board_per_row or {}).get(i, ())) for i, r in enumerate(rows)]
    return reconstruct(tables, list(range(1, len(rows) + 1)), T)


def test_street_from_board():
    assert [street_of(n) for n in (0, 3, 4, 5)] == [
        "preflop", "flop", "turn", "river"]


def test_blinds_post_rather_than_bet():
    """The regression that mattered: 0.5/1 BB on the felt are the blinds.

    They first appear a frame or two INTO the hand, not on its first frame, so
    a post cannot be identified by frame index.
    """
    acts, _ = _run([
        [_seat(1), _seat(2), _seat(3)],
        [_seat(1, committed=0.5), _seat(2, committed=1.0), _seat(3)],
    ])
    assert [(a.seat, a.kind, a.amount) for a in acts] == [
        (1, "post", 0.5), (2, "post", 1.0)]


def test_big_blind_is_one_bb_not_the_dollar_stake():
    """Units: chip labels are in big blinds, TableId.bb is in dollars.

    Comparing them directly made the small blind's "0.5 BB" match the $0.50 big
    blind, leaving the real big blind to be recorded as a raise.
    """
    acts, _ = _run([
        [_seat(1), _seat(2)],
        [_seat(1, committed=0.5), _seat(2, committed=1.0)],
    ])
    assert [a.kind for a in acts] == ["post", "post"]


def test_limp_after_the_blind_is_a_call_not_a_post():
    """A limp is exactly one big blind, same as the blind itself. Only the fact
    that each blind is posted once per hand separates them."""
    acts, _ = _run([
        [_seat(1), _seat(2), _seat(3)],
        [_seat(1, committed=0.5), _seat(2, committed=1.0), _seat(3)],
        [_seat(1, committed=0.5), _seat(2, committed=1.0), _seat(3, committed=1.0)],
    ])
    assert [(a.seat, a.kind) for a in acts] == [
        (1, "post"), (2, "post"), (3, "call")]


def test_raise_and_call_from_committed_amounts():
    acts, _ = _run([
        [_seat(1, committed=0.5), _seat(2, committed=1.0), _seat(3)],
        [_seat(1, committed=0.5), _seat(2, committed=1.0), _seat(3, committed=4.0)],
        [_seat(1, committed=4.0), _seat(2, committed=1.0), _seat(3, committed=4.0)],
    ])
    assert [(a.seat, a.kind, a.amount) for a in acts] == [
        (1, "post", 0.5), (2, "post", 1.0), (3, "raise", 4.0), (1, "call", 4.0)]


def test_fold_comes_from_the_plate_going_dim():
    acts, _ = _run([
        [_seat(1, lit=True), _seat(2, lit=True)],
        [_seat(1, lit=True), _seat(2, lit=False)],
    ])
    assert [(a.seat, a.kind) for a in acts] == [(2, "fold")]


def test_undecidable_plate_is_not_a_fold():
    """None means the plate could not be judged. It must not read as folded, or
    every unreadable seat invents an action that never happened."""
    acts, _ = _run([
        [_seat(1, lit=True)],
        [_seat(1, lit=None)],
        [_seat(1, lit=True)],
    ])
    assert acts == []


def test_check_comes_only_from_the_transient_pill():
    """A check moves no chips and does not dim the plate, so nothing else can
    see it."""
    acts, _ = _run([
        [_seat(1, lit=True)],
        [_seat(1, lit=True, action="check")],
    ])
    assert [(a.seat, a.kind, a.confidence) for a in acts] == [(1, "check", 0.5)]


def test_a_check_pill_legible_for_many_frames_is_one_check():
    """The rules allow a seat one check per street, so a persistent pill is
    one action however many frames it survives.

    This was the bug that made the action count scale with the sampling rate
    while the information did not: the guard keyed on the frame, so it only
    suppressed a duplicate within a single frame.
    """
    acts, _ = _run([[_seat(1, action="check")] for _ in range(6)])
    assert [(a.seat, a.kind) for a in acts] == [(1, "check")]


def test_a_check_on_each_street_is_two_checks():
    """Per street, not per hand -- the same seat checking the flop and then
    the turn did both."""
    acts, _ = _run(
        [[_seat(1, action="check")] for _ in range(4)],
        {0: FLOP, 1: FLOP, 2: FLOP + ["2d"], 3: FLOP + ["2d"]})
    assert [(a.street, a.seat, a.kind) for a in acts] == [
        ("flop", 1, "check"), ("turn", 1, "check")]


def test_chips_collected_between_streets_do_not_read_as_a_raise():
    """Bets are swept into the middle at a street change. If the previous
    street's total carried over, the flop's first bet would read as a raise
    over it -- or, being smaller, be dropped entirely."""
    acts, _ = _run(
        [[_seat(1, committed=4.0)], [_seat(1, committed=None)], [_seat(1, committed=2.0)]],
        {1: FLOP, 2: FLOP},
    )
    assert [(a.street, a.kind, a.amount) for a in acts] == [
        ("preflop", "bet", 4.0), ("flop", "bet", 2.0)]


def test_action_after_a_fold_is_flagged_not_recorded():
    """Nobody acts after folding. A seat that does has been misread, and the
    hand says so instead of carrying an impossible action."""
    acts, gaps = _run([
        [_seat(1, lit=True)],
        [_seat(1, lit=False)],
        [_seat(1, lit=False, committed=5.0)],
    ])
    assert [a.kind for a in acts] == ["fold"]
    assert any("after folding" in g.reason for g in gaps)


def test_sampling_gap_is_reported():
    """Actions are a lower bound. The hand must carry that, not imply a
    complete transcript."""
    _, gaps = _run([[_seat(1)], [_seat(1)]])
    assert any("not observed" in g.reason for g in gaps)
