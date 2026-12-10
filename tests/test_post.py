"""Postflop money: the street channel and the cbet family off it.

Two layers, tested separately on purpose.

`commitments.reconstruct_streets` is the arithmetic: cut the frames by board
length, and bound each street with a DIFFERENCE of pot captions rather than
with the caption itself. That difference is the part worth pinning -- the
caption is cumulative, so using it directly would charge every street with
the whole hand.

`db/post.flags` is the reading: the aggressor carries into the next street
when nobody bets, a donk is the first actor betting into an aggressor still
to come, and a street whose replay will not close is refused with the
aggressor dropped rather than carried on a guess.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import commitments as C
from railbird.db import post, stats
from railbird.frame import SeatState, TableState
from railbird.model import (Commitments, Hand, Seat, SeatCommitment, Step,
                            TableId)

T = TableId("NLHA", "Purple", "01", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]
TURN = FLOP + ["2s"]
RIVER = TURN + ["9h"]


def _seat(i, stack):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                     stack=stack, stack_text="", is_hero=False,
                     is_dealer=False, action=None, committed=None,
                     has_cards=True)


def _table(stacks, board=(), pot=None):
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                      title_text="", table=T, max_seats=9, layout="",
                      seats=[_seat(i, v) for i, v in stacks.items()],
                      board=list(board), pot=pot)


def _streets(rows):
    """`rows` is a list of (board, {seat: stack}, pot) per frame."""
    tables = [_table(st, board, pot) for board, st, pot in rows]
    return C.reconstruct_streets(tables, list(range(1, len(tables) + 1)),
                                 fps=C.STACK_FPS)


# ------------------------------------------------------- the street channel

def test_a_street_is_bounded_by_the_difference_of_two_captions():
    """The caption is cumulative, so the flop's money is the turn's opening
    caption less the flop's own. Charging the street with the caption itself
    would charge it with the whole hand."""
    out = _streets([
        (FLOP, {1: 100.0, 2: 100.0}, 6.0),      # 6 BB in from preflop
        (FLOP, {1: 96.0, 2: 100.0}, 6.0),       # seat 1 bets 4
        (FLOP, {1: 96.0, 2: 96.0}, 6.0),        # seat 2 calls
        (TURN, {1: 96.0, 2: 96.0}, 14.0),       # swept: 6 + 4 + 4
        (TURN, {1: 96.0, 2: 96.0}, 14.0),
    ])
    flop = [c for c in out if c.street == "flop"][0]
    assert flop.pot_target == 8.0
    assert flop.trusted and flop.gap == 0.0
    assert {s.seat: s.amount for s in flop.seats} == {1: 4.0, 2: 4.0}
    # And the trajectory is kept here too, which is what names the bettor.
    assert [s.steps[-1].amount for s in flop.seats] == [4.0, 4.0]


def test_the_last_street_has_no_next_caption_so_its_own_largest_stands_in():
    out = _streets([
        (RIVER, {1: 90.0, 2: 90.0}, 20.0),
        (RIVER, {1: 85.0, 2: 90.0}, 20.0),
        (RIVER, {1: 85.0, 2: 85.0}, 30.0),      # swept at the end
    ])
    river = [c for c in out if c.street == "river"][0]
    assert river.pot_target == 10.0 and river.trusted


def test_a_street_whose_money_misses_the_caption_is_returned_untrusted():
    """Not dropped. A street that was looked at and did not add up is a
    different fact from one that was never reached, and the gate every money
    stat reads is `trusted` rather than presence."""
    out = _streets([
        (FLOP, {1: 100.0, 2: 100.0}, 6.0),
        (FLOP, {1: 90.0, 2: 100.0}, 6.0),
        (TURN, {1: 90.0, 2: 100.0}, 14.0),      # says 8 went in; 10 did
        (TURN, {1: 90.0, 2: 100.0}, 14.0),
    ])
    flop = [c for c in out if c.street == "flop"][0]
    assert not flop.trusted and flop.gap == -2.0 and flop.note


def test_the_preflop_span_is_not_a_street_here():
    """`reconstruct` owns preflop, with its own dead money and its own
    target. This must not return a second, differently-reconciled answer for
    the same street."""
    out = _streets([((), {1: 100.0}, 1.5), (FLOP, {1: 100.0}, 1.5),
                    (FLOP, {1: 100.0}, 1.5)])
    assert [c.street for c in out] == ["flop"]


# -------------------------------------------------------------- the flags

SEATS = list(range(6))
RING = [0, 1, 2, 3, 4, 5]       # button first, clockwise


def _hand(street_paths, *, aggressor, live=None, boards=None):
    """A hand carrying per-street trajectories, as the channel records them.

    `street_paths` maps a street to {seat: [levels]}, in big blinds. The
    preflop round is not replayed here -- `post.flags` takes the preflop
    aggressor as an argument, which is the seam that lets the postflop family
    be tested without a preflop hand attached.
    """
    live = live or {s: True for s in SEATS}
    seats = [Seat(seat=s, dealt_in=True, saw_flop=live.get(s),
                  saw_turn=live.get(s), saw_river=live.get(s))
             for s in SEATS]
    cs = []
    for street, by_seat in street_paths.items():
        frame = {"flop": 100, "turn": 200, "river": 300}[street]
        flat = sorted((lv, i, n, s)
                      for n, (s, lvs) in enumerate(by_seat.items())
                      for i, lv in enumerate(lvs))
        frames = {}
        for lv, _i, _n, s in flat:
            frames[(s, lv)] = frame
            frame += 2
        c = Commitments(street=street, trusted=True)
        for s, lvs in by_seat.items():
            if not lvs:
                continue
            c.seats.append(SeatCommitment(
                seat=s, amount=lvs[-1], frames_read=4,
                settled_frame=frames[(s, lvs[-1])],
                steps=[Step(frame=frames[(s, lv)], amount=lv) for lv in lvs]))
        cs.append(c)
    hand = Hand(hand_id="h", video_id="v", table_session_id="t", table=T,
                frame_start=0, frame_end=9, max_seats=6, button_seat=0,
                seats=seats, board=boards or RIVER, street_commitments=cs)
    return hand, aggressor


class _Path:
    """Stands in for a replayed preflop round: only its last raiser matters."""

    def __init__(self, seat):
        self.raisers = [seat] if seat is not None else []


def _flags(street_paths, *, aggressor, live=None):
    hand, agg = _hand(street_paths, aggressor=aggressor, live=live)
    return post.flags(hand, stats.ring(hand), _Path(agg))


def test_the_preflop_raiser_betting_the_flop_is_a_continuation_bet():
    f = _flags({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
               live={3: True, 4: True})
    assert f[3]["cbet_f"] == 1 and f[3]["cbet_f_opp"] == 1
    assert f[4]["fold_cbet_f"] == 0 and f[4]["fold_cbet_f_opp"] == 1
    assert f[3]["path_f_read"] == 1


def test_checking_the_flop_as_the_aggressor_is_the_opportunity_declined():
    f = _flags({"flop": {}}, aggressor=3, live={3: True, 4: True})
    assert f[3]["cbet_f"] == 0 and f[3]["cbet_f_opp"] == 1
    # Nobody bet, so nobody faced a bet.
    assert f[4]["fold_cbet_f_opp"] is None


def test_folding_to_the_continuation_bet_is_scored_to_the_folder():
    f = _flags({"flop": {3: [2.5]}}, aggressor=3, live={3: True, 4: True})
    assert f[4]["fold_cbet_f"] == 1
    assert f[3]["fold_cbet_f_opp"] is None      # the bettor faced nothing


def test_the_aggressor_carries_through_a_street_nobody_bet():
    """A checked-through flop leaves the preflop raiser as the turn's
    aggressor, which is what players mean by a turn cbet. Dropping it would
    delete the stat on exactly the hands it is most asked about."""
    f = _flags({"flop": {}, "turn": {3: [3.0], 4: [3.0]}}, aggressor=3,
               live={3: True, 4: True})
    assert f[3]["cbet_f"] == 0
    assert f[3]["cbet_t"] == 1 and f[4]["fold_cbet_t"] == 0


def test_the_aggressor_moves_to_whoever_bet_last():
    """Seat 3 acts first postflop and bets into the preflop raiser, which is
    a donk; the turn's aggressor is then seat 3, not the preflop raiser."""
    f = _flags({"flop": {3: [2.0], 4: [2.0]}, "turn": {3: [3.0]}},
               aggressor=4, live={3: True, 4: True})
    assert f[3]["donk_f"] == 1 and f[3]["donk_f_opp"] == 1
    # The aggressor was donked into before its turn, so it had no open street
    # to continue on.
    assert f[4]["cbet_f_opp"] is None
    assert f[3]["cbet_t"] == 1 and f[4]["fold_cbet_t"] == 1


def test_a_donk_opportunity_belongs_to_the_first_actor_only():
    f = _flags({"flop": {}}, aggressor=5, live={3: True, 4: True, 5: True})
    # The ring is button-first, so postflop order is 1,2,3,4,5,0 -- seat 3 is
    # first of the three that are live.
    assert f[3]["donk_f"] == 0 and f[3]["donk_f_opp"] == 1
    assert f[4]["donk_f_opp"] is None


def test_a_street_the_replay_refuses_drops_the_aggressor_rather_than_guessing():
    """Money the betting order cannot explain voids the street, and the next
    street is then not scored at all: who bet last on the refused street is
    exactly what is unknown.

    The money here is a second level nobody could have been responding to:
    seat 3 bets 2.0, the only other seat folds, and seat 3's own trajectory
    still has 5.0 left in it. One of the two reads is wrong and the betting
    order cannot say which.
    """
    hand, agg = _hand({"flop": {3: [2.0, 5.0]},
                       "turn": {3: [3.0], 4: [3.0]}}, aggressor=3,
                      live={3: True, 4: True})
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert f[3]["path_f_void"] == 1 and f[3]["cbet_f"] is None
    assert f[3]["cbet_t_opp"] is None and f[3]["path_t_read"] == 1


def test_an_untrusted_street_is_not_read():
    hand, agg = _hand({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
                      live={3: True, 4: True})
    hand.street_commitments[0].trusted = False
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert all(v is None for v in f[3].values())


def test_money_from_a_seat_the_cards_say_was_gone_voids_the_street():
    """One of the two reads is wrong and there is no way to say which."""
    f = _flags({"flop": {3: [2.5], 5: [2.5]}}, aggressor=3,
               live={3: True, 4: True})
    assert all(v is None for v in f[3].values())


def test_without_a_corroborated_button_there_is_no_postflop_order():
    hand, agg = _hand({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
                      live={3: True, 4: True})
    hand.button_seat = None
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert all(v is None for v in f[3].values())


def test_with_no_preflop_aggressor_there_is_no_continuation_bet():
    """A limped pot has nobody to continue from. The bet is still read -- the
    donk flag covers the first actor -- but cbet is withheld rather than
    credited to whoever happened to bet."""
    f = _flags({"flop": {3: [2.0], 4: [2.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["cbet_f_opp"] is None and f[4]["cbet_f_opp"] is None
    assert f[3]["donk_f_opp"] is None       # no aggressor to donk into
    assert f[3]["path_f_read"] == 1


def test_one_caption_read_ten_times_high_no_longer_bounds_two_streets():
    """A street's opening caption bounds its own money from below and the
    previous street's from above, so a single misread frame used to cost two
    streets. The caption stands still for the whole street, so the plateau
    votes and an order-of-magnitude read is outvoted."""
    out = _streets([
        (FLOP, {1: 100.0, 2: 100.0}, 6.0),
        (FLOP, {1: 96.0, 2: 100.0}, 6.0),
        (FLOP, {1: 96.0, 2: 96.0}, 6.0),
        (TURN, {1: 96.0, 2: 96.0}, 140.0),     # the decimal point goes missing
        (TURN, {1: 96.0, 2: 96.0}, 14.0),
        (TURN, {1: 96.0, 2: 96.0}, 14.0),
    ])
    flop = [c for c in out if c.street == "flop"][0]
    assert flop.pot_target == 8.0, flop.pot_target
    assert flop.trusted, flop.note


def test_the_three_answers_to_a_continuation_bet_share_one_denominator():
    """Fold, call and raise sum to the opportunity, so a reader can see where
    the rest of the mass went instead of being shown one share of it."""
    # Seat 4 is listed first, so it reached 2.5 first: the aggressor bet in
    # position. Seat 3 acts first in the order and is therefore CHECKING
    # rather than betting -- the deferral rule in paths._deferring, and the
    # commonest postflop shape there is.
    f = _flags({"flop": {4: [2.5], 3: [2.5]}}, aggressor=4,
               live={3: True, 4: True, 5: True})
    assert f[3]["call_cbet_f"] == 1 and f[3]["fold_cbet_f"] == 0
    assert f[5]["fold_cbet_f"] == 1 and f[5]["call_cbet_f"] == 0
    for seat in (3, 5):
        row = f[seat]
        assert (row["fold_cbet_f"] + row["call_cbet_f"]
                + row["raise_cbet_f"]) == row["fold_cbet_f_opp"]

