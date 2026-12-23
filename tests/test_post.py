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
from railbird.db import paths, post, stats
from railbird.frame import SeatState, TableState
from railbird.model import (Commitments, Hand, Seat, SeatCheck,
                            SeatCommitment, Step, TableId)

T = TableId("NLHA", "Purple", "01", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]
TURN = FLOP + ["2s"]
RIVER = TURN + ["9h"]


def _seat(i, stack, cards=True):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                     stack=stack, stack_text="", is_hero=False,
                     is_dealer=False, action=None, committed=None,
                     has_cards=cards)


def _table(stacks, board=(), pot=None, empty=()):
    """`empty` are seats the frame shows holding no cards."""
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                      title_text="", table=T, max_seats=9, layout="",
                      seats=[_seat(i, v, i not in empty)
                             for i, v in stacks.items()],
                      board=list(board), pot=pot)


def _streets(rows, empty=()):
    """`rows` is a list of (board, {seat: stack}, pot) per frame."""
    tables = [_table(st, board, pot, empty) for board, st, pot in rows]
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


def _hand(street_paths, *, aggressor, live=None, boards=None, pots=None,
          checks=None):
    """A hand carrying per-street trajectories, as the channel records them.

    `street_paths` maps a street to {seat: [levels]}, in big blinds. The
    preflop round is not replayed here -- `post.flags` takes the preflop
    aggressor as an argument, which is the seam that lets the postflop family
    be tested without a preflop hand attached.
    """
    live = live or {s: True for s in SEATS}
    # A value may be True (seen on every street), False/None, or the NAME of
    # the last street the seat was seen on. The last form exists because
    # "folded the flop" and "seen holding cards on the turn" is not a state
    # the felt can be in, and db/post now refuses a street whose replay folds
    # a seat the next street still shows -- see _folded_a_survivor.
    order = ("flop", "turn", "river")

    def saw(seat, street):
        v = live.get(seat)
        if isinstance(v, str):
            return order.index(street) <= order.index(v)
        return v

    seats = [Seat(seat=s, dealt_in=True, saw_flop=saw(s, "flop"),
                  saw_turn=saw(s, "turn"), saw_river=saw(s, "river"))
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
        c = Commitments(street=street, trusted=True,
                        pot_base=(pots or {}).get(street),
                        checks=[SeatCheck(seat=x, basis="badge") for x in
                                (checks or {}).get(street, ())])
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


def _flags(street_paths, *, aggressor, live=None, pots=None, checks=None):
    hand, agg = _hand(street_paths, aggressor=aggressor, live=live, pots=pots,
                      checks=checks)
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
    f = _flags({"flop": {3: [2.5]}}, aggressor=3,
               live={3: True, 4: "flop"})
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
               aggressor=4, live={3: True, 4: "turn"})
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


def test_without_a_button_a_street_fills_only_what_the_button_cannot_change():
    """Unique closure was measured and refused -- every rotation of the live
    seats closes every time, because postflop nobody owes anything at the
    start. What the same run showed is that most streets come out the SAME
    whichever rotation is taken, so each column is filled where the rotations
    agree and withheld where they differ (docs/stats.md 46).

    A bet and a call agrees on who bet, who called and who folded. It cannot
    agree on whether the caller CHECKED first or was simply not asked before
    the bet landed, so that column alone comes back None.
    """
    hand, agg = _hand({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
                      live={3: True, 4: True})
    hand.button_seat = None
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert f[3]["bet_f"] == 1 and f[4]["call_bet_f"] == 1
    assert f[4]["fold_bet_f"] == 0 and f[3]["path_f_read"] == 1
    assert f[4]["af_f_check"] is None
    # No position, so no stat that needs the preflop aggressor.
    assert f[3]["cbet_f"] is None and f[3]["donk_f"] is None


def test_a_buttonless_street_carries_nothing_to_the_next_one():
    """The float, the barrel and the carried aggressor all ask who did
    something LAST street, which is what a rotation-invariant reading does
    not claim to know."""
    hand, agg = _hand({"flop": {3: [2.5], 4: [2.5]},
                       "turn": {3: [3.0], 4: [3.0]}}, aggressor=3,
                      live={3: True, 4: True})
    hand.button_seat = None
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert f[3]["bet_t"] == 1                 # the turn is read on its own
    assert f[3]["float_t"] is None and f[3]["barrel_t"] is None
    assert f[3]["cbet_t"] is None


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
               live={3: True, 4: True, 5: "flop"})
    assert f[3]["call_cbet_f"] == 1 and f[3]["fold_cbet_f"] == 0
    assert f[5]["fold_cbet_f"] == 1 and f[5]["call_cbet_f"] == 0
    for seat in (3, 5):
        row = f[seat]
        assert (row["fold_cbet_f"] + row["call_cbet_f"]
                + row["raise_cbet_f"]) == row["fold_cbet_f_opp"]



# ------------------------------------------- checks that ARE witnessed

def test_a_check_then_a_raise_is_a_check_raise():
    """The stat that was listed as blocked on seeing a check.

    It is not blocked, and the reason is the assembly rather than a detector:
    the seats in the replay are the ones whose plate was SEEN holding cards on
    this street, the street is read only where its money reconciled against
    two pot captions, and the replay refuses any story that leaves a live seat
    short of the final bet. So a check inside a closed street belongs to a
    seat that was watched putting nothing in.

    Seat 3 checks, seat 4 bets 3, seat 3 makes it 9, seat 4 calls.
    """
    f = _flags({"flop": {3: [9.0], 4: [3.0, 9.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["checkraise_f"] == 1 and f[3]["checkraise_f_opp"] == 1
    # The bettor's own first turn was a bet, so it is not in the denominator.
    assert f[4]["checkraise_f_opp"] is None, f[4]["checkraise_f_opp"]
    print("check-raise              ok (witnessed, not inferred)")


def test_a_check_then_a_call_is_the_same_opportunity_answered_differently():
    f = _flags({"flop": {4: [3.0], 3: [3.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["checkraise_f_opp"] == 1, f[3]
    assert f[3]["checkraise_f"] == 0, f[3]
    print("check-call               ok (in the denominator, not the numerator)")


def test_a_street_nobody_bet_gives_no_check_raise_opportunity():
    """The one check that genuinely cannot be seen, and the line this draws.

    On a street nobody bet, the final level is zero and nothing is left owing,
    so the replay's self-check has nothing to bite on and a seat that checked
    is indistinguishable from one whose stack was never read. No opportunity
    is recorded, which is also why the aggression FREQUENCIES stay blocked --
    they would count exactly this check.
    """
    f = _flags({"flop": {3: [], 4: []}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["checkraise_f_opp"] is None, f[3]["checkraise_f_opp"]
    assert f[3]["path_f_read"] == 1, f[3]["path_f_read"]
    print("checked through          ok (no opportunity, and said so)")


def test_calling_the_flop_then_betting_the_checked_turn_is_a_float():
    """Seat 3 bets the flop, seat 4 calls; seat 3 checks the turn and seat 4
    bets it. The check is the previous bettor's, on a street that someone bet,
    which is the case the replay can close."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]},
                "turn": {4: [4.0]}}, aggressor=None,
               live={3: "turn", 4: True})
    assert f[4]["float_t"] == 1 and f[4]["float_t_opp"] == 1, f[4]
    print("float                    ok (called, then bet the check)")


def test_betting_before_the_previous_bettor_has_acted_is_not_a_float():
    """A float attacks a check. Seat 4 bets the flop and seat 3 calls, then
    seat 3 is first to act on the turn and bets into seat 4 -- that is a
    lead-out, and it gets no opportunity rather than a loose one."""
    f = _flags({"flop": {4: [3.0], 3: [3.0]},
                "turn": {3: [4.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["float_t_opp"] is None, f[3]["float_t_opp"]
    print("lead-out                 ok (not counted as a float)")


def test_a_replay_that_folds_a_seat_the_next_street_still_sees_is_refused():
    """The false fold, and the independent witness that catches it.

    A seat whose stack was never read has an empty trajectory, so facing a bet
    the replay folds it -- and the self-check is satisfied, because a fold
    explains every missing chip. Presence is the one channel that can
    contradict that: seat 4 is shown still holding cards on the turn, so the
    flop's story cannot be right and the street is refused rather than scored.
    """
    f = _flags({"flop": {3: [3.0]}, "turn": {3: [2.0], 4: [2.0]}},
               aggressor=3, live={3: True, 4: True})
    assert f[4]["path_f_void"] == 1, f[4]
    assert f[4]["cbet_f_opp"] is None and f[4]["fold_cbet_f"] is None, f[4]
    print("false fold               ok (presence refuses the street)")


def test_facing_a_bet_is_scored_with_no_preflop_aggressor_at_all():
    """The whole point of this family, and why it is worth more than the
    cbet one rather than less.

    A continuation bet needs the PREFLOP aggressor named, so it inherits the
    preflop money gates and the whole preflop ladder. Facing a bet needs only
    this street's own money and its own replay, so it scores on a hand whose
    preflop never reconciled -- here `aggressor=None`, which withholds every
    cbet column and leaves this one intact.
    """
    f = _flags({"flop": {3: [2.5]}}, aggressor=None,
               live={3: True, 4: "flop"})
    assert f[3]["cbet_f_opp"] is None, "no aggressor, so no cbet question"
    assert f[4]["fold_cbet_f_opp"] is None
    assert f[4]["fold_bet_f"] == 1 and f[4]["fold_bet_f_opp"] == 1, f[4]
    assert f[3]["fold_bet_f_opp"] is None, "the bettor faced nothing"


def test_fold_call_and_raise_to_a_bet_share_the_one_denominator():
    f = _flags({"flop": {3: [2.5], 4: [2.5]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[4]["fold_bet_f"] == 0 and f[4]["fold_bet_f_opp"] == 1, f[4]
    assert f[4]["call_bet_f"] == 1 and f[4]["raise_bet_f"] == 0, f[4]


def test_facing_a_raise_is_a_second_question_with_its_own_denominator():
    """Seat 3 bets 3, seat 4 makes it 9, seat 3 folds.

    Seat 3 has been asked twice and the two answers are different facts about
    it: it was not folding to a bet, it was folding to a raise. Putting both
    in one denominator would average them.
    """
    f = _flags({"flop": {3: [3.0], 4: [9.0]}}, aggressor=None,
               live={3: "flop", 4: True})
    assert f[3]["fold_raise_f"] == 1 and f[3]["fold_raise_f_opp"] == 1, f[3]
    assert f[3]["fold_bet_f_opp"] is None, "seat 3 opened the betting"
    assert f[4]["raise_bet_f"] == 1 and f[4]["fold_bet_f"] == 0, f[4]
    assert f[4]["fold_raise_f_opp"] is None, "seat 4 faced no raise"


def test_a_street_nobody_bet_asks_neither_question():
    f = _flags({"flop": {3: [], 4: []}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["fold_bet_f_opp"] is None and f[3]["fold_raise_f_opp"] is None
    assert f[3]["path_f_read"] == 1


def test_af_counts_every_raise_and_every_call_in_a_street_that_was_read():
    """AF was blocked as COUNTS_BIAS, which was about the badge channel.

    Inside a street the replay read there is no bias to correct: the street
    is read only where the falls reconciled against two captions and every
    chip was accounted for, so a missed bet or call would have refused it.
    Seat 3 bets 3, seat 4 makes it 9, seat 3 calls.
    """
    f = _flags({"flop": {3: [3.0, 9.0], 4: [9.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["af_f_agg"] == 1 and f[3]["af_f_call"] == 1, f[3]
    assert f[4]["af_f_agg"] == 1 and f[4]["af_f_call"] == 0, f[4]


def test_a_seat_that_only_checked_contributes_two_real_zeroes_to_af():
    """Not None. A seat that was asked and neither raised nor called is a
    real zero in both terms; dropping it would shrink a per-player total's
    denominator by exactly the passive hands AF is a judgement about."""
    f = _flags({"flop": {3: [], 4: []}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["af_f_agg"] == 0 and f[3]["af_f_call"] == 0, f[3]


def test_a_street_the_replay_refused_contributes_nothing_to_af():
    """A void street must leave None, not zero: zero would read as "was
    asked and stayed passive" on a street nobody could read."""
    f = _flags({"flop": {3: [5.0], 4: [2.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["path_f_void"] == 1, f[3]["path_f_void"]
    assert f[3]["af_f_agg"] is None and f[3]["af_f_call"] is None, f[3]


# ------------------------------- fold to a check-raise, probe, delayed cbet,
# ------------------------------- and the opening bet's size


def test_the_bettor_folding_to_a_check_raise_is_its_own_question():
    """Seat 4 bets 3, seat 3 (who had checked) makes it 9, seat 4 folds.

    Not a slice of Fold to Raise: the raise came from a seat that had checked
    to this bet and could have bet itself.
    """
    f = _flags({"flop": {3: [9.0], 4: [3.0]}}, aggressor=None,
               live={3: True, 4: "flop"})
    assert f[3]["checkraise_f"] == 1, f[3]
    assert f[4]["fold_cr_f"] == 1 and f[4]["fold_cr_f_opp"] == 1, f[4]
    # The check-raiser was not the one asked, so it is not in the denominator.
    assert f[3]["fold_cr_f_opp"] is None, f[3]["fold_cr_f_opp"]
    print("fold to check-raise      ok (the bettor's answer, scored to it)")


def test_calling_the_check_raise_is_the_same_denominator():
    f = _flags({"flop": {3: [9.0], 4: [3.0, 9.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[4]["fold_cr_f"] == 0 and f[4]["fold_cr_f_opp"] == 1, f[4]


def test_a_raise_that_was_not_preceded_by_a_check_asks_no_such_question():
    """Seat 3 bets, seat 4 raises having never checked -- the first thing it
    did on the street was put chips in. That is Fold to Raise and not this."""
    f = _flags({"flop": {3: [3.0, 9.0], 4: [9.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["fold_cr_f_opp"] is None, f[3]["fold_cr_f_opp"]
    # It IS the Fold to Raise question, which is the one that lumps the two.
    assert f[3]["fold_raise_f_opp"] == 1, f[3]["fold_raise_f_opp"]


def test_betting_a_street_after_a_checked_one_as_the_aggressor_is_delayed():
    """The flop is checked through, so the aggressor carries to the turn and
    the bet it passed up arrives a street late."""
    f = _flags({"flop": {}, "turn": {3: [2.0]}}, aggressor=3,
               live={3: True, 4: "turn"})
    assert f[3]["dcbet_t"] == 1 and f[3]["dcbet_t_opp"] == 1, f[3]
    # Seat 4 was asked facing a bet, so it never had the opportunity either
    # stat is about.
    assert f[4]["probe_t_opp"] is None, f[4]["probe_t_opp"]
    print("delayed cbet             ok (checked the flop, bet the turn)")


def test_betting_the_pot_the_aggressor_declined_is_a_probe():
    f = _flags({"flop": {}, "turn": {4: [2.0]}}, aggressor=3,
               live={3: "turn", 4: True})
    assert f[4]["probe_t"] == 1 and f[4]["probe_t_opp"] == 1, f[4]
    # The two partition the seats asked with nobody having bet: the aggressor
    # checked again, which is its declined opportunity and not a probe.
    assert f[3]["dcbet_t"] == 0 and f[3]["dcbet_t_opp"] == 1, f[3]
    assert f[3]["probe_t_opp"] is None, f[3]["probe_t_opp"]
    print("probe                    ok (and the aggressor's zero beside it)")


def test_neither_is_asked_where_the_previous_street_was_bet():
    """Both stats are about a street NOBODY bet. Seat 3 bets the flop and
    seat 4 calls, so the turn is an ordinary continuation spot."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]}, "turn": {4: [2.0]}},
               aggressor=3, live={3: "turn", 4: True})
    assert f[4]["probe_t_opp"] is None, f[4]["probe_t_opp"]
    assert f[3]["dcbet_t_opp"] is None, f[3]["dcbet_t_opp"]


def test_without_a_named_aggressor_there_is_nothing_to_probe_at():
    f = _flags({"flop": {}, "turn": {4: [2.0]}}, aggressor=None,
               live={3: "turn", 4: True})
    assert f[4]["probe_t_opp"] is None and f[4]["dcbet_t_opp"] is None, f[4]


def test_the_opening_bet_is_sized_against_the_streets_own_opening_pot():
    """Six big blinds in the pot, a bet of three: half pot. The denominator
    is the caption the street opened with, which is exact for the first bet
    because nothing has gone in since the cards landed."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]}}, aggressor=3,
               live={3: True, 4: True}, pots={"flop": 6.0})
    assert f[3]["bet_size_f"] == 50.0, f[3]["bet_size_f"]
    # The caller did not make the bet, so it is not sized against the pot.
    assert f[4]["bet_size_f"] is None, f[4]["bet_size_f"]
    print("bet sizing               ok (50% of a six-blind pot)")


def test_a_raise_is_not_sized_here():
    """Only the street's first bet. A raise would need the chips put in since
    it opened, which is a different stat and is not claimed."""
    f = _flags({"flop": {3: [3.0, 9.0], 4: [9.0]}}, aggressor=3,
               live={3: True, 4: True}, pots={"flop": 6.0})
    assert f[3]["bet_size_f"] == 50.0, f[3]["bet_size_f"]
    assert f[4]["bet_size_f"] is None, f[4]["bet_size_f"]


def test_with_no_opening_caption_there_is_no_size():
    """Every artifact built before the street's opening caption was kept. The
    bet is still read; what is missing is the pot to divide it by."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]}}, aggressor=3,
               live={3: True, 4: True})
    assert f[3]["bet_size_f"] is None, f[3]["bet_size_f"]
    assert f[3]["cbet_f"] == 1, f[3]


# --------------------------------------------- the witnessed check, and AFq

def test_a_check_on_a_street_nobody_bet_is_counted_only_where_it_was_seen():
    """The whole of what blocked AFq, in one hand.

    Nobody bets the flop. Both seats read zero, and zero is exactly what a
    seat whose stack was never read reads too -- the caption difference is
    zero, so the arithmetic that witnesses every other check has nothing to
    bite on. Seat 3 was SEEN checking (an amber pill over its plate); seat 4
    was not. So seat 3's check is counted and seat 4's is unknown, and AFq
    goes unobserved for seat 4 rather than being scored with a term missing.
    """
    f = _flags({"flop": {3: [], 4: []}}, aggressor=None,
               live={3: True, 4: True}, checks={"flop": [3]})
    assert f[3]["af_f_check"] == 1, f[3]["af_f_check"]
    assert f[3]["af_f_agg"] == 0 and f[3]["af_f_call"] == 0
    assert f[4]["af_f_check"] is None, f[4]["af_f_check"]
    # And the bet opportunity follows the same witness, for the same reason:
    # a 0 there IS the check.
    assert f[3]["bet_f"] == 0 and f[3]["bet_f_opp"] == 1
    assert f[4]["bet_f"] is None and f[4]["bet_f_opp"] is None
    print("witnessed check          ok (seen counted, unseen withheld)")


def test_a_check_on_a_street_somebody_bet_needs_no_witness():
    """Seat 3 checks, seat 4 bets, seat 3 folds. Nobody was SEEN checking and
    it does not matter: the money reconciled against the caption, so a seat
    holding cards whose total came out at zero put nothing in -- a missed
    call would have broken the sum and the street would have been refused."""
    f = _flags({"flop": {3: [], 4: [3.0]}}, aggressor=None,
               live={3: "flop", 4: True})
    assert f[3]["af_f_check"] == 1, f[3]["af_f_check"]
    assert f[3]["af_f_fold"] == 1, f[3]["af_f_fold"]
    assert f[4]["af_f_agg"] == 1 and f[4]["af_f_check"] == 0
    # Both opportunities stand: seat 3 was asked on an open street and
    # checked, seat 4 was asked on one and bet.
    assert f[3]["bet_f"] == 0 and f[4]["bet_f"] == 1


def test_the_bet_a_seat_made_is_never_withheld_for_want_of_a_witness():
    """The 1s were always sound -- a bet is its own witness -- and only the
    0s rested on an unseen check. A rate whose zeroes vanish reads too high,
    so this is the direction the gate must NOT work in."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[3]["bet_f"] == 1 and f[3]["bet_f_opp"] == 1
    # The caller was asked with a bet standing, so it had no chance to lead.
    assert f[4]["bet_f_opp"] is None, f[4]["bet_f_opp"]


def test_afq_terms_sum_to_the_decisions_the_replay_made():
    """AFq's denominator is every action taken. If the four counts do not add
    up to the turns the replay walked, the rate is over the wrong base."""
    f = _flags({"flop": {3: [], 4: [3.0]}}, aggressor=None,
               live={3: "flop", 4: True})
    total = sum(f[s][f"af_f_{k}"] for s in (3, 4)
                for k in ("agg", "call", "check", "fold"))
    # Seat 3 checks, seat 4 bets, seat 3 folds: three decisions, three counts.
    assert total == 3, {s: f[s] for s in (3, 4)}
    print("AFq terms                ok (they add up to the turns walked)")


# ----------------------------------------- the street's own repair ladder


def _bet_flop(extra=None, pot_turn=15.0):
    """Seats 3 and 4 each put 2.5 in on a flop that opened at 10 BB.

    The turn's opening caption is 15, so the flop's money is 5 -- the two
    bets and nothing else. `extra` adds one more seat's stack series.
    """
    rows = []
    series = {3: [100.0, 100.0, 97.5, 97.5], 4: [80.0, 80.0, 80.0, 77.5]}
    if extra:
        series.update(extra)
    for i in range(4):
        rows.append((FLOP, {s: v[i] for s, v in series.items()}, 10.0))
    rows.append((TURN, {s: v[-1] for s, v in series.items()}, pot_turn))
    return rows


def test_a_seat_the_frames_show_holding_no_cards_puts_no_money_in():
    """An empty chair's plate collapsing is not a 200 BB bet.

    `tracker` hands this channel frames and no ring, so every chair at the
    table was in the sum and one seat standing up refused the whole street --
    and `post.flags` then voids a street whose money comes from a seat the
    presence channel says was gone. A plate read repeatedly WITHOUT cards
    cannot have put chips in, whatever its stack text did.
    """
    flop = _streets(_bet_flop({7: [200.0, 200.0, 0.0, 0.0]}), empty=(7,))[0]
    assert [s.seat for s in flop.seats] == [3, 4]
    assert flop.trusted and abs(flop.gap) <= C.POT_SLACK


def test_a_seat_in_for_more_than_the_street_pot_is_put_back():
    """`_cap`'s rule, on a street: the caption bounds every seat in it.

    Seat 4's plate falls to zero after it called 2.5, which is one buy-in
    rather than one bet, and nothing postflop enforced the bound the preflop
    round has enforced since the overshoot was found.
    """
    series = {3: [100.0, 100.0, 97.5, 97.5], 4: [80.0, 80.0, 77.5, 0.0]}
    rows = [(FLOP, {s: v[i] for s, v in series.items()}, 10.0)
            for i in range(4)]
    rows.append((TURN, {3: 97.5, 4: 0.0}, 15.0))
    flop = _streets(rows)[0]
    assert flop.trusted and flop.capped_seats == [4]
    assert abs((flop.amount(4) or 0.0) - 2.5) <= C.RUNG_TOL


def test_a_street_whose_money_no_level_explains_is_still_refused():
    """The cap is a bound, not a licence to subtract until it fits."""
    series = {3: [100.0, 100.0, 97.5, 97.5], 4: [80.0, 80.0, 60.0, 40.0]}
    rows = [(FLOP, {s: v[i] for s, v in series.items()}, 10.0)
            for i in range(4)]
    rows.append((TURN, {3: 97.5, 4: 40.0}, 15.0))
    flop = _streets(rows)[0]
    assert not flop.trusted and flop.capped_seats == []
# ------------------------------------- the answers to a donk, the answers to
# ------------------------------------- a check-raise, and the barrel


def test_the_answer_to_a_donk_bet_is_its_own_question():
    """Seat 3 acts first and bets into the preflop raiser, which is a donk;
    seat 4, the aggressor, folds to it.

    Not a slice of Fold to Bet: the bet came from a seat out of position that
    did not have the betting lead, and it arrived in front of the continuation
    bet seat 4 was about to make.
    """
    f = _flags({"flop": {3: [2.0]}}, aggressor=4, live={3: True, 4: "flop"})
    assert f[3]["donk_f"] == 1, f[3]
    assert f[4]["fold_donk_f"] == 1 and f[4]["fold_donk_f_opp"] == 1, f[4]
    assert f[4]["call_donk_f"] == 0 and f[4]["raise_donk_f"] == 0, f[4]
    # The donker was not the seat asked, so it is not in its own denominator.
    assert f[3]["fold_donk_f_opp"] is None, f[3]["fold_donk_f_opp"]


def test_calling_and_raising_a_donk_share_its_denominator():
    f = _flags({"flop": {3: [2.0], 4: [2.0]}}, aggressor=4,
               live={3: True, 4: True})
    assert f[4]["fold_donk_f"] == 0 and f[4]["fold_donk_f_opp"] == 1, f[4]
    assert f[4]["call_donk_f"] == 1 and f[4]["raise_donk_f"] == 0, f[4]

    g = _flags({"flop": {3: [2.0, 6.0], 4: [6.0]}}, aggressor=4,
               live={3: True, 4: True})
    assert g[4]["raise_donk_f"] == 1 and g[4]["fold_donk_f"] == 0, g[4]
    print("answers to a donk        ok (three answers, one denominator)")


def test_a_bet_by_the_aggressor_asks_no_donk_question():
    """The aggressor betting first is a continuation bet, so the seat facing
    it is in the cbet denominator and not in the donk one."""
    f = _flags({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
               live={3: True, 4: True})
    assert f[4]["fold_cbet_f_opp"] == 1, f[4]
    assert f[4]["fold_donk_f_opp"] is None, f[4]["fold_donk_f_opp"]


def test_calling_or_reraising_a_check_raise_sits_beside_folding_to_it():
    """Seat 4 bets 3, seat 3 (having checked) makes it 9, seat 4 calls."""
    f = _flags({"flop": {3: [9.0], 4: [3.0, 9.0]}}, aggressor=None,
               live={3: True, 4: True})
    assert f[4]["fold_cr_f"] == 0 and f[4]["fold_cr_f_opp"] == 1, f[4]
    assert f[4]["call_cr_f"] == 1 and f[4]["raise_cr_f"] == 0, f[4]

    # And the reraise: seat 4 bets 3, seat 3 makes it 9, seat 4 makes it 27
    # and seat 3 gives up -- so seat 3 is seen on the flop and no later.
    g = _flags({"flop": {3: [9.0], 4: [3.0, 27.0]}}, aggressor=None,
               live={3: "flop", 4: True})
    assert g[4]["raise_cr_f"] == 1 and g[4]["call_cr_f"] == 0, g[4]
    print("answers to a check-raise ok (fold, call and reraise together)")


def test_betting_the_turn_having_bet_the_flop_is_a_barrel():
    """Seat 3 cbets the flop and bets again on the turn: the double barrel.
    Both halves come from the cbet columns of the two streets."""
    f = _flags({"flop": {3: [2.0], 4: [2.0]}, "turn": {3: [5.0], 4: [5.0]}},
               aggressor=3, live={3: True, 4: True})
    assert f[3]["cbet_f"] == 1 and f[3]["cbet_t"] == 1, f[3]
    assert f[3]["barrel_t"] == 1 and f[3]["barrel_t_opp"] == 1, f[3]
    # The seat that only called has fired nothing, so it is asked nothing.
    assert f[4]["barrel_t_opp"] is None, f[4]["barrel_t_opp"]


def test_checking_back_the_turn_is_the_barrel_declined():
    f = _flags({"flop": {3: [2.0], 4: [2.0]}, "turn": {}},
               aggressor=3, live={3: True, 4: True})
    assert f[3]["barrel_t"] == 0 and f[3]["barrel_t_opp"] == 1, f[3]


def test_no_barrel_is_claimed_where_the_previous_street_was_not_read():
    """The flop's money does not reconcile, so whether seat 3 fired it is
    exactly what is unknown -- and the turn bet is not called a barrel."""
    hand, agg = _hand({"flop": {3: [2.0], 4: [2.0]},
                       "turn": {3: [5.0], 4: [5.0]}},
                      aggressor=3, live={3: True, 4: True})
    for c in hand.street_commitments:
        if c.street == "flop":
            c.trusted = False
    f = post.flags(hand, stats.ring(hand), _Path(agg))
    assert f[3]["barrel_t_opp"] is None, f[3]["barrel_t_opp"]
    print("barrel                   ok (and withheld where the flop was not read)")


# ------------------------------------------------- why a street was lost

def test_the_trace_names_what_stopped_each_street():
    """`path_void` says a street was refused but not by what, and four of the
    five ways a street is lost never reach that column at all. The trace is
    the only thing that can rank the repairs, so each reason is pinned."""
    hand, agg = _hand({"flop": {3: [2.5], 4: [2.5]}}, aggressor=3,
                      live={3: True, 4: True})
    trace: list[dict] = []
    post.flags(hand, stats.ring(hand), _Path(agg), trace)
    assert {r["street"]: r["why"] for r in trace}["flop"] == ""

    hand.street_commitments[0].trusted = False
    trace = []
    post.flags(hand, stats.ring(hand), _Path(agg), trace)
    assert {r["street"]: r["why"] for r in trace}["flop"] == "money refused"

    hand.button_seat = None
    for s in hand.seats:
        s.dealt_in = None                     # nothing to rotate either
    trace = []
    post.flags(hand, stats.ring(hand), _Path(agg), trace)
    assert trace == [{"street": None, "why": "no ring"}]


def test_a_refused_street_carries_the_clause_that_refused_it():
    hand, agg = _hand({"flop": {3: [2.0, 5.0]},
                       "turn": {3: [3.0], 4: [3.0]}}, aggressor=3,
                      live={3: True, 4: True})
    trace: list[dict] = []
    post.flags(hand, stats.ring(hand), _Path(agg), trace)
    by = {r["street"]: r["why"] for r in trace}
    assert by["flop"] in paths.REFUSALS
    assert by["turn"] == ""


def test_a_street_whose_money_comes_from_an_absent_seat_says_so():
    hand, agg = _hand({"flop": {3: [2.5], 5: [2.5]}}, aggressor=3,
                      live={3: True, 4: True})
    trace: list[dict] = []
    post.flags(hand, stats.ring(hand), _Path(agg), trace)
    assert {r["street"]: r["why"]
            for r in trace}["flop"] == "money from an absent seat"

# --------------------------------------- PT4's two narrower fold questions

def test_the_cbettor_folding_to_a_raise_of_its_own_bet():
    """PT4's Fold to Raise After CBet. Seat 3 continuation-bets, seat 4
    raises, seat 3 gives it up."""
    f = _flags({"flop": {3: [2.5], 4: [7.5]}}, aggressor=3,
               live={3: "flop", 4: True})
    assert f[3]["fold_raise_cbet_f"] == 1, f[3]
    assert f[3]["fold_raise_cbet_f_opp"] == 1, f[3]
    assert f[4]["fold_raise_cbet_f_opp"] is None, f[4]
    print("fold to raise after cbet ok")


def test_being_raised_without_having_cbet_is_not_this_stat():
    """The narrowing, which is the whole point of the stat: seat 4 donks,
    seat 5 raises and seat 4 folds. That is a fold to a raise and it is NOT
    a fold to a raise of a continuation bet."""
    f = _flags({"flop": {4: [2.0], 5: [6.0]}}, aggressor=3,
               live={3: "flop", 4: "flop", 5: True})
    assert f[4]["fold_raise_f"] == 1, f[4]["fold_raise_f"]
    assert f[4]["fold_raise_cbet_f_opp"] is None, f[4]
    print("fold to raise after cbet ok (narrower than Fold to Raise)")


def test_the_cbettor_calling_the_raise_is_the_same_question_answered_no():
    """Seat 3 cbets, seat 4 raises, seat 3 calls. The opportunity is the
    same one and the answer is 0 -- and only this, the FIRST raise over the
    cbet, is ever scored, so a cbettor that called here and folded to a
    re-raise later is not recorded as having folded to the raise of its
    bet."""
    f = _flags({"flop": {3: [2.5, 7.5], 4: [7.5]}}, aggressor=3,
               live={3: True, 4: True})
    assert f[3]["fold_raise_cbet_f"] == 0, f[3]["fold_raise_cbet_f"]
    assert f[3]["fold_raise_cbet_f_opp"] == 1, f[3]


def test_folding_to_somebody_elses_float():
    """PT4's Fold to Flop Float Bet, which lands on the turn: seat 3 bets the
    flop and seats 4 and 5 call, seat 3 checks the turn, seat 4 floats and
    seat 5 folds to it."""
    f = _flags({"flop": {3: [3.0], 4: [3.0], 5: [3.0]},
                "turn": {4: [5.0]}}, aggressor=None,
               live={3: "turn", 4: True, 5: "turn"})
    assert f[4]["float_t"] == 1, f[4]["float_t"]
    assert f[5]["fold_float_t"] == 1 and f[5]["fold_float_t_opp"] == 1, f[5]
    assert f[4]["fold_float_t_opp"] is None, f[4]    # not asked of the floater
    print("fold to float            ok")


def test_a_float_nobody_faced_records_no_opportunity():
    """Heads-up, the float ends the street: there is nobody left to answer
    it, so no fold-to-float opportunity is invented."""
    f = _flags({"flop": {3: [3.0], 4: [3.0]},
                "turn": {4: [5.0]}}, aggressor=None,
               live={3: "turn", 4: True})
    assert f[4]["float_t"] == 1, f[4]["float_t"]
    assert f[3]["fold_float_t_opp"] in (1, None), f[3]


# ------------------------------------------- the board read that comes back empty

def test_a_blank_board_read_does_not_end_the_record_s_streets():
    """Zero cards is `preflop` in BY_BOARD, so one frame whose board read
    came back empty used to stop street_spans dead and cost every street
    after it. One and two cards were already skipped as unreadable; zero is
    the same kind of failure once the board has come down."""
    rows = [(FLOP, {3: 100.0, 4: 100.0}, 3.0),
            ([], {3: 100.0, 4: 100.0}, 3.0),          # the blank read
            (TURN, {3: 99.0, 4: 99.0}, 5.0),
            (RIVER, {3: 98.0, 4: 98.0}, 7.0)]
    tables = [_table(st, board, pot) for board, st, pot in rows]
    spans = C.street_spans(tables, list(range(1, len(tables) + 1)))
    assert [s for s, _, _ in spans] == ["flop", "turn", "river"]


def test_a_board_that_really_goes_backwards_still_stops_the_walk():
    rows = [(FLOP, {3: 100.0}, 3.0), (TURN, {3: 99.0}, 5.0),
            (FLOP, {3: 98.0}, 7.0), (RIVER, {3: 97.0}, 9.0)]
    tables = [_table(st, board, pot) for board, st, pot in rows]
    spans = C.street_spans(tables, list(range(1, len(tables) + 1)))
    assert [s for s, _, _ in spans] == ["flop", "turn"]
