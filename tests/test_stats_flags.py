"""The per-hand-per-player stat flags: PT3's flag model over what we witness.

What matters in here is not arithmetic, it is the three-state discipline.
Every one of these tests exists because coercing "could not be observed" to
"did not happen" is the specific bias CLAUDE.md warns about, and it is
invisible once it is in a denominator.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import stats
from railbird.model import Action, Hand, Seat, TableId

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(seats, *, button=None, board=(), actions=()):
    return Hand(hand_id="h1", video_id="v", table_session_id="s", table=TABLE,
                frame_start=0, frame_end=9, max_seats=9, button_seat=button,
                board=list(board), seats=seats, actions=list(actions))


def _seat(n, **kw):
    kw.setdefault("dealt_in", True)
    return Seat(seat=n, **kw)


def _by_seat(hand):
    return {r["seat"]: r for r in stats.rows(hand)}


def test_position_is_seats_off_the_button_over_the_dealt_ring():
    """Not off max_seats -- an empty chair is not a position.

    At a nine-handed table with three sitting out the cutoff is not seat
    `button - 1`, and counting it that way would put hands in the wrong
    position bucket, which is worse than blurring them.
    """
    # Five dealt, four empty chairs. Seat indices run clockwise from the
    # hero's bottom-centre chair, and action also runs clockwise, so the
    # dealt seats ascending from the button ARE the order of action.
    hand = _hand([_seat(0), _seat(2), _seat(4), _seat(5), _seat(7)], button=2)
    pos = {s: r["position"] for s, r in _by_seat(hand).items()}
    assert pos == {
        2: 0,                        # button
        4: stats.SB_POSITION,        # next clockwise
        5: stats.BB_POSITION,
        7: 2,                        # ...and the rest counted back to the button
        0: 1,                        # cutoff: acts immediately before the button
    }
    assert all(r["n_dealt"] == 5 for r in _by_seat(hand).values())


def test_no_button_means_no_position_rather_than_a_guess():
    """A wrong button shifts EVERY position in the hand by one.

    Its documented failure is a single-frame excursion to a neighbouring seat
    and that rate is not measured, so a button that is not in the dealt ring
    buys nothing: the hand yields no positions at all.
    """
    seats = [_seat(0), _seat(1), _seat(2), _seat(3)]
    assert all(r["position"] is None
               for r in _by_seat(_hand(seats, button=None)).values())
    # A button on a seat that was not dealt in is exactly as untrustworthy.
    off_ring = _hand(seats + [_seat(6, dealt_in=False)], button=6)
    assert all(r["position"] is None for r in _by_seat(off_ring).values())


def test_a_seat_waiting_for_the_blinds_is_not_in_any_denominator():
    """dealt_in False is not a fold, and dealt_in None is not a zero.

    A player who sits down mid-orbit was never asked to act. Counting the
    hand as one they declined to play puts a hand in their VPIP denominator
    that they were never offered.
    """
    hand = _hand([_seat(0), _seat(3, dealt_in=False), _seat(5, dealt_in=None)])
    rows = _by_seat(hand)
    for seat in (3, 5):
        assert rows[seat]["vpip"] is None and rows[seat]["vpip_opp"] is None
        assert rows[seat]["pfr"] is None and rows[seat]["pfr_opp"] is None
    assert rows[0]["vpip_opp"] == 1
    assert rows[0]["n_dealt"] == 1


def test_holding_cards_on_the_flop_is_money_in_for_everyone_but_the_bb():
    """A rule of poker, not a heuristic -- and reported as its own number.

    Nobody sees a flop for free except the big blind in an unraised pot, so a
    seat that held cards on the flop put money in voluntarily whatever the CV
    managed to read off the felt. The big blind is the one seat where that
    inference is wrong, and it must not fire there.
    """
    #        button    SB        BB        cutoff
    seats = [_seat(2), _seat(4, saw_flop=True), _seat(5, saw_flop=True),
             _seat(0, saw_flop=True)]
    rows = _by_seat(_hand(seats, button=2, board=["As", "Kd", "2c"]))

    assert rows[4]["position"] == stats.SB_POSITION
    assert rows[4]["vpip"] == 1 and rows[4]["vpip_inferred"] == 1, \
        "the small blind has to complete; seeing a flop is voluntary money"
    assert rows[0]["vpip"] == 1 and rows[0]["vpip_inferred"] == 1

    assert rows[5]["position"] == stats.BB_POSITION
    assert rows[5]["vpip"] == 0, "the big blind checks an unraised pot for free"
    assert rows[5]["vpip_inferred"] == 0

    # Nothing is inferred without a trustworthy button, because the exception
    # is a POSITION and there is no way to tell who the big blind was.
    blind = _by_seat(_hand([_seat(4, saw_flop=True)], button=None))
    assert blind[4]["vpip"] == 0 and blind[4]["vpip_inferred"] == 0

    # A read action is counted as a read action, not as an inference.
    acted = _by_seat(_hand(
        [_seat(2), _seat(4, saw_flop=True), _seat(5, saw_flop=True), _seat(0)],
        button=2, board=["As", "Kd", "2c"],
        actions=[Action(street="preflop", seq=0, seat=5, kind="call",
                        amount=1.0)]))
    assert acted[5]["vpip"] == 1 and acted[5]["vpip_inferred"] == 0


def test_a_hand_that_ended_on_the_flop_did_not_fold_the_whole_field():
    """Fold Flop is gated on the board REACHING the turn.

    Without that gate every player still in when a hand ended on the flop
    scores as having folded it, which is everyone, and Fold Flop becomes
    100% on precisely the hands where nobody folded at all.
    """
    on_flop = _by_seat(_hand([_seat(0, saw_flop=True, saw_turn=False)],
                             board=["As", "Kd", "2c"]))
    assert on_flop[0]["fold_flop"] is None, "the turn never came"
    assert on_flop[0]["fold_flop_opp"] is None

    # Board reached the turn, and this seat was gone by then.
    folded = _by_seat(_hand([_seat(0, saw_flop=True, saw_turn=False)],
                            board=["As", "Kd", "2c", "7h"]))
    assert folded[0]["fold_flop"] == 1 and folded[0]["fold_flop_opp"] == 1

    stayed = _by_seat(_hand([_seat(0, saw_flop=True, saw_turn=True)],
                            board=["As", "Kd", "2c", "7h"]))
    assert stayed[0]["fold_flop"] == 0 and stayed[0]["fold_flop_opp"] == 1


def test_an_unobserved_street_is_null_on_both_halves_of_the_ratio():
    """None is a third value and has to stay one.

    If an unreadable flop arrived as 0 it would say the player folded a street
    nobody watched -- and it would sit in the denominator of every rate built
    on `saw the flop`, which is most of the battery.
    """
    rows = _by_seat(_hand([_seat(0, saw_flop=None, saw_turn=None,
                                 saw_river=None, saw_showdown=None)],
                          board=["As", "Kd", "2c", "7h", "9s"]))
    r = rows[0]
    assert r["saw_flop"] is None and r["saw_showdown"] is None
    assert r["wtsd"] is None and r["wtsd_opp"] is None
    for street in ("flop", "turn", "river"):
        assert r[f"fold_{street}"] is None
        assert r[f"fold_{street}_opp"] is None
    # The hand was still dealt, so VPIP is a real zero, not an unknown.
    assert r["vpip"] == 0 and r["vpip_opp"] == 1


def test_wtsd_is_showdowns_over_flops_seen_not_over_hands_dealt():
    board = ["As", "Kd", "2c", "7h", "9s"]
    rows = _by_seat(_hand([
        _seat(0, saw_flop=True, saw_river=True, saw_showdown=True),
        _seat(1, saw_flop=True, saw_river=False, saw_showdown=False),
        _seat(2, saw_flop=False, saw_showdown=False),
    ], board=board))
    assert (rows[0]["wtsd"], rows[0]["wtsd_opp"]) == (1, 1)
    assert (rows[1]["wtsd"], rows[1]["wtsd_opp"]) == (0, 1)
    # Never saw a flop: not in the denominator at all.
    assert (rows[2]["wtsd"], rows[2]["wtsd_opp"]) == (0, 0)


def test_action_counts_are_per_street_and_count_only_what_was_seen():
    """A lower bound by construction, and never silently promoted.

    An all-in IS a bet or a raise, but which one is not recorded, so it is not
    added to either count -- inventing the distinction to make a count look
    complete is how a biased aggression ratio gets built.
    """
    hand = _hand([_seat(0)], actions=[
        Action(street="preflop", seq=0, seat=0, kind="raise", amount=3.0),
        Action(street="preflop", seq=1, seat=0, kind="raise", amount=9.0),
        Action(street="flop", seq=2, seat=0, kind="bet", amount=5.0),
        Action(street="flop", seq=3, seat=0, kind="allin", amount=90.0),
        Action(street="turn", seq=4, seat=1, kind="bet", amount=5.0),
    ])
    r = _by_seat(hand)[0]
    assert r["cnt_p_raise"] == 2 and r["cnt_p_bet"] == 0
    assert r["cnt_f_bet"] == 1
    assert r["cnt_f_raise"] == 0, "an all-in was promoted to a raise"
    assert r["cnt_t_bet"] == 0, "another seat's action was counted"


def test_gate_c_columns_exist_and_stay_empty():
    """There is no pot attribution anywhere in this system.

    The columns are present so the absence is visible in the schema rather
    than being a thing nobody wrote down. If one of them ever arrives
    populated, a detector was built and this test is the place to say so.
    """
    r = _by_seat(_hand([_seat(0)]))[0]
    assert r["amount_won"] is None
    assert r["amount_blind"] is None
    assert r["rake"] is None


def test_every_declared_column_is_filled_for_every_seat():
    """The loader inserts by COLUMNS, so a key missing from a row is a crash
    at load time on a corpus, not here. Pin it here instead."""
    for r in stats.rows(_hand([_seat(0), _seat(3, dealt_in=False)], button=0)):
        assert set(r) == set(stats.COLUMNS), set(r) ^ set(stats.COLUMNS)


def test_a_full_ring_gets_positions_like_any_other():
    """Nine dealt at a nine-max table is the commonest hand there is.

    The guard against an impossible ring read `> BB_POSITION` and so refused
    every full ring -- 62 of 108 hands on two videos, all of them nine dealt
    at nine-max, which took position coverage down to 24% of dealt seat-hands
    from the 84% it should be. A ring of n produces non-blind positions from
    n - 3 down to 1, so nothing can collide with the big blind's pinned 8
    until eleven are dealt.
    """
    seats = [_seat(n) for n in range(1, 10)]
    pos = stats.positions(_hand(seats, button=1))
    assert pos[1] == 0, pos                      # button
    assert pos[2] == stats.SB_POSITION, pos
    assert pos[3] == stats.BB_POSITION, pos
    # then under the gun round to the cutoff, which at nine-handed is 6 down
    # to 1 -- never 8 or 9, so no blind number is reachable
    assert [pos[n] for n in range(4, 10)] == [6, 5, 4, 3, 2, 1], pos
    assert sorted(v for v in pos.values()) == [0, 1, 2, 3, 4, 5, 6, 8, 9]

    # Eleven dealt is where a non-blind position WOULD collide with the big
    # blind, and that is where it must refuse.
    big = [_seat(n) for n in range(1, 12)]
    assert set(stats.positions(
        _hand(big, button=1)).values()) == {None}, "eleven must refuse"


def test_a_button_its_neighbours_contradict_positions_nobody():
    """The button advances exactly one occupied seat per hand, so consecutive
    hands audit each other with no ground truth. 66 of 92 adjacent pairs step
    by one; 15 do not move at all, which no two real hands do. The hand
    tracker._audit_buttons flags for it keeps its actions and loses its
    positions -- a suspect button swaps position buckets rather than blurring
    them."""
    from railbird.model import Occlusion

    seats = [_seat(n) for n in range(1, 10)]
    h = _hand(seats, button=1)
    assert stats.positions(h)[1] == 0

    h.occlusions.append(Occlusion(
        frame_start=0, frame_end=9, region="button",
        cause="contradictory record", cost="button read as seat 1, which is "
        "not one seat on from the hand before", breaks="position"))
    assert set(stats.positions(h).values()) == {None}, stats.positions(h)
    # ...but the hand still reports its own betting.
    rows = _by_seat(h)
    assert rows[1]["vpip_opp"] == 1, rows[1]
