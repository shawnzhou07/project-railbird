"""Pot attribution from stack deltas across the hand boundary (Gate C).

The thing under test is not the arithmetic -- a subtraction is a subtraction
-- it is what the module REFUSES. Every check here exists because a stack
that rises looks the same whether it was paid a pot, topped up, rebought or
simply misread, and a win rate built on the wrong one of those is worse than
no win rate.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import pots
from railbird.db import stats
from railbird.model import Hand, Seat, TableId

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(stacks, *, pot=None, frame=0, ids=None, dealt=None, **kw):
    """One hand, given {seat: opening stack in BB}."""
    ids = ids or {}
    seats = [Seat(seat=n, stack=v, stack_confidence=1.0,
                  player_id=ids.get(n),
                  dealt_in=(dealt.get(n, True) if dealt else True),
                  **kw)
             for n, v in sorted(stacks.items())]
    return Hand(hand_id=f"h{frame}", video_id="v", table_session_id="s",
                table=TABLE, frame_start=frame, frame_end=frame + 9,
                max_seats=9, pot=pot, seats=seats)


def _pair(before, after, **kw):
    a, b = _hand(before, frame=0, **kw), _hand(after, frame=10)
    pots.attribute([a, b])
    return a.pot_result


# The margin: one big blind for the blind phase, plus the ante (0.10/0.50 of
# a big blind here), plus the read granularity.
MARGIN = 1.0 + 0.2 + 0.1


def test_the_seat_whose_stack_rose_won_the_pot():
    # Three seats put in 5 each; seat 1 takes the 15 less a small rake.
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 95, 1: 110, 2: 95}, pot=15)
    assert r.trusted
    assert r.winner_seats == [1]
    assert r.net(1) == 10
    assert r.net(0) == -5


def test_a_rebuy_is_refused_rather_than_counted_as_a_pot():
    """The whole point of the conservation check.

    Seat 2 lost its 10 and bought another 30 back -- a rise smaller than the
    pot, so the won-more-than-the-pot check lets it through and only the
    conservation check catches it. Nothing in the hand's own frames
    distinguishes it from a pot, and counting it would hand one player a win
    rate nobody has.
    """
    r = _pair({0: 100, 1: 100, 2: 10},
              {0: 85, 1: 115, 2: 30}, pot=30)
    assert not r.trusted
    assert "sum" in r.basis
    # The nets are still recorded. Refusing to attribute is not refusing to
    # write down what was read -- that is the occlusion rule applied to money.
    assert r.net(2) == 20


def test_a_rise_bigger_than_the_pot_is_not_a_pot():
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 95, 1: 160, 2: 45}, pot=15)
    assert not r.trusted
    assert "top-up or a misread" in r.basis


def test_a_seat_that_did_not_pair_is_refused_by_the_money_not_by_a_veto():
    """A seat missing from the next hand could be the one that won it, and the
    arithmetic says so better than a veto on the hole did.

    Seat 2 was in for 5 and left; without it the nets sum to +5, which no
    raked pot can produce. The hand is refused, and it is refused by the check
    that can name the reason rather than by the fact of the hole."""
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 95, 1: 110}, pot=15)
    assert not r.trusted
    assert r.unreadable_seats == [2]
    assert "sum to +5" in r.basis


def test_a_hole_whose_money_conserves_without_it_is_attributed():
    """The other side of the same rule: seat 2 did not pair, and the seats
    that did account for the whole pot between them. An unread seat that can
    be shown to have been in for nothing is a seat that folded, which is what
    most seats do, and refusing the hand for it threw away 257 of 1379 clean
    hands."""
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 95, 1: 105}, pot=10)
    assert r.unreadable_seats == [2]
    assert r.trusted
    assert r.winner_seats == [1]
    assert "did not pair" in r.basis and "in for nothing" in r.basis


def test_a_new_occupant_in_the_same_chair_is_not_a_winner():
    a = _hand({0: 100, 1: 100}, pot=15, ids={0: "p0", 1: "p1"})
    b = _hand({0: 95, 1: 400}, frame=10, ids={0: "p0", 1: "SOMEONE-ELSE"})
    pots.attribute([a, b])
    assert a.pot_result.unreadable_seats == [1]
    assert not a.pot_result.trusted


def test_a_pot_smaller_than_the_blind_phase_margin_is_refused():
    """A walked big blind rises by one small blind, which is inside the
    ambiguity about whether a stack was read before or after the blinds went
    up. There is no honest way to call it, so nobody is scored."""
    r = _pair({0: 100, 1: 100}, {0: 99.5, 1: 100.5}, pot=1.5)
    assert not r.trusted
    assert "margin" in r.basis
    assert r.winner_seats == []


def test_a_chopped_pot_has_two_winners():
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 90, 1: 105, 2: 105}, pot=30)
    assert r.trusted
    assert r.winner_seats == [1, 2]
    assert "split" in r.basis


def test_the_last_hand_of_a_session_gets_no_attribution():
    a, b = _hand({0: 100}, frame=0), _hand({0: 100}, frame=10)
    pots.attribute([a, b])
    assert a.pot_result is not None
    assert b.pot_result is None


def test_an_unread_pot_blocks_the_checks_rather_than_skipping_them():
    r = _pair({0: 100, 1: 100}, {0: 90, 1: 110})
    assert not r.trusted
    assert "pot was never read" in r.basis


def test_a_seat_waiting_for_the_blinds_is_not_part_of_the_hand():
    """dealt_in False is not a player who lost nothing -- they were never in
    the hand, so their stack is not evidence about this pot either way."""
    r = _pair({0: 100, 1: 100, 2: 100},
              {0: 90, 1: 110, 2: 100}, pot=20,
              dealt={2: False})
    assert r.trusted
    assert [n.seat for n in r.nets] == [0, 1]


def test_the_margin_is_a_blind_plus_the_ante():
    assert pots.margin(_hand({0: 100})) == MARGIN


# --- the flags the battery reads ------------------------------------------

def _flags(before, after, **kw):
    a, b = _hand(before, frame=0, **kw), _hand(after, frame=10)
    pots.attribute([a, b])
    return {r["seat"]: r for r in stats.rows(a)}


def test_the_flags_follow_the_attribution():
    rows = _flags({0: 100, 1: 100}, {0: 90, 1: 110}, pot=20,
                  saw_flop=True, saw_showdown=True)
    assert rows[1]["won_hand"] == 1 and rows[1]["won_hand_opp"] == 1
    assert rows[0]["won_hand"] == 0 and rows[0]["won_hand_opp"] == 1
    assert rows[1]["amount_won"] == 10 and rows[0]["amount_won"] == -10
    # W$SD and W$WSF are the same flag against the narrower denominators.
    assert rows[1]["won_sd"] == 1 and rows[1]["won_wsf"] == 1
    assert rows[0]["won_sd"] == 0 and rows[0]["won_wsf"] == 0


def test_an_untrusted_hand_scores_nobody():
    """Not a zero. A hand whose stacks did not conserve has one wrong read
    and no way to say whose, so it must not reach a denominator."""
    rows = _flags({0: 100, 1: 100}, {0: 90, 1: 200}, pot=20)
    for r in rows.values():
        assert r["won_hand"] is None
        assert r["won_hand_opp"] is None
        assert r["amount_won"] is None


def test_a_street_nobody_watched_is_not_a_lost_showdown():
    """saw_showdown None means the street was not observed. W$SD must be
    None there, never 0 -- the bias docs/stats.md exists to prevent."""
    rows = _flags({0: 100, 1: 100}, {0: 90, 1: 110}, pot=20,
                  saw_flop=True, saw_showdown=None)
    assert rows[1]["won_hand"] == 1
    assert rows[1]["won_sd"] is None and rows[1]["won_sd_opp"] is None
    assert rows[1]["won_wsf"] == 1


def test_a_seat_that_folded_preflop_has_no_showdown_opportunity():
    rows = _flags({0: 100, 1: 100}, {0: 90, 1: 110}, pot=20,
                  saw_flop=False, saw_showdown=False)
    assert rows[0]["won_hand"] == 0
    assert rows[0]["won_wsf"] is None and rows[0]["won_wsf_opp"] is None
