"""The preflop ladder flags: RFI and 3Bet.

Two things are being defended in here and only one of them is arithmetic.

The first is the refusals. Every one of these flags is None unless the money
reconciled, the button was corroborated and the rung naming a raiser was
unshared, and a test that only checked the happy path would not notice the day
one of those gates stops holding -- it would just see the numbers get bigger.

The second is the denominators. The opportunity halves are derived from the
betting ORDER, which is the rules of poker rather than something the CV saw,
and that is what makes these stats defensible at all: a seat that folded to an
open is in the 3bet denominator, and if it ever stops being there the number
silently inflates.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import ladder, stats
from railbird.model import Commitments, Hand, Seat, SeatCommitment, TableId

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)

# Nine dealt, button at seat 0. Seat indices run clockwise from the hero's
# chair, so the preflop order is seats 3..8 then 0, then the blinds 1 and 2.
BUTTON = 0
SEATS = list(range(9))
ORDER = [3, 4, 5, 6, 7, 8, 0, 1, 2]     # UTG .. CO, BTN, SB, BB


def _money(amounts, *, frames=None, trusted=True):
    """Commitments as the stack channel hands them over: falls and frames.

    `commitments._ladder` is deliberately NOT run over these. Its rungs are
    built from stack falls, which splits a blind onto a level of its own, and
    ladder.py rebuilds the levels from totals for exactly that reason -- so a
    fixture that pre-filled them would be testing the wrong ladder.
    """
    frames = frames or {}
    return Commitments(
        seats=[SeatCommitment(seat=s, amount=a, settled_frame=frames.get(s))
               for s, a in amounts.items()],
        trusted=trusted)


def _hand(amounts, *, button=BUTTON, frames=None, trusted=True, dealt=SEATS):
    return Hand(hand_id="h1", video_id="v", table_session_id="s", table=TABLE,
                frame_start=0, frame_end=9, max_seats=9, button_seat=button,
                seats=[Seat(seat=n, dealt_in=True) for n in dealt],
                commitments=_money(amounts, frames=frames, trusted=trusted))


def _flags(hand):
    """Both inputs come from stats.py: the betting order and the ladder of
    TOTAL commitments, blinds added back."""
    pos = stats.positions(hand)
    return ladder.flags(hand, stats.action_order(hand),
                        stats._ladder(hand, pos), pos)


def _rungs(hand):
    """How many voluntary rungs ladder.py reads in a hand, over totals."""
    lad = stats._ladder(hand, stats.positions(hand))
    return len(ladder._voluntary(lad["totals"]))


def _blinds(extra=None):
    """Everyone folded and the blinds posted, as the stack channel sees it.

    These are stack FALLS over the preflop span, not totals: the blinds are
    already up when the span opens, so a blind that folds falls zero and a big
    blind that calls an open to 2.5 falls 1.5. `stats._ladder` adds the posted
    blind back, and every rule in ladder.py works on the total -- which is the
    whole reason these fixtures look lopsided.
    """
    out = {s: 0.0 for s in SEATS}
    out.update(extra or {})
    return out


def test_the_preflop_order_is_utg_first_and_the_blinds_last():
    """Everything in this module is a walk over this list, so pin it.

    The blinds act last on the first lap because their money is already up,
    and under the gun is the seat after the big blind -- not the seat after
    the button.
    """
    assert stats.action_order(_hand(_blinds())) == ORDER


def test_an_uncalled_open_is_an_rfi_for_the_raiser_and_a_pass_for_the_rest():
    # Seat 7 opens to 2.5 and takes it down: alone on the rung, so the money
    # channel can say whose raise it was without any timing.
    f = _flags(_hand(_blinds({7: 2.5})))
    assert [f[s]["rfi_opp"] for s in ORDER] == [1, 1, 1, 1, 1, None, None,
                                                None, None]
    assert [f[s]["rfi"] for s in ORDER] == [0, 0, 0, 0, 1, None, None,
                                            None, None]


def test_a_limp_closes_the_first_in_window_for_everyone_behind_it():
    """A raise over a limper is not a raise FIRST in.

    The limper itself had the chance and declined it, so it keeps a 0 over a
    1. The seats behind it have no opportunity at all, which is None rather
    than a 0 -- counting them as having passed on an RFI they were never
    offered is the denominator bias the whole flag model exists to avoid.
    """
    f = _flags(_hand(_blinds({4: 1.0, 6: 1.0})))
    assert (f[3]["rfi"], f[3]["rfi_opp"]) == (0, 1)
    assert (f[4]["rfi"], f[4]["rfi_opp"]) == (0, 1)      # the limper
    assert all(f[s]["rfi_opp"] is None for s in (5, 6, 7, 8, 0, 1, 2))


def test_the_3bet_denominator_holds_the_seats_that_folded_to_the_open():
    """The audience of the open, which is the betting order and not a read.

    Seat 3 opens, the big blind 3bets, seat 3 folds. Everyone between them
    passed on a 3bet whether or not a single action of theirs was witnessed,
    and the small blind -- who folded with nothing in -- is in that count.
    """
    # Seat 2 is the big blind, so a 3bet to 10 is a fall of 9.
    f = _flags(_hand(_blinds({3: 3.0, 2: 9.0}), frames={3: 10, 2: 20}))
    assert f[2]["p_3bet"] == 1                   # the big blind 3bet it
    for s in (4, 5, 6, 7, 8, 0, 1):
        assert (f[s]["p_3bet"], f[s]["p_3bet_opp"]) == (0, 1)
    # The opener is not in its own audience, and nothing behind the 3bet is
    # facing a 3bet any more -- the next raise there would be a 4bet.
    assert f[3]["p_3bet_opp"] is None


def test_the_3bet_opportunity_records_who_opened():
    """PT4's 3Bet VS Position needs the OPENER's position on every seat-hand
    that faced the open. Seat 3 opens and the big blind 3bets; every seat in
    that audience carries seat 3's position, and the opener itself -- which
    had no opportunity -- carries none."""
    hand = _hand(_blinds({3: 3.0, 2: 9.0}), frames={3: 10, 2: 20})
    f = _flags(hand)
    opener = stats.positions(hand)[3]
    for s in (2, 4, 5, 6, 7, 8, 0, 1):
        assert f[s]["p_3bet_vs"] == opener, (s, f[s]["p_3bet_vs"], opener)
    assert f[3]["p_3bet_vs"] is None


def test_one_raise_is_a_zero_for_the_audience_not_an_absence():
    f = _flags(_hand(_blinds({7: 2.5, 2: 1.5}), frames={7: 10, 2: 20}))
    assert (f[0]["p_3bet"], f[0]["p_3bet_opp"]) == (0, 1)
    assert (f[1]["p_3bet"], f[1]["p_3bet_opp"]) == (0, 1)


def test_a_called_open_is_placed_by_timing_and_says_so():
    """The gate is per rung, and the open is the rung that can bear timing.

    Seat 7 and seat 2 both end on 2.5, so one raised and the other called;
    the money channel names seat 7 because its stack moved first. That basis
    is 11 right in 13 for an opener, which is the only reason it is taken --
    and every seat-hand resting on it is marked, so the page can say how much
    of the number it is holding up.
    """
    h = _hand(_blinds({7: 2.5, 2: 1.5}), frames={7: 10, 2: 20})
    f = _flags(h)
    assert (f[7]["rfi"], f[7]["rfi_opp"]) == (1, 1)
    assert f[7]["open_from_timing"] == 1
    assert f[0]["open_from_timing"] == 1         # carries a 3bet opportunity
    # Gating the open on `sole` as well was tried and is not viable: it keeps
    # only the opens nobody called, which is not a sample of anything.
    assert all(f[s]["open_from_timing"] in (0, 1) or
               all(f[s][k] is None for k in ladder.FLAGS) for s in SEATS)


def test_a_3bettor_that_cannot_be_named_voids_the_hand_and_says_so():
    """Zeroes would deny a 3bet that demonstrably happened.

    Seat 8 3bets to 10 and seat 5 calls, so the rung holds two seats and
    neither is the opener -- rule 2 cannot help and timing is all that is
    left, at 2 right in 4. The hand contributes no 3bet rate at all, and
    carries `p_3bet_void` so the page can say the rate is a lower bound and
    by how many hands.
    """
    h = _hand(_blinds({3: 3.0, 8: 10.0, 5: 10.0}),
              frames={3: 10, 8: 20, 5: 25})
    assert _rungs(h) == 2
    f = _flags(h)
    assert all(f[s]["p_3bet"] is None and f[s]["p_3bet_opp"] is None
               for s in SEATS)
    assert all(f[s]["p_3bet_void"] == 1 for s in SEATS)
    # And RFI goes with it: the opener may be either seat on the top rung or
    # the one on the rung below, which is three candidates and no rule.
    assert all(f[s]["rfi_opp"] is None for s in SEATS)


def test_an_unshared_3bet_pins_the_opener_to_the_rung_below_it():
    """The second readable shape, and the only one that scores a 3bet.

    Seat 3 opens to 3, seat 5 calls, seat 8 3bets to 10 and takes it down.
    Seat 8 is alone on the top rung so the 3bet is theirs by rule; and
    because the rung above the open holds nobody but seat 8, the opener
    cannot have moved up off the open rung -- it is seat 3 or seat 5, and
    whose stack moved first decides, which is marked.
    """
    f = _flags(_hand(_blinds({3: 3.0, 5: 3.0, 8: 10.0}),
                     frames={3: 10, 5: 15, 8: 20}))
    assert f[8]["p_3bet"] == 1
    assert f[8]["p_3bet_void"] == 0
    assert (f[3]["rfi"], f[3]["rfi_opp"]) == (1, 1)
    assert f[3]["open_from_timing"] == 1         # seat 5 was on that rung too
    assert (f[6]["p_3bet"], f[6]["p_3bet_opp"]) == (0, 1)
    assert f[3]["p_3bet_opp"] is None            # the opener is not the audience


def test_a_raiser_that_moved_up_a_rung_reads_as_a_limped_pot():
    """The one place these flags can be WRONG rather than absent.

    Two hands that the final amounts cannot tell apart:

        seat 3 limps, seat 6 raises to 10, seat 3 calls
        seat 3 opens to 3, seat 6 3bets to 10, seat 3 calls

    Both leave seats 3 and 6 on 10 and nothing on 3, so both read as one
    voluntary rung. Under the first reading seat 6's raise is over a limper
    and is no RFI, which is what is scored; under the second, seat 3 opened
    and the flag misses it. The money cannot separate them, so this is a
    known undercount of RFI on open-3bet-call hands rather than something a
    gate can refuse -- see the note in battery.py.
    """
    h = _hand(_blinds({3: 10.0, 6: 10.0}), frames={3: 25, 6: 20})
    assert _rungs(h) == 1
    f = _flags(h)
    assert (f[3]["rfi"], f[3]["rfi_opp"]) == (0, 1)   # read as the limper
    assert f[6]["rfi_opp"] is None                   # raised over a limper


def test_money_that_did_not_reconcile_with_the_pot_yields_nothing():
    """A summed check cannot say WHICH seat is wrong, so no seat is scored."""
    f = _flags(_hand(_blinds({7: 2.5}), trusted=False))
    assert all(v is None for r in f.values() for v in r.values())


def test_a_doubtful_button_yields_nothing():
    """Every flag here is a walk over the betting order, and the order is a
    walk from the button. A button one chair out does not blur these, it
    reassigns them."""
    f = _flags(_hand(_blinds({7: 2.5}), button=None))
    assert all(v is None for r in f.values() for v in r.values())


def test_a_4bet_is_refused_outright():
    """Three voluntary rungs open a third lap, where a seat can face two
    raises before acting and the final amount stops saying which it folded
    to. Refused rather than approximated."""
    h = _hand(_blinds({3: 3.0, 5: 10.0, 8: 28.0}),
              frames={3: 10, 5: 20, 8: 30})
    assert _rungs(h) == 3
    f = _flags(h)
    assert all(v is None for r in f.values() for v in r.values())


def test_the_flags_reach_the_row_the_database_is_loaded_from():
    """stats.rows is what the loader writes, so the wiring is part of the
    contract. A seat never dealt in carries the flags as None."""
    h = _hand(_blinds({7: 2.5}), dealt=SEATS)
    h.seats.append(Seat(seat=5, dealt_in=False))
    h.seats = [s for s in h.seats if not (s.seat == 5 and s.dealt_in)]
    rows = {r["seat"]: r for r in stats.rows(h)}
    assert rows[7]["rfi"] == 1
    assert rows[5]["rfi_opp"] is None and rows[5]["rfi"] is None
    assert all(k in rows[7] for k in ladder.FLAGS)
