"""Pot shape: the hand-level stats that need no player named.

Three things are defended here.

The first is the blind offset. A commitment is a stack FALL and the blinds are
already posted, so a big blind that called an open to 3 falls 2 -- and counting
rungs off falls turns the commonest hand in poker into a 3bet pot. That is a
silent, large, one-directional error in the headline number of this module, so
it gets the first test.

The second is the refusals. A hand whose money did not reconcile, or whose
button its neighbours did not corroborate, has NO shape and says which gate
cost it. If those ever start returning a shape instead, the shares just get
bigger and nothing looks wrong.

The third is that the board-derived columns are NOT gated on any of that: they
are the widest-coverage numbers in the project and they must stay that way.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import battery, hero, load, potshape
from railbird.model import (Commitments, Hand, Seat, SeatCommitment, TableId)

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)

# Button at seat 0, so SB is seat 1 and BB is seat 2; preflop order is
# seats 3..8, then 0, then the blinds.
BUTTON = 0
SEATS = list(range(9))


def _hand(amounts=None, *, button=BUTTON, trusted=True, board=(),
          commitments=True, dealt=SEATS, showdown=None, saw_flop=None,
          pot=None, hand_id="h1"):
    seats = []
    for n in dealt:
        kw = {}
        if saw_flop is not None:
            kw["saw_flop"] = saw_flop.get(n)
        if showdown is not None:
            kw["saw_showdown"] = showdown.get(n)
        seats.append(Seat(seat=n, dealt_in=True, **kw))
    cm = None
    if commitments:
        cm = Commitments(
            seats=[SeatCommitment(seat=s, amount=a)
                   for s, a in (amounts or {}).items()],
            trusted=trusted)
    return Hand(hand_id=hand_id, video_id="v", table_session_id="s",
                table=TABLE, frame_start=0, frame_end=9, max_seats=9,
                button_seat=button, board=list(board), seats=seats,
                pot=pot, commitments=cm)


# ---------------------------------------------------------------------
# The shape, and the blind offset that makes it need a button
# ---------------------------------------------------------------------

def test_a_big_blind_calling_an_open_is_a_single_raised_pot():
    """The regression this module exists to not have.

    Open to 3 from the cutoff, big blind calls, everyone else folds. In stack
    FALLS that is {3, 2} -- two distinct levels, which reads as a 3bet. In
    TOTAL commitments it is {3, 3}: one rung, one raise, a single-raised pot.
    """
    r = potshape.row(_hand({1: 0.0, 2: 2.0, 0: 3.0}))
    assert r["shape"] == potshape.SINGLE_RAISED
    assert r["raises"] == 1
    assert r["unshaped_reason"] is None


def test_three_bet_pot():
    """Open to 3, 3bet to 9, open folds: two voluntary rungs above the blind."""
    r = potshape.row(_hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0}))
    assert r["shape"] == potshape.THREE_BET
    assert r["raises"] == 2


def test_four_bet_pot():
    r = potshape.row(_hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0, 8: 22.0}))
    assert r["shape"] == potshape.FOUR_BET_PLUS
    assert r["raises"] == 3


def test_a_limped_pot_counts_its_limpers_and_is_not_a_walk():
    """Two seats in for one big blind, big blind checks behind.

    The big blind's own total is one big blind too, and it is NOT a limper:
    posting is not voluntary. So the count is two, not three.
    """
    r = potshape.row(_hand({1: 0.0, 2: 0.0, 4: 1.0, 6: 1.0}))
    assert r["shape"] == potshape.LIMPED
    assert (r["raises"], r["n_limpers"]) == (0, 2)


def test_a_walk_is_an_unraised_pot_with_nobody_in():
    """Everyone folds to the big blind. Unraised, but not a limped pot --
    one hand had company and the other is the blinds being handed over."""
    r = potshape.row(_hand({1: 0.0, 2: 0.0}))
    assert r["shape"] == potshape.WALK
    assert r["n_limpers"] == 0


# ---------------------------------------------------------------------
# The refusals
# ---------------------------------------------------------------------

def test_no_shape_without_a_corroborated_button():
    """Totals need the blinds located, so an unknown button yields no shape --
    and says so, rather than falling back to the falls ladder."""
    r = potshape.row(_hand({1: 0.0, 2: 2.0, 0: 3.0}, button=None))
    assert r["shape"] is None
    assert r["unshaped_reason"] == potshape.NO_BUTTON


def test_no_shape_when_the_pot_refused_the_commitments():
    r = potshape.row(_hand({1: 0.0, 2: 2.0, 0: 3.0}, trusted=False))
    assert r["shape"] is None
    assert r["unshaped_reason"] == potshape.POT_DISAGREED


def test_no_shape_when_the_stack_channel_never_ran():
    r = potshape.row(_hand(commitments=False))
    assert r["shape"] is None
    assert r["unshaped_reason"] == potshape.NO_COMMITMENTS


# ---------------------------------------------------------------------
# The board columns, which are gated on nothing
# ---------------------------------------------------------------------

def test_streets_come_off_the_board_even_with_no_money_read():
    """The widest-coverage numbers in the project: a card on the felt is a
    street that came down, whatever the stack channel managed."""
    r = potshape.row(_hand(commitments=False, board=("As", "Kd", "7h", "2c")))
    assert (r["reached_flop"], r["reached_turn"], r["reached_river"]) == (1, 1, 0)
    assert r["shape"] is None


def test_no_river_is_a_showdown_of_zero_not_an_unknown():
    """No river, no showdown, however unreadable the plates were."""
    r = potshape.row(_hand(board=("As", "Kd", "7h")))
    assert r["reached_showdown"] == 0


def test_a_showdown_needs_two_seats_still_holding_cards():
    board = ("As", "Kd", "7h", "2c", "9s")
    heads_up = {n: n in (3, 5) for n in SEATS}
    assert potshape.row(_hand(board=board, showdown=heads_up))["reached_showdown"] == 1
    # One seat left at the end is a river bet that took the pot.
    alone = {n: n == 3 for n in SEATS}
    assert potshape.row(_hand(board=board, showdown=alone))["reached_showdown"] == 0


def test_an_unjudged_plate_makes_the_showdown_unknown_rather_than_no():
    """Coercing "could not be observed" to 0 is the bias CLAUDE.md warns
    about, and here it would quietly deflate the showdown rate."""
    board = ("As", "Kd", "7h", "2c", "9s")
    mixed = {n: (None if n == 5 else n == 3) for n in SEATS}
    r = potshape.row(_hand(board=board, showdown=mixed))
    assert r["reached_showdown"] is None
    assert r["n_showdown"] is None


def test_players_on_the_flop_is_void_rather_than_short_by_a_seat():
    board = ("As", "Kd", "7h")
    full = {n: n in (2, 4, 6) for n in SEATS}
    assert potshape.row(_hand(board=board, saw_flop=full))["n_flop"] == 3
    full[8] = None
    assert potshape.row(_hand(board=board, saw_flop=full))["n_flop"] is None


# ---------------------------------------------------------------------
# The aggregate
# ---------------------------------------------------------------------

def _loaded(hands):
    conn = load.connect(":memory:")
    load.load_hands(conn, hands)
    return conn


def test_shares_are_over_the_SHAPED_hands_and_the_rest_are_counted():
    """A hand with no shape is neither a limped pot nor dropped in silence:
    it is counted under the gate that refused it."""
    hands = [
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, hand_id="a"),            # single-raised
        _hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0}, hand_id="b"),    # 3bet
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, button=None, hand_id="c"),
        _hand(commitments=False, hand_id="d"),
    ]
    rep = battery.shape_report(_loaded(hands))
    assert rep["hands"] == {
        "ok": 4, "shaped": 2,
        "unshaped": [{"reason": potshape.NO_BUTTON, "n": 1},
                     {"reason": potshape.NO_COMMITMENTS, "n": 1}],
    }
    by_key = {s["key"]: s for s in rep["shapes"]["stats"]}
    assert by_key[potshape.SINGLE_RAISED]["k"] == 1
    assert by_key[potshape.SINGLE_RAISED]["n"] == 2
    assert by_key[potshape.THREE_BET]["value"] == 50.0
    # Every shape is listed even at zero: an absent row reads as "never
    # happened" exactly like a zero, but without saying what it is over.
    assert set(by_key) == set(potshape.SHAPES)


def test_the_showdown_rate_drops_the_unknown_hands_from_BOTH_halves():
    board = ("As", "Kd", "7h", "2c", "9s")
    hands = [
        _hand(board=board, showdown={n: n in (3, 5) for n in SEATS},
              hand_id="a"),
        _hand(board=board, showdown={n: n == 3 for n in SEATS}, hand_id="b"),
        _hand(board=board, showdown={n: (None if n == 5 else n == 3)
                                     for n in SEATS}, hand_id="c"),
    ]
    rep = battery.shape_report(_loaded(hands))
    sd = {s["key"]: s for s in rep["streets"]["stats"]}["reached_showdown"]
    assert (sd["k"], sd["n"]) == (1, 2)     # not (1, 3)


def test_pot_sizes_are_quoted_per_shape_as_well_as_overall():
    """An overall median mixes a walk with a 4bet pot and describes neither."""
    hands = [
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, pot=7.0, hand_id="a"),
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, pot=9.0, hand_id="b"),
        _hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0}, pot=21.0, hand_id="c"),
        # Pot caption unreadable: counted as unread, not as a zero-size pot.
        _hand({1: 0.0, 2: 0.0}, pot=None, hand_id="d"),
    ]
    rep = battery.shape_report(_loaded(hands))
    assert rep["pot"]["overall"]["n"] == 3
    assert rep["pot"]["overall"]["unread"] == 1
    by_shape = {s["key"]: s for s in rep["pot"]["by_shape"]}
    assert by_shape[potshape.THREE_BET]["median"] == 21.0
    assert by_shape[potshape.SINGLE_RAISED]["n"] == 2


def test_one_recording_can_be_reported_on_its_own():
    hands = [_hand({1: 0.0, 2: 2.0, 0: 3.0}, hand_id="a")]
    other = _hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0}, hand_id="b")
    other.video_id = "v2"
    other.table_session_id = "s2"
    conn = _loaded(hands + [other])
    assert battery.shape_report(conn)["hands"]["ok"] == 2
    assert battery.shape_report(conn, video_id="v2")["hands"]["shaped"] == 1


def test_the_shape_notes_do_not_overwrite_the_battery_ones():
    """Two module-level names collided and the LAST definition won, so every
    postflop stat told the reader "nothing gates these" -- which is true of
    the shape report's presence figures and false of the replayed ones."""
    flop = next(t for t in battery.tabs() if t["key"] == "flop")
    cbet = next(s for s in flop["stats"] if s.key == "cbet_flop")
    assert cbet.note.startswith("From the money on this street, replayed")
    won = next(s for t in battery.tabs() if t["key"] == "showdown"
               for s in t["stats"] if s.key == "won_sd")
    assert won.note.startswith("From the stacks, not from a showdown")


def _battery_by_key(conn):
    """The hero battery over this corpus, flattened by stat key."""
    st = hero.report(conn, max_seats=9)
    return {s["key"]: s for tab in st["tabs"] for s in tab["stats"]}


def test_cbet_in_a_3bet_pot_counts_only_the_3bet_pots():
    """PT4's 3Bet+ pot column is the cbet flag joined onto the hand's shape.

    The NULL is what this pins. A hand that HAS a shape and is a small pot
    was asked and did not qualify, so it scores nothing and is not
    'unobserved'; a hand with NO shape genuinely could not be sorted into
    either pot and must be. Getting that backwards reports every
    single-raised pot in the corpus as an unread hand.
    """
    hands = [
        _hand({1: 0.0, 2: 0.0, 5: 3.0, 7: 9.0}, board="AsKd2c", hand_id="a"),
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, board="AsKd2c", hand_id="b"),
        _hand({1: 0.0, 2: 2.0, 0: 3.0}, board="AsKd2c", button=None,
              hand_id="c"),
    ]
    for h in hands:
        h.hero_seat = 5
        next(s for s in h.seats if s.seat == 5).is_hero = True
    conn = _loaded(hands)
    # The seat continuation-bet on the flop of all three hands. Only the
    # first is a 3bet pot; the third has no shape at all.
    conn.execute("""UPDATE hand_player_stats SET cbet_f = 1, cbet_f_opp = 1
                     WHERE seat = 5""")
    conn.commit()

    by = _battery_by_key(conn)
    assert (by["cbet_flop"]["k"], by["cbet_flop"]["n"]) == (3, 3)
    # One 3bet pot bet; the single-raised pot contributes 0 of 0; the
    # unshaped hand contributes nothing and says so.
    assert (by["cbet_flop_3b"]["k"], by["cbet_flop_3b"]["n"]) == (1, 1)
    assert by["cbet_flop_3b"]["unobserved"] == 1
    # PT4 asks it of the flop only.
    assert "cbet_turn_3b" not in by
