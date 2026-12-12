"""Action reconstruction from persistent felt state.

No pixels. Each case is one the real 60-frame slice produced, reduced to the
shortest sequence that reproduces it -- including the two bugs that mattered:
a blind read as a bet, and big blinds compared against dollars.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.actions import (ORDER_AMBIGUOUS, ORDER_DEDUCED, ORDER_INFERRED,
                              ORDER_WITNESSED, blind_seats, reconstruct,
                              street_of)
from railbird.frame import SeatState, TableState
from railbird.model import TableId

# $0.25/$0.50 with a $0.10 ante: one big blind is $0.50, so on the felt the
# small blind reads "0.5 BB" and the big blind "1 BB".
T = TableId("NLHA", "Purple", "01", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]


def _seat(i, *, committed=None, lit=True, action=None, stack=None):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                     stack=stack, stack_text="", is_hero=False, is_dealer=False,
                     action=action, committed=committed, has_cards=lit)


def _table(seats, board=(), pot=None):
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(), title_text="",
                      table=T, max_seats=9, layout="", seats=list(seats),
                      board=list(board), pot=pot)


def _run(rows, board_per_row=None, *, button_seat=None, dealt_in=None,
         stacks=None, pot=None, pot_per_row=None, closed=False):
    tables = [_table(r, (board_per_row or {}).get(i, ()),
                     (pot_per_row or {}).get(i))
              for i, r in enumerate(rows)]
    return reconstruct(tables, list(range(1, len(rows) + 1)), T,
                       button_seat=button_seat, dealt_in=dealt_in,
                       stacks=stacks, pot=pot, closed=closed)


def test_a_falling_stack_witnesses_a_commitment_the_chips_missed():
    """The point of the second witness. A chip label is legible for 13.3% of
    preflop seat-frames and the stack for 99.9%, so most commitments are only
    ever visible as the seat's own stack going down."""
    acts, _ = _run([
        [_seat(1, stack=100.0), _seat(3, stack=100.0)],
        [_seat(1, stack=100.0), _seat(3, stack=100.0)],
        [_seat(1, stack=97.5), _seat(3, stack=100.0)],
        [_seat(1, stack=97.5), _seat(3, stack=100.0)],
    ])
    assert [(a.seat, a.kind, a.amount, a.confidence) for a in acts] == [
        (1, "bet", 2.5, 0.6)]


def test_one_stack_read_is_not_enough_to_believe_a_drop():
    """Two agreeing reads, the same discipline the button and hole cards use:
    one misread digit turns 67.1 BB into 7.1 and would invent a 60 BB raise."""
    acts, _ = _run([
        [_seat(1, stack=100.0)],
        [_seat(1, stack=100.0)],
        [_seat(1, stack=7.1)],          # a single bad read, never confirmed
        [_seat(1, stack=100.0)],
    ])
    assert acts == [], [(a.kind, a.amount) for a in acts]


def test_a_rising_stack_reports_nothing_and_resyncs():
    """Chips do not come back inside a hand, so a rise is a misread or the
    frames have crossed into another hand. Neither is a commitment."""
    acts, _ = _run([
        [_seat(1, stack=50.0)], [_seat(1, stack=50.0)],
        [_seat(1, stack=80.0)], [_seat(1, stack=80.0)],
    ])
    assert acts == []


def test_an_ante_sized_drop_is_not_an_action():
    """These tables run a $0.10 ante against a $0.50 big blind -- 0.2 BB, paid
    by every seat every hand. Counting it would invent an action per player per
    hand."""
    acts, _ = _run([
        [_seat(1, stack=100.0)], [_seat(1, stack=100.0)],
        [_seat(1, stack=99.8)], [_seat(1, stack=99.8)],
    ])
    assert acts == []


def test_a_derived_blind_leaving_the_stack_is_not_also_a_call():
    """When the record catches the deal, the blind has not left the stack yet
    and the stack witness watches it go. That drop is the post already
    recorded."""
    acts, _ = _run([
        [_seat(1), _seat(3), _seat(5, stack=100.0), _seat(7, stack=100.0)],
        [_seat(1), _seat(3), _seat(5, stack=100.0), _seat(7, stack=100.0)],
        [_seat(1), _seat(3), _seat(5, stack=99.5), _seat(7, stack=99.0)],
        [_seat(1), _seat(3), _seat(5, stack=99.5), _seat(7, stack=99.0)],
    ], button_seat=3, dealt_in=[1, 3, 5, 7])
    assert [(a.seat, a.kind) for a in acts] == [(5, "post"), (7, "post")], \
        [(a.seat, a.kind, a.amount) for a in acts]


def test_two_witnesses_that_disagree_are_reported():
    """They read different pixels for one fact, so a disagreement means one of
    them is wrong and the amount cannot be trusted."""
    acts, gaps = _run([
        [_seat(1, stack=100.0)], [_seat(1, stack=100.0)],
        [_seat(1, stack=90.0, committed=2.5)],
        [_seat(1, stack=90.0, committed=2.5)],
    ])
    assert any("stack says" in g.reason for g in gaps), [g.reason for g in gaps]


def test_a_seat_cannot_put_in_more_than_it_brought():
    """Table stakes. Nothing enforced it, and both witnesses broke it: a
    1754.5 BB raise from a 199.2 BB stack read off a falling stack, and a
    578.0 BB raise from an 84.7 BB stack read off a chip label -- which
    predates the stack witness entirely. One bad digit does this, and the
    amount then poisons `to_match` for every seat after it."""
    acts, gaps = _run([
        [_seat(1, committed=500.0)],
    ], stacks={1: 84.7})
    assert acts == [], [(a.kind, a.amount) for a in acts]
    assert any("cannot be in for" in g.reason for g in gaps), gaps


def test_the_ceiling_comes_from_consensus_not_from_one_frame():
    """A misread stack must not raise its own ceiling and let itself through.
    The bound is the hand's per-seat consensus stack, so a frame claiming the
    seat has thousands behind it does not licence a thousand-BB bet."""
    acts, _ = _run([
        [_seat(1, stack=1800.0)], [_seat(1, stack=1800.0)],
        [_seat(1, stack=45.5)], [_seat(1, stack=45.5)],
    ], stacks={1: 199.2})
    assert acts == [], [(a.kind, a.amount) for a in acts]


def test_a_legal_all_in_is_still_recorded():
    """The bound is the rule and nothing more: a seat putting in everything it
    has is the largest legal commitment, not an error."""
    acts, _ = _run([
        [_seat(1, committed=84.7)],
    ], stacks={1: 84.7})
    assert [(a.kind, a.amount) for a in acts] == [("bet", 84.7)]


def test_street_from_board():
    assert [street_of(n) for n in (0, 3, 4, 5)] == [
        "preflop", "flop", "turn", "river"]


def test_blinds_come_from_the_button_not_from_the_chips():
    """The blinds are forced, so the rules fix them from the button and the
    stakes -- no pixel at the seat is involved.

    Reading them off the felt gave 0.17 posts per hand against a true 2.00;
    deriving them gives 1.62, the shortfall being hands where the button is
    not in the dealt-in ring.
    """
    acts, _ = _run([[_seat(1), _seat(3), _seat(5), _seat(7)]],
                   button_seat=3, dealt_in=[1, 3, 5, 7])
    assert [(a.seat, a.kind, a.amount) for a in acts] == [
        (5, "post", 0.5), (7, "post", 1.0)]
    assert all(a.confidence == 0.8 for a in acts), "derived, not witnessed"


def test_the_blinds_wrap_round_the_ring():
    """Seat numbers run clockwise and so do the blinds, so the button on the
    last occupied seat puts them on the first two."""
    assert blind_seats(7, [1, 3, 5, 7]) == (1, 3)
    assert blind_seats(5, [1, 3, 5, 7]) == (7, 1)


def test_no_blinds_are_invented_when_the_button_is_unsafe():
    """Three ways the derivation declines rather than guesses: no button, a
    button on a seat that was never dealt in, and heads-up -- where the button
    IS the small blind, which this reverses."""
    assert blind_seats(None, [1, 3, 5]) == (None, None)
    assert blind_seats(9, [1, 3, 5]) == (None, None)
    assert blind_seats(1, [1, 3]) == (None, None)


def test_a_derived_blind_is_not_counted_twice_when_its_chips_appear():
    """Its own chips confirm it instead, and the confidence says so."""
    acts, _ = _run([
        [_seat(1), _seat(3), _seat(5), _seat(7)],
        [_seat(1), _seat(3), _seat(5, committed=0.5), _seat(7, committed=1.0)],
    ], button_seat=3, dealt_in=[1, 3, 5, 7])
    assert [(a.seat, a.kind) for a in acts] == [(5, "post"), (7, "post")]
    assert all(a.confidence == 0.95 for a in acts), "chips agreed with the button"


def test_chips_smaller_than_the_derived_blind_are_reported():
    """A seat holding less than the blind it supposedly posted means the
    button or the ring was wrong. That is the failure mode deriving the blinds
    introduces, so it is said out loud rather than averaged away."""
    acts, gaps = _run([
        [_seat(1), _seat(3), _seat(5), _seat(7)],
        [_seat(1), _seat(3), _seat(5), _seat(7, committed=0.5)],
    ], button_seat=3, dealt_in=[1, 3, 5, 7])
    assert any("where the button puts" in g.reason for g in gaps), gaps


def test_an_open_over_a_derived_blind_is_a_raise_not_a_bet():
    """Preflop has no `bet` in it: there is always a blind to beat. Seeding
    to_match with the derived big blind is what makes that true -- 18-31
    illegal preflop bets per 600s span came from to_match sitting at 0."""
    acts, _ = _run([
        [_seat(1), _seat(3), _seat(5), _seat(7)],
        [_seat(1, committed=2.5), _seat(3), _seat(5), _seat(7)],
    ], button_seat=3, dealt_in=[1, 3, 5, 7])
    opens = [a for a in acts if a.seat == 1]
    assert [(a.kind, a.amount) for a in opens] == [("raise", 2.5)], opens


def test_a_limp_over_a_derived_blind_is_a_call():
    acts, _ = _run([
        [_seat(1), _seat(3), _seat(5), _seat(7)],
        [_seat(1, committed=1.0), _seat(3), _seat(5), _seat(7)],
    ], button_seat=3, dealt_in=[1, 3, 5, 7])
    assert [(a.kind, a.amount) for a in acts if a.seat == 1] == [("call", 1.0)]


def test_no_blinds_are_derived_for_a_record_that_starts_after_the_flop():
    """A fragment beginning on the flop did not witness the blinds, and
    crediting them to it would put two hands' posts in one record."""
    acts, _ = _run([[_seat(1), _seat(3), _seat(5), _seat(7)]],
                   button_seat=3, dealt_in=[1, 3, 5, 7],
                   board_per_row={0: FLOP})
    assert [a for a in acts if a.kind == "post"] == []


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


def test_a_seat_cannot_be_in_for_more_than_the_pot_ever_held():
    """The pot is the one ceiling a misread bet cannot raise for itself.

    Table stakes does not catch these, which is why it is a second ceiling
    and not a duplicate of the first: a 260 BB bet from a 300 BB stack is
    perfectly legal, and one was recorded in a hand whose pot never read
    above 5.8 BB. GG's "Total Pot" caption counts the live bets, so a single
    seat being in for more than the biggest pot the hand ever showed is
    impossible however deep they are.

    Measured over recording A, 300s: seven actions break it and they carry
    the whole of the money error -- total recorded commitments against total
    pot goes 1.43x to 0.96x, and hands within 25% of their pot go 8 to 11
    of 31.
    """
    acts, gaps = _run([
        [_seat(1, committed=260.0, stack=300.0)],
    ], stacks={1: 300.0}, pot=5.8)
    assert acts == [], [(a.kind, a.amount) for a in acts]
    assert any("never read above" in g.reason for g in gaps), [g.reason for g in gaps]


def test_a_bet_the_pot_can_account_for_is_still_recorded():
    """The bound must not swallow legal bets. A seat in for 4 BB with a pot
    reading 9 BB is ordinary, and an unread pot imposes no ceiling at all."""
    for pot in (9.0, None):
        acts, _gaps = _run([
            [_seat(1, committed=4.0, stack=200.0)],
        ], stacks={1: 200.0}, pot=pot)
        assert [(a.kind, a.amount) for a in acts] == [("bet", 4.0)], (pot, acts)


# --- betting order -----------------------------------------------------------
#
# `seq` used to be assigned by seat NUMBER, which is clockwise from the hero's
# chair and has nothing to do with whose turn it was. Measured on the corpus,
# 1,555 of 5,990 non-blind actions share a sampled frame with another, so for
# a quarter of them the recorded order was arbitrary -- and worse, folds were
# emitted in one pass and commitments in another, so every fold in a frame
# landed before every bet in it whoever actually acted first.

def test_the_cycle_is_the_rules_not_a_reading():
    """Preflop the blinds act last; afterwards they act first."""
    from railbird.actions import action_cycle

    ring = [0, 2, 3, 5, 7]          # five dealt, four chairs empty
    # Button on 2: SB is 3, BB is 5, so preflop opens on 7.
    assert action_cycle(ring, 2, "preflop") == [7, 0, 2, 3, 5]
    # Postflop the small blind is first to act.
    assert action_cycle(ring, 2, "flop") == [3, 5, 7, 0, 2]

    # No cycle without a button that is actually in the dealt ring, and none
    # heads-up, where the button IS the small blind.
    assert action_cycle(ring, None, "flop") is None
    assert action_cycle(ring, 4, "flop") is None, "a button off the ring is a misread"
    assert action_cycle([1, 6], 1, "flop") is None


def test_two_seats_in_one_frame_are_ordered_clockwise_from_the_button():
    """The whole point. Seat number is not turn order.

    Button on 7, so postflop the walk starts at seat 8 and runs 8, 0, 1, ...
    Seats 1 and 8 both act inside one sampled frame. By seat number 1 comes
    first; by the rules 8 does, and 8 is right.
    """
    ring = [1, 4, 7, 8]
    rows = [
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=100.0)],
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=100.0)],
        # One frame, two commitments: seat 8 bets 3, seat 1 calls it.
        [_seat(1, stack=97.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=97.0)],
        [_seat(1, stack=97.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=97.0)],
    ]
    acts, _ = _run(rows, {i: FLOP for i in range(4)},
                   button_seat=7, dealt_in=ring)
    flop = [a for a in acts if a.street == "flop"]
    assert [a.seat for a in flop] == [8, 1], \
        f"ordered by seat number, not by the betting: {[a.seat for a in flop]}"
    # And the KINDS follow from the order: the first in is betting, the
    # second is calling. Processing by seat number inverts both.
    assert [a.kind for a in flop] == ["bet", "call"]


def test_an_action_alone_in_its_frame_is_witnessed_not_inferred():
    """Three states, and the strongest claim only where it is earned.

    Three quarters of the corpus's actions are alone in their frame, so this
    is the common case and it must not be tarred with the uncertainty of the
    rest.
    """
    from railbird.actions import ORDER_WITNESSED

    ring = [1, 4, 7, 8]
    rows = [
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=100.0)],
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=100.0)],
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=97.0)],
        [_seat(1, stack=100.0), _seat(4, stack=100.0),
         _seat(7, stack=100.0), _seat(8, stack=97.0)],
    ]
    acts, _ = _run(rows, {i: FLOP for i in range(4)},
                   button_seat=7, dealt_in=ring)
    flop = [a for a in acts if a.street == "flop"]
    assert len(flop) == 1
    assert flop[0].order == ORDER_WITNESSED


def test_a_raise_sharing_a_frame_makes_the_lap_ambiguous():
    """A bet or raise starts a new lap, and the frame may straddle it.

    The walk still puts them in an order -- it has to put them in some order
    -- but a seat it ranks first might instead have been responding to the
    aggression. That is a coin flip, and it is flagged rather than buried:
    CBet and donk and 3bet all turn on who the aggressor was.
    """
    from railbird.actions import ORDER_AMBIGUOUS, ORDER_INFERRED

    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    rows = [base, base,
            [_seat(1, stack=97.0), _seat(4, stack=100.0),
             _seat(7, stack=100.0), _seat(8, stack=97.0)]] * 1
    rows.append(rows[-1])
    acts, _ = _run(rows, {i: FLOP for i in range(4)},
                   button_seat=7, dealt_in=ring)
    flop = [a for a in acts if a.street == "flop"]
    assert len(flop) == 2
    assert all(a.order == ORDER_AMBIGUOUS for a in flop), \
        [a.order for a in flop]

    # Two folds in one frame re-open nothing, so the walk's order holds.
    folds = [base, base,
             [_seat(1, lit=False), _seat(4, stack=100.0),
              _seat(7, stack=100.0), _seat(8, lit=False)]]
    acts2, _ = _run(folds, {i: FLOP for i in range(3)},
                    button_seat=7, dealt_in=ring)
    flop2 = [a for a in acts2 if a.street == "flop"]
    assert [a.seat for a in flop2] == [8, 1]
    assert all(a.order == ORDER_INFERRED for a in flop2), [a.order for a in flop2]


def test_no_button_means_no_claim_about_order_at_all():
    """Without a trustworthy button there is no cycle, so `seq` is just a
    stable tie-break and must not be presented as the betting order."""
    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    moved = [_seat(1, stack=97.0), _seat(4, stack=100.0),
             _seat(7, stack=100.0), _seat(8, stack=97.0)]
    rows = [base, base, moved, moved]
    acts, _ = _run(rows, {i: FLOP for i in range(4)},
                   button_seat=None, dealt_in=ring)
    flop = [a for a in acts if a.street == "flop"]
    assert flop and all(a.order is None for a in flop), [a.order for a in flop]


def test_a_fold_and_a_bet_in_one_frame_interleave_by_turn():
    """Folds used to be emitted in their own pass, before every commitment in
    the frame, whoever acted first. Button on 7, so the walk runs 8, 0, 1, 4:
    seat 8 folding comes before seat 4 betting, and seat 1 folding sits
    between them."""
    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    # A chip label is believed at once, unlike a stack drop, which needs two
    # agreeing reads -- so this puts the bet in the SAME frame as the folds,
    # which is the case under test.
    rows = [base, base,
            [_seat(1, lit=False), _seat(4, committed=3.0, stack=97.0),
             _seat(7, stack=100.0), _seat(8, lit=False)]]
    acts, _ = _run(rows, {i: FLOP for i in range(3)},
                   button_seat=7, dealt_in=ring)
    flop = [(a.seat, a.kind) for a in acts if a.street == "flop"]
    assert len({a.frame for a in acts if a.street == "flop"}) == 1, \
        "the fixture no longer puts them in one frame"
    assert flop == [(8, "fold"), (1, "fold"), (4, "bet")], flop


def test_the_walk_carries_across_frames_and_restarts_each_street():
    """Betting is one continuous lap of the cycle, not a fresh sort per frame.

    A seat that has already acted is behind the walk, so when it acts again
    it is reached LAST, not first -- that is what makes a re-raise order
    correctly against a seat yet to speak.
    """
    from railbird.actions import _Walk, action_cycle

    cycle = action_cycle([1, 4, 7, 8], 7, "flop")      # [8, 0?]..
    walk = _Walk(cycle)
    assert cycle == [8, 1, 4, 7]
    assert walk.rank(8) == 0 and walk.rank(7) == 3
    walk.advance_past(8)
    # Now 8 is the furthest away, because it has had its turn.
    assert walk.rank(1) == 0 and walk.rank(8) == 3
    walk.restart(action_cycle([1, 4, 7, 8], 7, "turn"))
    assert walk.rank(8) == 0, "a new street starts the walk over"


# --- checks by elimination ---------------------------------------------------
#
# A check moves no chips and does not dim the plate, so the only direct
# evidence is the action pill, caught in 22 frames of 60. The rules supply the
# rest: when a street closes every player still in it owes the same amount, so
# a seat still holding cards that owes nothing and was never seen to act
# checked. 675 checks were recorded across 880 clean hands before this.

def test_a_street_that_closes_with_a_seat_owing_nothing_is_a_check():
    """Nobody bet the flop and the turn came. Everyone still in checked."""
    from railbird.actions import CONF_ELIMINATION

    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    acts, _ = _run([base] * 4,
                   {0: FLOP, 1: FLOP, 2: FLOP + ["2d"], 3: FLOP + ["2d"]},
                   button_seat=7, dealt_in=ring)
    flop = [a for a in acts if a.street == "flop"]
    assert [(a.seat, a.kind) for a in flop] == [
        (8, "check"), (1, "check"), (4, "check"), (7, "check")], flop
    assert all(a.confidence == CONF_ELIMINATION for a in flop)
    # Clockwise from the button, like any other street: 7 is the button, so
    # the small blind at 8 is first to speak.


def test_a_seat_that_owes_money_is_a_missed_call_not_a_check():
    """The guard that stops this inventing calls.

    Somebody bet 3 on the flop and a seat with nothing in is still holding
    cards when the turn comes. It did not check -- it called and the call was
    missed. Recording a check turns a missing action into a wrong one.
    """
    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    bet = [_seat(1, stack=100.0), _seat(4, stack=100.0),
           _seat(7, stack=100.0), _seat(8, committed=3.0, stack=97.0)]
    acts, _ = _run([base, bet, bet, base],
                   {0: FLOP, 1: FLOP, 2: FLOP, 3: FLOP + ["2d"]},
                   button_seat=7, dealt_in=ring)
    flop = [(a.seat, a.kind) for a in acts if a.street == "flop"]
    assert (8, "bet") in flop
    assert not [x for x in flop if x[1] == "check"], \
        f"a seat owing 3 BB was recorded as checking: {flop}"


def test_preflop_nobody_checks_for_free_except_the_big_blind():
    """There is always a big blind to answer.

    With the blinds derived, `to_match` is one big blind: the big blind owes
    nothing and checks, everyone else sits at 0 against 1 and is correctly
    not counted. Without a button there are no derived blinds, `to_match`
    reads 0, and every live seat would look like it checked -- so elimination
    must not run preflop at all.
    """
    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    # Button 7 -> small blind 8, big blind 1.
    acts, _ = _run([base] * 3, {2: FLOP}, button_seat=7, dealt_in=ring)
    checks = [a.seat for a in acts if a.street == "preflop" and a.kind == "check"]
    assert checks == [1], f"only the big blind checks for free: {checks}"

    # No button, so no blinds, so no claim at all.
    acts2, _ = _run([base] * 3, {2: FLOP}, button_seat=None, dealt_in=ring)
    assert not [a for a in acts2 if a.street == "preflop" and a.kind == "check"]


def test_a_record_that_ran_out_of_frames_closes_no_street():
    """A street TRANSITION proves the street before it closed -- the next
    street's cards are down. Running out of frames proves nothing, and
    eliminating checks there invents them for a street still in progress."""
    ring = [1, 4, 7, 8]
    base = [_seat(1, stack=100.0), _seat(4, stack=100.0),
            _seat(7, stack=100.0), _seat(8, stack=100.0)]
    tables = [_table(r, FLOP) for r in [base] * 3]
    open_ended, _ = reconstruct(tables, [1, 2, 3], T, button_seat=7,
                                dealt_in=ring, closed=False)
    assert not [a for a in open_ended if a.kind == "check"]

    ended, _ = reconstruct(tables, [1, 2, 3], T, button_seat=7,
                           dealt_in=ring, closed=True)
    assert len([a for a in ended if a.kind == "check"]) == 4


def test_a_seat_still_in_when_a_street_closes_called_what_it_owed():
    """Calls by elimination, one step past the checks and a weaker claim.

    When a street closes everyone still in has matched the same amount, so a
    seat holding cards that is in for less than that called the difference --
    and the rules even give the size. This is where most of the missing
    preflop action is: a limp's chip label is legible on 13.3% of seat-frames
    and the 1 BB stack drop that would betray it is inside the read noise.
    """
    from railbird.actions import (CONF_ELIM_CALL_CONFIRMED, ORDER_DEDUCED)

    # Three dealt, button on 1, so seat 3 is the small blind and 5 the big.
    # Seat 3 raises to 3 BB; seat 5 is never seen doing anything but is still
    # lit when the flop lands. The pot caption accounts for exactly the 2 BB
    # seat 5 owed: 3 antes (0.6) + 3 + 3 = 6.6 BB.
    acts, gaps = _run(
        [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 2
        + [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 2,
        board_per_row={2: FLOP, 3: FLOP},
        pot_per_row={0: 4.6, 1: 6.6, 2: 6.6, 3: 6.6},
        button_seat=1, dealt_in=[1, 3, 5])
    call = [a for a in acts if a.seat == 5 and a.kind == "call"]
    assert len(call) == 1, [(a.seat, a.kind, a.amount) for a in acts]
    assert call[0].amount == 3.0, call[0].amount
    assert call[0].street == "preflop", call[0].street
    # Never "witnessed", even alone in its flush: nothing was seen.
    assert call[0].order == ORDER_DEDUCED, call[0].order
    assert call[0].confidence == CONF_ELIM_CALL_CONFIRMED, call[0].confidence
    print("call by elimination      ok (pot confirmed the amount)")


def test_the_pot_refuses_a_call_the_money_cannot_cover():
    """The gate that keeps the rules from inventing money.

    `to_match` is only as good as the amount it was read from, and one misread
    raise poisons it for every seat behind. GG's Total Pot caption is the one
    witness a misread bet cannot influence -- measured to account for the dead
    money exactly on 15 of 32 hands and to fall below it on one -- so it is
    asked before anything is deduced. Here it holds nothing spare, so the call
    the rules require is refused and said out loud instead.
    """
    acts, gaps = _run(
        [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 2
        + [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 2,
        board_per_row={2: FLOP, 3: FLOP},
        pot_per_row={0: 4.6, 1: 4.6, 2: 4.6, 3: 4.6},
        button_seat=1, dealt_in=[1, 3, 5])
    assert not [a for a in acts if a.seat == 5 and a.kind == "call"], \
        [(a.seat, a.kind, a.amount) for a in acts]
    assert any("the pot cannot cover" in g.reason for g in gaps), \
        [g.reason for g in gaps]
    print("pot veto                 ok (no money, no deduction)")


def test_the_pot_bounds_what_every_seat_is_in_for_added_up():
    """The per-action ceiling asks whether ONE seat can be in for this much.
    The caption counts them all, so the sum is the binding constraint, and
    nothing was applying it: 9 of 33 hands on one video recorded more money
    than their pot ever showed -- the worst by 43.9 BB in a 232.5 BB pot --
    while no single action broke the per-action ceiling.
    """
    # 8 BB and 9 BB in a pot that never read above 12. Neither breaks the
    # per-action ceiling -- each is comfortably under 12 -- which is the
    # point: only the total gives them away, at 17.6 BB with the antes.
    acts, gaps = _run(
        [[_seat(3, committed=8.0), _seat(5, committed=9.0)]] * 2,
        pot_per_row={0: 12.0, 1: 12.0}, pot=12.0,
        dealt_in=[1, 3, 5])
    assert not [a for a in acts if a.seat == 5], \
        [(a.seat, a.kind, a.amount) for a in acts]
    assert any("on the felt in a pot" in g.reason for g in gaps), \
        [g.reason for g in gaps]
    print("summed pot ceiling       ok (40 BB refused in a 12 BB pot)")


def test_the_largest_amount_is_blamed_for_the_money_not_the_newest():
    """An OCR error inflates by digits, so the wrong number is the big one.

    A 1 BB limp is the smallest bet the game allows and cannot be an
    inflation of anything, so refusing it because a 9 BB raise before it was
    misread keeps the fake action and throws away the real one. Measured on
    one video, blaming whichever action arrived last cost four real
    commitments, among them a 1 BB call rejected behind a misread raise.
    """
    acts, gaps = _run(
        [[_seat(3, committed=9.0), _seat(5)]] * 2
        + [[_seat(3, committed=9.0), _seat(5, committed=1.0)]] * 2,
        pot_per_row={i: 9.5 for i in range(4)}, pot=9.5,
        dealt_in=[1, 3, 5])
    mine = [a for a in acts if a.seat == 5]
    assert len(mine) == 1 and mine[0].amount == 1.0, \
        [(a.seat, a.kind, a.amount) for a in acts]
    assert any("is misread" in g.reason for g in gaps), [g.reason for g in gaps]
    print("blame the larger amount  ok (the limp survives)")


def test_chips_read_off_a_folded_seat_match_nobody():
    """One misread used to poison a whole street.

    A folded seat's chips stay in the pot but set nobody's price: the amount
    to call is fixed by the players still in the hand. `to_match` counted them
    anyway, and worse, the branch that reports such a commitment as NOT
    RECORDED wrote it into `committed` on its way out. A single 2500 BB raise
    read off a seat that had already folded therefore put `to_match` at 2500,
    after which the rules wanted 9998 BB of calls and every pot check in the
    hand failed. 130 of 182 vetoed street closes across three videos were
    this, with shortfalls reaching 14257 BB.
    """
    acts, gaps = _run(
        # Seat 5 folds, then its chip label reads 2500 BB. Seat 3 then puts in
        # 2 BB, which is a bet of 2 and not a call of 2500.
        [[_seat(3), _seat(5)]] * 2
        + [[_seat(3), _seat(5, lit=False)]] * 2
        + [[_seat(3), _seat(5, lit=False, committed=2500.0)]] * 2
        + [[_seat(3, committed=2.0), _seat(5, lit=False, committed=2500.0)]] * 2,
        pot_per_row={i: 4.6 for i in range(8)}, pot=4.6,
        dealt_in=[1, 3, 5])
    mine = [a for a in acts if a.seat == 3 and a.kind != "post"]
    assert [(a.kind, a.amount) for a in mine] == [("bet", 2.0)], \
        [(a.seat, a.kind, a.amount) for a in acts]
    assert not [a for a in acts if a.seat == 5 and a.kind != "fold"], \
        [(a.seat, a.kind, a.amount) for a in acts]

    # The same shape with a PLAUSIBLE amount, so the pot ceilings pass and it
    # is the fold alone that keeps the money out of `to_match`: seat 5 folds
    # and then shows 3 BB. Seat 3's 2 BB is still an opening bet, not a call.
    acts, gaps = _run(
        [[_seat(3), _seat(5)]] * 2
        + [[_seat(3), _seat(5, lit=False)]] * 2
        + [[_seat(3), _seat(5, lit=False, committed=3.0)]] * 2
        + [[_seat(3, committed=2.0), _seat(5, lit=False, committed=3.0)]] * 2,
        pot_per_row={i: 20.0 for i in range(8)}, pot=20.0,
        dealt_in=[1, 3, 5])
    mine = [a for a in acts if a.seat == 3 and a.kind != "post"]
    assert [(a.kind, a.amount) for a in mine] == [("bet", 2.0)], \
        [(a.seat, a.kind, a.amount) for a in acts]
    assert any("after folding" in g.reason for g in gaps), [g.reason for g in gaps]
    # ...and reported once, not once per frame the label stayed legible.
    assert sum("after folding" in g.reason for g in gaps) == 1, \
        [g.reason for g in gaps]
    print("chips after a fold       ok (in the pot, matched by nobody)")


def test_an_unswept_caption_refuses_nothing_because_it_was_not_asked():
    """The final close fires on the last frame of the record, where nothing has
    been swept -- so the caption is short of this street's chips by exactly the
    amount the accounting subtracts, and `room` comes out negative on hands
    where no amount is wrong at all.

    docs/stats.md section 9 counts that refusal on 30 of 68 clean hands. A
    caption that cannot see the money is no witness; it is not a refutation.
    """
    rows = [[_seat(1), _seat(3, committed=3.0), _seat(5)]] * 4
    acts, gaps = _run(rows, pot_per_row={i: 2.1 for i in range(4)},
                      button_seat=1, dealt_in=[1, 3, 5], closed=True)
    assert not any("the pot cannot cover" in g.reason for g in gaps), \
        [g.reason for g in gaps]
    print("unswept close            ok (no witness, no refusal)")


def test_a_one_frame_pot_caption_does_not_buy_room_for_a_call():
    """The caption that nothing checked (docs/stats.md 17.4).

    `room` is the caption minus the money the record accounts for, so a
    caption read an order of magnitude high does not merely fail the veto --
    it inverts it, handing `_eliminate_calls` room for calls nobody made.
    Here the pot really holds 4.6 BB, which cannot cover the 3 BB seat 5
    owes, and one frame reads it as 46.0. The flicker lands on the
    transition frame on purpose, since that is the caption the close asks.
    """
    acts, gaps = _run(
        [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 4,
        board_per_row={2: FLOP, 3: FLOP},
        pot_per_row={0: 4.6, 1: 4.6, 2: 46.0, 3: 4.6},
        button_seat=1, dealt_in=[1, 3, 5])
    assert not [a for a in acts if a.seat == 5 and a.kind == "call"], \
        [(a.seat, a.kind, a.amount, a.confidence) for a in acts]
    assert any("the pot cannot cover" in g.reason for g in gaps), \
        [g.reason for g in gaps]
    print("flicker caption          ok (one frame buys nothing)")


def test_a_caption_first_seen_at_the_transition_still_counts():
    """Why corroboration looks forwards as well as back.

    The caption on the frame the next street's cards appear on is the one
    moment it is certain to hold everything the street put in, which is why
    the close asks that frame. It is NEW there by definition -- the sweep
    just happened -- so confirming only against earlier frames would throw
    away exactly the read the ordering was built to catch. The frame after
    repeats it, and that is enough.
    """
    from railbird.actions import CONF_ELIM_CALL_CONFIRMED

    acts, _ = _run(
        [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 4,
        board_per_row={2: FLOP, 3: FLOP},
        pot_per_row={0: 4.6, 1: 4.6, 2: 6.6, 3: 6.6},
        button_seat=1, dealt_in=[1, 3, 5])
    call = [a for a in acts if a.seat == 5 and a.kind == "call"]
    assert len(call) == 1, [(a.seat, a.kind, a.amount) for a in acts]
    assert call[0].confidence == CONF_ELIM_CALL_CONFIRMED, call[0].confidence
    print("new caption at the close ok (the next frame confirms it)")


def test_two_captions_corroborate_without_reading_identically():
    """OCR of the same caption on two frames need not agree to the cent, so
    confirmation is within POT_SLACK rather than exact. 6.6 and 6.7 are one
    caption read twice, not two captions."""
    acts, _ = _run(
        [[_seat(1, lit=False), _seat(3, committed=3.0), _seat(5)]] * 4,
        board_per_row={2: FLOP, 3: FLOP},
        pot_per_row={0: 4.6, 1: 4.6, 2: 6.6, 3: 6.7},
        button_seat=1, dealt_in=[1, 3, 5])
    assert [a for a in acts if a.seat == 5 and a.kind == "call"], \
        [(a.seat, a.kind, a.amount) for a in acts]
    print("near-equal captions      ok (POT_SLACK, not equality)")


STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
ORDERS = {ORDER_WITNESSED, ORDER_INFERRED, ORDER_AMBIGUOUS, ORDER_DEDUCED}


def test_action_order_is_total_over_the_hand_and_carries_its_provenance():
    """`seq` orders the whole hand, not a street, and every action says how
    sure that place is.

    Two invariants, and a stat breaks differently on each. A `seq` repeated
    across streets reorders the betting silently -- the primary key is
    (hand, street, seq), so the rows survive and only the ORDER is lost.
    An action with no `order` at all cannot be filtered out by the stats that
    must not read a coin flip as an aggressor (model.Action.order), so it
    would be believed by default.
    """
    rows = [
        [_seat(1, stack=100.0), _seat(2, stack=100.0),
         _seat(3, stack=100.0), _seat(4, stack=100.0)],
        [_seat(1, stack=100.0), _seat(2, stack=100.0),
         _seat(3, stack=100.0), _seat(4, stack=100.0)],
        [_seat(1, stack=97.0), _seat(2, stack=100.0),
         _seat(3, stack=100.0), _seat(4, stack=100.0)],
        [_seat(1, stack=97.0), _seat(2, stack=97.0),
         _seat(3, stack=100.0), _seat(4, stack=100.0)],
        [_seat(1, stack=97.0), _seat(2, stack=97.0),
         _seat(3, stack=100.0, lit=False), _seat(4, stack=100.0)],
        [_seat(1, stack=95.0), _seat(2, stack=95.0),
         _seat(3, stack=100.0, lit=False), _seat(4, stack=100.0)],
        [_seat(1, stack=95.0, action="check"), _seat(2, stack=95.0),
         _seat(3, stack=100.0, lit=False), _seat(4, stack=100.0)],
    ]
    acts, _ = _run(rows, board_per_row={5: FLOP, 6: FLOP}, button_seat=4,
                   dealt_in={1: True, 2: True, 3: True, 4: True},
                   pot_per_row={0: 1.5, 2: 3.0, 4: 6.0, 6: 6.0})
    assert len(acts) >= 6, [(a.street, a.seq, a.kind) for a in acts]
    seqs = [a.seq for a in acts]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs)), seqs
    ranks = [STREET_RANK[a.street] for a in sorted(acts, key=lambda a: a.seq)]
    assert ranks == sorted(ranks), [(a.street, a.seq) for a in acts]
    # A posted blind is not a read action and carries no verdict on its
    # place. Everything else must, because the button here IS known -- an
    # unstamped action would mean ORDER_UNKNOWN, "no cycle and no order at
    # all", which is a claim this hand contradicts.
    for a in acts:
        if a.kind == "post":
            continue
        assert a.order in ORDERS, (a.kind, a.order)
    print("action order             ok (%d actions, one total order, all "
          "stamped)" % len(acts))
