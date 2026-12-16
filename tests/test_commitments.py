"""Preflop commitments read off stack sizes.

No pixels. Each case is a stack series the real corpus produced, reduced to
the shortest one that reproduces the behaviour -- including the three results
that decided the design: that the spike filter must run BEFORE the monotone
walk, that a seat alone on a rung cannot be calling, and that a shared rung
reached in one frame is not attributable at all.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import commitments as C
from railbird.frame import SeatState, TableState
from railbird.model import TableId

# $0.25/$0.50 with a $0.10 ante, as the corpus has it. One big blind is $0.50,
# so dead money is 0.5 + 1 + 9*0.2 = 3.3 BB at a full ring.
T = TableId("NLHA", "Purple", "01", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]


def _seat(i, stack, *, lit=True):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                     stack=stack, stack_text="", is_hero=False,
                     is_dealer=False, action=None, committed=None,
                     has_cards=lit)


def _table(stacks, board=(), pot=None):
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                      title_text="", table=T, max_seats=9, layout="",
                      seats=[_seat(i, v) for i, v in stacks.items()],
                      board=list(board), pot=pot)


def _run(rows, *, dealt_in, flop_pot=None, final_pot=None):
    """`rows` is a list of {seat: stack} per preflop frame.

    `flop_pot` appends one more frame with a flop on the board and that much
    in the pot, which is where the caption is exact (it is read just after
    preflop is swept). `final_pot` instead puts the caption on the last
    preflop frame, standing in for a hand that ended before any flop.
    """
    tables = [_table(r) for r in rows]
    if final_pot is not None:
        tables[-1] = _table(rows[-1], (), final_pot)
    if flop_pot is not None:
        tables.append(_table(rows[-1], FLOP, flop_pot))
    return C.reconstruct(tables, list(range(1, len(tables) + 1)),
                         dealt_in=dealt_in, sb=T.sb, bb=T.bb, ante=T.ante)


# --------------------------------------------------------------- filters

def test_a_single_bad_frame_does_not_condemn_the_whole_seat():
    """100, 100, 8300, 97, 97 is one unreadable frame, not an unreadable seat.

    31% of seat-hands contain a rise a stack cannot make. Treating the seat as
    suspect threw away four good reads to avoid one bad one, and capped the
    channel at 37% of hands; filtering the frame instead reached 47%.
    """
    assert C.smooth([100, 100, 8300, 97, 97]) == [100, 100, 100, 97, 97]


def test_the_spike_filter_must_run_before_the_monotone_walk():
    """Order of operations, and it is worth a test because it is measured.

    The monotone walk drops every value that rises above the running minimum.
    Run on raw data a single spike makes it discard everything after the
    spike, which measured WORSE than no filtering at all (26.9% against
    36.8%). Killing the spike first leaves the staircase intact: 47.3%.
    """
    raw = [100, 100, 97, 9999, 97, 97]
    assert C.monotone(raw) == [100, 100, 97, 97, 97]      # spike survives as a cut
    both = C.monotone(C.smooth(raw))
    assert both[0] == 100 and both[-1] == 97
    assert both[0] - both[-1] == pytest.approx(3.0), \
        "the real 3 BB commitment was lost"


def test_a_stack_cannot_rise_inside_a_hand():
    """Not a smoothing choice -- a rule. Chips go out and nothing comes back
    until the pot is awarded, so a rise is a misread by definition."""
    assert C.monotone([50, 50, 80, 50]) == [50, 50, 50]


def test_rungs_are_the_betting_levels_that_produced_them():
    """Everyone still in at the end of a round has matched the same amount, so
    the distinct levels are the ladder: a limp at 1, an open to 3, a 3bet to 9.
    """
    assert [r[0] for r in C.rungs([1.0, 3.0, 9.0, 3.0, 9.0])] == [1.0, 3.0, 9.0]
    # Two reads a hair apart are one rung, not two.
    assert len(C.rungs([3.0, 3.1])) == 1


# ------------------------------------------------------- reconciliation

def test_commitments_that_add_up_to_the_pot_are_trusted():
    """Dead money 3.3 BB + an open to 3 + a call of 3 = 9.3 BB in the pot."""
    r = _run([{1: 100, 2: 100, 3: 100},
              {1: 97, 2: 100, 3: 100},
              {1: 97, 2: 97, 3: 100}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=9.3)
    assert r.trusted, r.note
    assert r.pot_source == C.TARGET_FLOP
    assert r.gap == pytest.approx(0.0, abs=1e-6)
    assert r.amount(1) == pytest.approx(3.0)
    assert r.amount(2) == pytest.approx(3.0)
    assert r.amount(3) is None, "a seat that put nothing in is not listed"


def test_a_hand_whose_money_misses_the_pot_is_not_trusted_and_says_why():
    """A summed check cannot say WHICH seat is wrong, so nothing in the hand
    is attributable -- the honest answer is to refuse the whole thing.

    Here it can say, because seat 1 is in for 50 BB against a pot that held
    7.4, which the rules forbid; it is still refused, since no level the seat
    was seen at reconciles the hand."""
    r = _run([{1: 100, 2: 100}, {1: 50, 2: 100}],
             dealt_in=[1, 2], flop_pot=9.3)
    assert not r.trusted
    assert "the pot only ever held" in r.note
    assert r.raises == 0 and r.aggressor_seat is None


def test_every_seat_antes_which_was_measured_not_assumed():
    """Scored against 'nobody antes' over 93 hands: 25 reconciled to 1.

    Nine dealt seats at a $0.10 ante is 1.8 BB of the dead money, so the two
    models differ by more than any slack and the corpus settled it.
    """
    nine = _run([{1: 100}, {1: 97}], dealt_in=list(range(1, 10)),
                flop_pot=6.3)
    assert nine.dead == pytest.approx(3.3)
    assert nine.trusted, nine.note
    two = _run([{1: 100}, {1: 97}], dealt_in=[1, 2], flop_pot=6.3)
    assert two.dead == pytest.approx(1.9), "the ante is per dealt seat"


def test_a_hand_that_ended_preflop_is_checked_against_its_largest_caption():
    """It never shows a flop, so there is no post-sweep frame to ask -- but
    there is no later street to inflate the caption either, so the largest
    reading IS the preflop pot, caught when the chips were swept to award it.
    """
    r = _run([{1: 100, 2: 100}, {1: 97, 2: 100}, {1: 97, 2: 97}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], final_pot=9.3)
    assert r.pot_source == C.TARGET_FINAL
    assert r.trusted, r.note


def test_too_few_preflop_frames_is_not_an_answer():
    """One frame cannot show a stack stepping, and guessing from it would be
    inventing a commitment rather than reading one."""
    r = _run([{1: 100}], dealt_in=[1])
    assert not r.trusted and "two preflop frames" in r.note


# ---------------------------------------------------------- attribution

def test_a_seat_alone_on_a_rung_cannot_have_been_calling():
    """The one inference here that needs no timing, and the one that is used.

    A caller always has company: the seat it called sits on the same rung. So
    an unshared rung is a raise. This is what recovers PFR -- measured, the
    rule finds 85 raises where the badge channel saw 57.
    """
    r = _run([{1: 100, 2: 100}, {1: 94, 2: 100}, {1: 94, 2: 97}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=12.3)
    assert r.trusted, r.note
    by_seat = {s.seat: s for s in r.seats}
    assert by_seat[1].amount == pytest.approx(6.0)
    assert by_seat[2].amount == pytest.approx(3.0)
    # Two distinct voluntary rungs: an open to 3 and a raise to 6.
    assert r.raises == 2
    assert by_seat[1].rung != by_seat[2].rung


def test_the_top_rung_held_by_one_seat_names_the_aggressor_outright():
    r = _run([{1: 100, 2: 100}, {1: 94, 2: 100}, {1: 94, 2: 97}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=12.3)
    assert r.aggressor_seat == 1
    assert r.aggressor_basis == C.AGGRESSOR_SOLE


def test_a_shared_rung_goes_to_whoever_reached_it_first():
    """Everyone on a rung matched it except whoever got there first. Used for
    the LAST aggressor only, where it agrees with the badge channel on 81.8%
    of hands -- per-rung it managed 44% on 3bets and is not relied on."""
    r = _run([{1: 100, 2: 100}, {1: 97, 2: 100}, {1: 97, 2: 97}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=9.3)
    assert r.trusted, r.note
    assert r.aggressor_seat == 1, "seat 1's stack moved first"
    assert r.aggressor_basis == C.AGGRESSOR_EARLIEST


def test_two_seats_reaching_a_rung_in_one_frame_is_nobody():
    """The one case the sampling rate cannot resolve. Picking either would be
    a coin flip recorded as a fact, so it names no one and says so."""
    r = _run([{1: 100, 2: 100}, {1: 97, 2: 97}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=9.3)
    assert r.trusted, r.note
    assert r.raises == 1
    assert r.aggressor_seat is None
    assert "same" in r.note and "frame" in r.note


def test_a_limped_pot_contains_no_raise():
    """A rung at or below one big blind is a blind or a limp. Counting it as a
    raise would put every walk in PFR's numerator."""
    r = _run([{1: 100, 2: 100}, {1: 99, 2: 100}, {1: 99, 2: 99}],
             dealt_in=[1, 2, 3, 4, 5, 6, 7, 8, 9], flop_pot=5.3)
    assert r.trusted, r.note
    assert r.raises == 0
    assert r.aggressor_seat is None


# ------------------------------------------------------------ the record

def test_an_untrusted_hand_attributes_nothing_to_anybody():
    """`committed_pf` and the rung PFR both have to go dark together: they
    rest on the same reconciliation, and half of it surviving would be worse
    than neither."""
    from railbird.db import stats
    from railbird.model import Hand, Seat

    h = Hand(hand_id="h", video_id="v", table_session_id="s", table=T,
             frame_start=0, frame_end=2,
             seats=[Seat(seat=1, dealt_in=True, has_cards=True)])
    h.commitments = C.Commitments(
        seats=[C.SeatCommitment(seat=1, amount=6.0, rung=1)],
        trusted=False, gap=-40.0)
    row = stats.rows(h)[0]
    assert row["committed_pf"] is None
    assert row["pfr_from_money"] == 0
    assert row["pfr"] == 0, "an untrusted rung must not manufacture a raise"


# ------------------------------------------------------- sampling rate

def test_the_stack_series_is_decimated_to_its_own_rate():
    """This channel must read at STACK_FPS whatever the parse samples at.

    Both filters are specified in SAMPLES and were measured at 2 fps, so
    handing them 8 fps silently changes what they do: reconciliation fell from
    34 of 72 clean hands to 20 of 68 when INGEST_FPS went up, because
    `monotone` keeps a running floor and four times the samples is four times
    the chances for one bad read to set it too low.

    The same hand sampled four times denser must therefore give the same
    answer, not a different one.
    """
    rows = [{1: 100, 2: 100}, {1: 97, 2: 100}, {1: 97, 2: 94}]
    slow = _run(rows, dealt_in=[1, 2], flop_pot=10.5)
    dense = [r for r in rows for _ in range(4)]
    fast = C.reconstruct(
        [_table(r) for r in dense] + [_table(dense[-1], FLOP, 10.5)],
        list(range(1, len(dense) + 2)),
        dealt_in=[1, 2], sb=T.sb, bb=T.bb, ante=T.ante, fps=8.0)
    assert fast.trusted == slow.trusted, (fast.note, slow.note)
    assert fast.amount(1) == pytest.approx(slow.amount(1))
    assert fast.amount(2) == pytest.approx(slow.amount(2))


def test_decimation_keeps_the_last_preflop_frame():
    """The final read carries the completed commitment, so a stride that steps
    over it would discard the very fall being measured. Nine frames at stride
    4 keeps 0, 4 and 8 -- and 8 is the one that matters."""
    rows = [{1: 100}] * 8 + [{1: 90}]
    r = C.reconstruct([_table(x) for x in rows], list(range(1, 10)),
                      dealt_in=[1], sb=T.sb, bb=T.bb, ante=T.ante, fps=8.0)
    assert r.amount(1) == pytest.approx(10.0), r.note


def test_a_sparse_hand_survives_decimation():
    """Two preflop frames at 8 fps must not be decimated down to one and
    reported as unreadable; the stride guard exists for exactly this."""
    r = C.reconstruct([_table({1: 100}), _table({1: 96})], [1, 2],
                      dealt_in=[1], sb=T.sb, bb=T.bb, ante=T.ante, fps=8.0)
    assert "fewer than two preflop frames" not in r.note
    assert r.amount(1) == pytest.approx(4.0), r.note


# ------------------------------------------------- the record starts early

def _frames(rows):
    """`rows` is a list of (pot, board, {seat: stack}) per frame, in order."""
    tables = [_table(st, board, pot) for pot, board, st in rows]
    return C.reconstruct(tables, list(range(1, len(tables) + 1)),
                         dealt_in=[1, 2, 3], sb=T.sb, bb=T.bb, ante=T.ante)


# Three dealt seats: 0.5 + 1 + 3 * 0.2 = 2.1 BB of dead money.
DEAD3 = 2.1

# Two frames of the PREVIOUS hand -- its pot still captioned, one stack still
# falling for its river -- then the deal, then an open to 3 that gets called.
# The money this hand saw is 3 + 3; the money in the span is 1 more.
OVERLAP = [
    (20.0, (), {1: 100, 2: 50, 3: 80}),
    (20.0, (), {1: 100, 2: 50, 3: 80}),
    (DEAD3, (), {1: 99, 2: 48, 3: 79}),      # <- the deal
    (DEAD3, (), {1: 99, 2: 48, 3: 76}),
    (DEAD3, (), {1: 99, 2: 45, 3: 76}),
]


def test_the_frames_before_the_deal_are_not_this_hands_money():
    """A record opens on the previous hand's sweep, so its front is not ours.

    docs/stats.md section 9: the overshoot is a median 2.30 BB and never
    below 1.02x the pot -- small, systematic and always in one direction,
    which is an accounting error and not a misread digit. One previous-hand
    bet inside the span is exactly that shape.
    """
    out = _frames(OVERLAP + [(8.1, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.pre_deal_frames == 2
    assert out.deal_frame == 3
    assert out.pot_base == DEAD3
    assert out.trusted, out.note
    assert out.amount(2) == pytest.approx(3.0)
    assert out.amount(3) == pytest.approx(3.0)
    # Seat 1's drop happened before the deal, so it is not a commitment here.
    assert out.amount(1) is None


def test_the_previous_hands_pot_is_not_this_hands_largest_caption():
    """A hand that ends preflop is checked against the largest caption, and
    the largest caption in the whole record is the pot being awarded to
    somebody else as the record opens."""
    out = _frames(OVERLAP + [(8.1, (), {1: 99, 2: 45, 3: 76})])
    assert out.pot_source == C.TARGET_FINAL
    assert out.pot_target == 8.1
    assert out.trusted, out.note


def test_an_invisible_deal_keeps_the_whole_span_and_says_so():
    """No caption at the dead money is no licence to trim: the span stands as
    it did, the dead money is assumed, and the note says which."""
    out = _frames([(None, (), {1: 100, 2: 50, 3: 80}),
                   (None, (), {1: 99, 2: 48, 3: 76}),
                   (9.9, FLOP, {1: 99, 2: 48, 3: 76})])
    assert out.pre_deal_frames == 0
    assert out.pot_base is None
    assert not out.trusted
    assert "assumed rather than read" in out.note


def test_a_failed_check_names_the_one_seat_it_can():
    """The check is a sum and cannot say which amount is wrong -- but when one
    seat alone needed its series repaired, that seat is the lead."""
    out = _frames([(DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 48, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 900, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 40, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 40, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 40, 3: 76})])
    assert not out.trusted
    assert "seat 2" in out.note


def test_a_caption_that_lost_its_decimal_point_is_read_back():
    """Single-raised pots: median 16.6 BB, mean 277.91. The caption does not
    drift, it occasionally reads exactly 10x high -- and the stacks, which are
    a separate channel on the same money, are what say which it was."""
    out = _frames(OVERLAP + [(81.0, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.pot_slip == 10
    assert out.pot_target == pytest.approx(8.1)
    assert out.trusted
    assert "decimal point" in out.note


def test_a_caption_nothing_corroborates_is_not_repaired_into_agreement():
    """The repair rests on the stacks agreeing with the tenth. Where they do
    not, the hand is refused -- the caption is not divided until it fits."""
    out = _frames(OVERLAP + [(140.0, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.pot_slip is None
    assert not out.trusted


def test_the_award_caption_is_voted_on_not_maxed():
    """A hand that ended preflop: two frames read 8.1 and one reads 81, so the
    corroborated reading wins and the hand still reconciles."""
    out = _frames(OVERLAP + [(8.1, (), {1: 99, 2: 45, 3: 76}),
                             (81.0, (), {1: 99, 2: 45, 3: 76}),
                             (8.1, (), {1: 99, 2: 45, 3: 76})])
    assert out.pot_target == pytest.approx(8.1)
    assert out.pot_slip is None
    assert out.trusted


def test_a_stack_read_ten_times_high_is_not_a_hundred_big_blind_bet():
    """`smooth` leaves the endpoints alone, so the FIRST read -- the one the
    whole amount is subtracted from -- is unprotected. 198 of 618 checkable
    hands in the corpus overshoot the pot with a median gap of 199 BB, which
    is the size of a stack and not of a digit.

    The repair is not believed on its own: the pot has to agree with it."""
    out = _frames([(DEAD3, (), {1: 99, 2: 480, 3: 79}),   # 48 read as 480
                   (DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 48, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 45, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.opening_repaired == 2
    assert out.amount(2) == pytest.approx(3.0)
    assert out.trusted, out.note
    assert "uncorroborated" in out.note


def test_an_opening_read_is_not_dropped_just_because_it_could_be():
    """The seat whose stack steps between the first two frames keeps its
    commitment: the pot accounts for it, so nothing is repaired."""
    out = _frames([(DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 45, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 45, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.opening_repaired is None
    assert out.amount(2) == pytest.approx(3.0)
    assert out.amount(3) == pytest.approx(3.0)
    assert out.trusted, out.note


def test_two_seats_that_would_each_explain_the_gap_explain_nothing():
    """Both seats open on an uncorroborated read and the pot is 3 BB short, so
    dropping either one reconciles the hand. The hand does not say which read
    was wrong, so neither is believed and nothing is attributed."""
    out = _frames([(DEAD3, (), {1: 99, 2: 51, 3: 82}),
                   (DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 45, 3: 76}),
                   (11.1, FLOP, {1: 99, 2: 45, 3: 76})])
    assert out.gap == pytest.approx(-3.0)
    assert out.opening_repaired is None
    assert not out.trusted


def test_a_seat_cannot_be_in_for_more_than_the_pot_ever_held():
    """The rule nothing enforced. 135 of 351 clean hands overshoot by a median
    of 191.80 BB -- one buy-in at these tables -- and the pot contains every
    chip committed, so a fall that big is reading money off the felt.

    The seat goes back to a level it was SEEN at, not to zero: its real
    commitment here is the 3 BB it was sitting on before the stack line went
    wrong, and dropping the seat outright would undershoot by exactly that.
    """
    out = _frames([(DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 197, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 197, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),     # the stack misreads
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 5, 3: 76})])
    assert out.capped_seat == 2
    assert out.amount(2) == pytest.approx(3.0)
    assert out.trusted, out.note
    assert "more than the pot ever held" in out.note


def test_an_impossible_stack_no_level_explains_is_still_refused():
    """The cap is not a licence to subtract until it fits: the seat is put
    back only to a level the frames showed, and only when the pot agrees."""
    out = _frames([(DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 5, 3: 76})])
    assert out.capped_seat is None
    assert not out.trusted
    assert "no level it was seen at reconciles" in out.note


def test_a_real_all_in_the_pot_accounts_for_is_left_alone():
    """A shove IS a whole-stack commitment, and the pot holds it. Nothing
    about this hand is impossible, so nothing is capped."""
    out = _frames([(DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 48, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 0, 3: 31}),
                   (DEAD3, (), {1: 99, 2: 0, 3: 31}),
                   (98.1, FLOP, {1: 99, 2: 0, 3: 31})])
    assert out.capped_seat is None
    assert out.amount(2) == pytest.approx(48.0)
    assert out.trusted, out.note


def test_two_impossible_stacks_in_one_hand_are_both_put_back():
    """162 seats in for more than the pot ever held fall across 149
    overshooting hands, so some hands hold two and a one-seat veto has a
    ceiling built into it. Both are capped, or neither is."""
    out = _frames([(DEAD3, (), {1: 99, 2: 200, 3: 300}),
                   (DEAD3, (), {1: 99, 2: 200, 3: 300}),
                   (DEAD3, (), {1: 99, 2: 197, 3: 297}),
                   (DEAD3, (), {1: 99, 2: 197, 3: 297}),
                   (DEAD3, (), {1: 99, 2: 4, 3: 7}),      # both lines go wrong
                   (DEAD3, (), {1: 99, 2: 4, 3: 7}),
                   (8.1, FLOP, {1: 99, 2: 4, 3: 7})])
    assert out.capped_seats == [2, 3]
    assert out.amount(2) == pytest.approx(3.0)
    assert out.amount(3) == pytest.approx(3.0)
    assert out.trusted, out.note


def test_a_seat_put_back_to_nothing_leaves_the_hand_entirely():
    """Half the seats over by the gap should have committed NOTHING -- a seat
    that folded or never acted, charged a whole stack. Nothing is a level
    like any other, and a seat in for nothing is not listed."""
    out = _frames([(DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 200, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 4, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 4, 3: 76}),
                   (5.1, FLOP, {1: 99, 2: 4, 3: 76})])
    assert out.capped_seats == [2]
    assert out.amount(2) is None
    assert out.amount(3) == pytest.approx(3.0)
    assert out.trusted, out.note


# ------------------------------------------------- the check witness

def _witness(rows):
    """`rows` is a list of [(seat, stack, has_cards, action_class), ...]."""
    tables = []
    for row in rows:
        seats = []
        for seat, stack, cards, cls in row:
            s = _seat(seat, stack, lit=cards)
            s.action_class = cls
            seats.append(s)
        tables.append(TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                                 title_text="", table=T, max_seats=9,
                                 layout="", seats=seats, board=[], pot=None))
    return C.witnessed_checks(tables, list(range(1, len(tables) + 1)))


def test_the_passive_class_this_module_names_is_the_one_seats_detects():
    """The string is copied rather than imported, so that this module stays
    free of OpenCV. A copy that drifts would silently stop witnessing every
    check, so the two are pinned equal here."""
    from railbird import seats as S
    assert C.PASSIVE == S.CLASS_PASSIVE


def test_an_amber_pill_witnesses_a_check_on_its_own():
    """The badge's COLOUR, not its word. Amber is the passive family, and on
    a round where nothing was bet there is nothing to call and nothing to
    post, so amber can only be a check. One frame of it is enough -- a pill
    lasts about a second and the stride can drop every other frame of it."""
    got = _witness([[(4, None, True, None)],
                   [(4, None, True, "passive")],
                   [(4, None, True, None)]])
    assert [(w.seat, w.basis) for w in got] == [(4, "badge")]


def test_a_stack_watched_and_never_moving_witnesses_a_check_too():
    """The observation whose absence is the whole problem: this seat was READ,
    repeatedly, and its stack did not fall. A seat nobody read is the case
    that must come back empty."""
    got = _witness([[(4, 100.0, True, None)], [(4, 100.0, True, None)],
                   [(4, 100.0, True, None)]])
    assert [(w.seat, w.basis) for w in got] == [(4, "money")]
    assert got[0].frames_read == 3

    nothing = _witness([[(4, None, True, None)], [(4, None, True, None)]])
    assert nothing == []


def test_a_stack_that_fell_is_not_a_check():
    got = _witness([[(4, 100.0, True, None)], [(4, 97.0, True, None)],
                   [(4, 97.0, True, None)]])
    assert got == []


def test_a_seat_already_all_in_checks_nothing():
    """It has no turn. A flat stack at zero is an all-in from an earlier
    street, and counting it as a check would put an action in the denominator
    that the seat was never offered."""
    got = _witness([[(4, 0.0, True, None)], [(4, 0.0, True, None)]])
    assert got == []


def test_a_seat_never_seen_holding_cards_is_not_witnessed():
    got = _witness([[(4, 100.0, None, "passive")],
                   [(4, 100.0, None, None)]])
    assert got == []


def test_cards_gone_while_the_round_was_live_vetoes_the_witness():
    """Seen without cards, then with them: one of the two reads is wrong, and
    a seat that was out while the betting ran did not check."""
    got = _witness([[(4, 100.0, False, None)], [(4, 100.0, True, None)],
                   [(4, 100.0, True, None)]])
    assert got == []


def test_cards_gone_after_the_round_does_not():
    """The river span runs to the muck and the sweep, so trailing False reads
    are the cards being taken away rather than the seat being absent."""
    got = _witness([[(4, 100.0, True, None)], [(4, 100.0, True, None)],
                   [(4, 100.0, False, None)]])
    assert [(w.seat, w.basis) for w in got] == [(4, "money")]
    print("check witness            ok (badge, flat stack, all-in, cards)")


def test_the_witness_rides_on_the_preflop_record():
    """`reconstruct` fills it, so an artifact carries the witness and a
    rebuild is what populates it -- no re-parse and no video."""
    out = _run([{1: 100.0, 2: 100.0}, {1: 100.0, 2: 99.0},
                {1: 100.0, 2: 99.0}], dealt_in=[1, 2], flop_pot=4.3)
    assert 1 in {w.seat for w in out.checks}
    assert 2 not in {w.seat for w in out.checks}


# ------------------------------------------------- the two witnesses recorded

def _wtable(rows, board=(), pot=None):
    """`rows` is {seat: (stack, committed, has_cards)}."""
    seats = []
    for i, (stack, chips, lit) in rows.items():
        s = _seat(i, stack, lit=lit)
        s.committed = chips
        seats.append(s)
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(),
                      title_text="", table=T, max_seats=9, layout="",
                      seats=seats, board=list(board), pot=pot)


def _wrun(rows, *, dealt_in, final_pot=None):
    tables = [_wtable(r) for r in rows]
    if final_pot is not None:
        tables[-1] = _wtable(rows[-1], (), final_pot)
    return C.reconstruct(tables, list(range(1, len(tables) + 1)),
                         dealt_in=dealt_in, sb=T.sb, bb=T.bb, ante=T.ante)


def test_the_chips_on_the_felt_are_recorded_beside_the_stack_fall():
    rows = [{1: (100.0, None, True), 2: (100.0, None, True)},
            {1: (97.0, 3.0, True), 2: (100.0, None, True)},
            {1: (97.0, 3.0, True), 2: (97.0, 3.0, True)}]
    got = _wrun(rows, dealt_in=[1, 2])
    one = next(s for s in got.seats if s.seat == 1)
    assert one.chips == 3.0 and one.chips_reads == 2


def test_a_seat_whose_label_was_never_read_records_no_chips():
    rows = [{1: (100.0, None, True)}] * 3
    rows = [{1: (100.0, None, True)}, {1: (97.0, None, True)},
            {1: (97.0, None, True)}]
    got = _wrun(rows, dealt_in=[1])
    assert next(s for s in got.seats if s.seat == 1).chips is None


def test_a_plate_collapsing_after_the_cards_go_is_measured_both_ways():
    # Seat 2 calls 3 BB, folds, then stands up: its plate reads zero for the
    # rest of the hand, which the stack channel alone calls a 97 BB shove.
    rows = [{1: (100.0, None, True), 2: (100.0, None, True)},
            {1: (97.0, None, True), 2: (97.0, None, True)},
            {1: (97.0, None, True), 2: (97.0, None, False)},
            {1: (97.0, None, True), 2: (0.0, None, False)},
            {1: (97.0, None, True), 2: (0.0, None, False)}]
    got = _wrun(rows, dealt_in=[1, 2])
    two = next(s for s in got.seats if s.seat == 2)
    assert two.amount == pytest.approx(100.0)
    assert two.amount_live == pytest.approx(3.0)


def test_one_dark_frame_in_the_middle_does_not_cut_a_seat_short():
    rows = [{1: (100.0, None, True)}, {1: (100.0, None, False)},
            {1: (97.0, None, True)}, {1: (97.0, None, True)}]
    got = _wrun(rows, dealt_in=[1])
    one = next(s for s in got.seats if s.seat == 1)
    assert one.amount_live == pytest.approx(one.amount)


def test_a_plate_never_judged_leaves_the_live_reading_unknown():
    tables = []
    for stack in (100.0, 97.0, 97.0):
        t = _wtable({1: (stack, None, True)})
        t.seats[0].has_cards = None
        tables.append(t)
    got = C.reconstruct(tables, [1, 2, 3], dealt_in=[1],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert next(s for s in got.seats if s.seat == 1).amount_live is None


def test_the_witnesses_survive_a_seat_being_capped():
    """The cap builds a replacement SeatCommitment. The two independent
    readings of that seat must travel with it, or the repaired hands -- the
    ones the overshoot work is about -- are exactly the ones with no
    provenance on them."""
    rows = [(DEAD3, (), {1: 99, 2: 200, 3: 79}),
            (DEAD3, (), {1: 99, 2: 200, 3: 79}),
            (DEAD3, (), {1: 99, 2: 197, 3: 76}),
            (DEAD3, (), {1: 99, 2: 197, 3: 76}),
            (DEAD3, (), {1: 99, 2: 5, 3: 76}),     # the stack misreads
            (DEAD3, (), {1: 99, 2: 5, 3: 76}),
            (8.1, FLOP, {1: 99, 2: 5, 3: 76})]
    tables = [_table(st, board, pot) for pot, board, st in rows]
    for i, t in enumerate(tables):
        two = next(s for s in t.seats if s.seat == 2)
        two.committed = 3.0
        two.has_cards = i < 4           # stands up once the plate goes dark
    out = C.reconstruct(tables, list(range(1, len(tables) + 1)),
                        dealt_in=[1, 2, 3], sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.capped_seat == 2
    two = next(s for s in out.seats if s.seat == 2)
    assert two.chips == 3.0 and two.chips_reads == 6
    assert two.amount_live == pytest.approx(3.0)


def test_what_the_deal_locator_cut_off_is_recorded():
    """The money trimmed with the pre-deal frames is the hand before's -- or
    this hand's first action, if the deal was located a frame late. The two
    look identical once trimmed, so the amount is written down either way."""
    out = _frames(OVERLAP)
    assert out.pre_deal_frames == 2
    # Every seat's stack steps once between the record's start and the deal
    # -- 100->99, 50->48, 80->79 -- and all 4 BB of it is the hand before's.
    assert out.pre_deal_fall == pytest.approx(4.0)


def test_the_seats_that_saw_the_flop_are_recorded():
    """By the rules a seat that sees a flop matched the last preflop level,
    so one of these with no commitment is money the channel missed, not a
    seat that put nothing in."""
    rows = [(2.1, (), {1: 100, 2: 100, 3: 100}),
            (2.1, (), {1: 100, 2: 97, 3: 97}),
            (8.1, FLOP, {1: 100, 2: 97, 3: 97})]
    tables = [_table(st, board, pot) for pot, board, st in rows]
    # Seat 1 folded preflop; its plate is dark by the time the flop lands.
    next(s for s in tables[2].seats if s.seat == 1).has_cards = False
    out = C.reconstruct(tables, [1, 2, 3], dealt_in=[1, 2, 3],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.at_flop == [2, 3]


def test_a_seat_first_read_once_its_chips_are_out_is_named():
    """A fall is measured from a seat's FIRST read, so a seat first seen
    after it acted shows no fall and is counted as having put nothing in.
    Nothing else about such a hand looks wrong -- the seat was read plenty,
    and its series is clean -- so the fact is recorded explicitly."""
    rows = [{1: 100, 2: 100}, {1: 97, 2: 100}, {1: 97, 2: 100},
            {1: 97, 2: 100}, {1: 97, 2: 100}]
    tables = [_table(r) for r in rows]
    # Seat 3 opened before anyone read its plate, and is first seen at 97.
    for i, t in enumerate(tables):
        if i >= 3:
            t.seats.append(_seat(3, 97))
    out = C.reconstruct(tables, list(range(1, 6)), dealt_in=[1, 2, 3],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.late_open == [3]
    assert out.unread == []
    assert out.amount(3) is None


def test_how_much_flop_the_record_holds_is_recorded():
    """A hand checked against the caption on its first flop frame is checked
    against a street the record may have joined late, and a record holding
    one frame of flop is the shape that says so."""
    rows = [(2.1, (), {1: 100, 2: 100}),
            (2.1, (), {1: 97, 2: 97}),
            (8.1, FLOP, {1: 97, 2: 97}),
            (8.1, FLOP, {1: 97, 2: 97}),
            (8.1, FLOP + ["2d"], {1: 97, 2: 97})]
    out = C.reconstruct([_table(st, board, pot) for pot, board, st in rows],
                        list(range(1, 6)), dealt_in=[1, 2],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.flop_frames == 2
    assert out.board_max == 4


def test_the_preflop_pot_is_what_the_flop_street_opened_on():
    """GG's Total Pot leaves out chips in front of players until the street
    is swept, so a flop street's caption grows by a whole street partway
    through itself while the board still reads three cards. Averaging across
    that put the preflop target a street too high -- measured, the single
    biggest fault in the money check: 909 of 2702 clean hands reconciled
    against the median, 1011 against the opening caption."""
    rows = [(2.1, (), {1: 100, 2: 100}),
            (2.1, (), {1: 97, 2: 97}),
            (8.1, FLOP, {1: 97, 2: 97}),
            (8.1, FLOP, {1: 90, 2: 90}),
            (22.1, FLOP, {1: 90, 2: 90}),      # the flop's bets are swept in
            (22.1, FLOP, {1: 90, 2: 90}),
            (22.1, FLOP, {1: 90, 2: 90})]
    out = C.reconstruct([_table(st, board, pot) for pot, board, st in rows],
                        list(range(1, 8)), dealt_in=[1, 2],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.pot_target == pytest.approx(8.1)
    assert out.trusted, out.note


def test_a_caption_misread_low_is_not_the_streets_opening():
    """The only way reading the opening rather than the median loses a hand.
    A single low reading is not corroborated and does not become the
    target, and one below what the pot held at the deal cannot either."""
    rows = [(2.1, (), {1: 100, 2: 100}),
            (2.1, (), {1: 97, 2: 97}),
            (0.9, FLOP, {1: 97, 2: 97}),       # a caption misread low
            (8.1, FLOP, {1: 97, 2: 97}),
            (8.1, FLOP, {1: 97, 2: 97})]
    out = C.reconstruct([_table(st, board, pot) for pot, board, st in rows],
                        list(range(1, 6)), dealt_in=[1, 2],
                        sb=T.sb, bb=T.bb, ante=T.ante)
    assert out.pot_target == pytest.approx(8.1)


def test_a_street_opens_on_its_smallest_caption_not_its_median():
    """The same fault as the preflop target, on every later street. GG keeps
    a seat's chips in front of it until the street ends, so the caption
    jumps by the whole street's betting partway through the street while the
    board reads the same cards. That is why a street somebody BET reconciles
    39% of the time against 83% for one nobody bet."""
    rows = [(8.1, FLOP, {1: 90, 2: 90}),
            (8.1, FLOP, {1: 84, 2: 84}),
            (20.1, FLOP, {1: 84, 2: 84}),      # the flop's bets are swept in
            (20.1, FLOP, {1: 84, 2: 84}),
            (20.1, FLOP, {1: 84, 2: 84}),
            (20.1, FLOP + ["2d"], {1: 84, 2: 84}),
            (20.1, FLOP + ["2d"], {1: 84, 2: 84})]
    tables = [_table(st, board, pot) for pot, board, st in rows]
    streets = C.reconstruct_streets(tables, list(range(1, 8)))
    flop = next(c for c in streets if c.street == "flop")
    assert flop.pot_base == pytest.approx(8.1)
    assert flop.pot_target == pytest.approx(12.0)
    assert flop.trusted, flop.note


def test_an_empty_plate_is_not_a_short_stack():
    """A seat that stands up has its plate collapse to nothing, and the fall
    is read as a shove. What it actually put in is what it put in while it
    still had chips in front of it, which is recorded separately -- a stack
    read EMPTY is a thing a live seat's stack cannot be."""
    rows = [{1: 100.0, 2: 200.0}, {1: 97.0, 2: 197.0}, {1: 97.0, 2: 197.0},
            {1: 97.0, 2: 0.0}, {1: 97.0, 2: 0.0}, {1: 97.0, 2: 0.0}]
    out = C.reconstruct([_table(r) for r in rows], list(range(1, 7)),
                        dealt_in=[1, 2], sb=T.sb, bb=T.bb, ante=T.ante)
    two = next(s for s in out.seats if s.seat == 2)
    assert two.amount == pytest.approx(200.0)
    assert two.blank_reads == 3
    assert two.amount_before_blank == pytest.approx(3.0)
    one = next(s for s in out.seats if s.seat == 1)
    assert one.blank_reads == 0 and one.amount_before_blank is None


def test_the_seats_the_pot_says_are_impossible_are_recorded_either_way():
    """`capped_seats` names only the ones a repair succeeded on, so without
    this there is no way to ask why an overshooting hand was refused."""
    out = _frames([(DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 200, 3: 79}),
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),
                   (DEAD3, (), {1: 99, 2: 5, 3: 76}),
                   (8.1, FLOP, {1: 99, 2: 5, 3: 76})])
    assert not out.trusted
    assert out.capped_seats == []
    assert out.over_seats == [2]


def test_the_shape_of_the_series_behind_an_amount_is_recorded():
    """`monotone` keeps a running minimum and discards everything above it,
    so one read low enough to survive the spike filter sets the floor and
    throws away every genuine value after it. A floor two reads support,
    with later reads far above it, is that -- and it is indistinguishable
    from a real fall once only the amount is kept."""
    rows = [{1: 200.0}, {1: 200.0}, {1: 3.0}, {1: 3.0},
            {1: 197.0}, {1: 197.0}, {1: 197.0}]
    out = C.reconstruct([_table(r) for r in rows], list(range(1, 8)),
                        dealt_in=[1], sb=T.sb, bb=T.bb, ante=T.ante)
    one = next(s for s in out.seats if s.seat == 1)
    assert one.amount == pytest.approx(197.0)      # the floor won
    assert one.opening_read == pytest.approx(200.0)
    assert one.last_read == pytest.approx(197.0)
    assert one.floor_support == 2                  # and only two reads back it


def test_the_captions_before_the_deal_are_kept():
    """A record runs sweep to sweep, so the pot AWARDED to the hand before is
    captioned in this record's opening frames and may be captioned nowhere in
    that hand's own record. A hand that ended preflop and never saw its own
    award is checked against the dead money alone, and then every seat that
    paid anything looks impossible -- so the captions that were trimmed are
    written down, to be looked for from the hand they belong to."""
    out = _frames(OVERLAP)
    assert out.pre_deal_pots == [20.0]


def test_a_rise_two_reads_agree_on_is_recorded_and_a_spike_is_not():
    """A stack does not grow while a hand is played, so a rise that is HELD
    says this record contains the end of a hand and the falls after it are
    the next hand's money. One raised frame is OCR, and `smooth` already
    removes it, so only a corroborated rise counts."""
    spike = [100.0, 100.0, 97.0, 8300.0, 97.0, 97.0]
    assert C._rise(spike) is None
    # 100 -> 97 (a 3 BB bet), then the pot is awarded and the stack is held
    # at 112 for the rest of the record.
    held = [100.0, 100.0, 97.0, 112.0, 112.0, 112.0]
    assert C._rise(held) == 3


def test_what_a_seat_had_committed_before_its_stack_grew_is_recorded():
    """The commitment up to the rise is this hand's; what falls after it
    belongs to the hand that follows."""
    rows = [(2.1, (), {1: 100, 2: 100, 3: 100}),
            (2.1, (), {1: 100, 2: 100, 3: 100}),
            (2.1, (), {1: 100, 2: 97, 3: 100}),
            (2.1, (), {1: 100, 2: 97, 3: 100}),
            # Seat 2 wins the pot: its stack grows and is held there, and
            # then falls again for the NEXT hand's blind.
            (5.1, (), {1: 100, 2: 112, 3: 100}),
            (5.1, (), {1: 100, 2: 112, 3: 100}),
            (5.1, (), {1: 100, 2: 111, 3: 100})]
    tables = [_table(st, board, pot) for pot, board, st in rows]
    out = C.reconstruct(tables, list(range(len(rows))), dealt_in=[1, 2, 3],
                        sb=T.sb, bb=T.bb, ante=T.ante, fps=1.0)
    got = next(s for s in out.seats if s.seat == 2)
    # Read as it stands, the monotone walk floors at 97 and the rise is
    # discarded, so the whole 3 BB is charged to this hand -- correctly here.
    assert got.amount == pytest.approx(3.0)
    assert got.rise_frame == 4
    # Two reads sit at the raised level; the third has already fallen a big
    # blind for the next hand, so it is not one of them.
    assert got.rise_reads == 2
    assert got.amount_before_rise == pytest.approx(3.0)
