"""The betting-round replay, and the preflop battery it unlocks.

Three things are being defended, and only the first is arithmetic.

The REPLAY itself: a seat's trajectory plus the turn order has to reproduce
the hand, and where it cannot the hand must be refused rather than scored.
That refusal is the whole basis for trusting the rest, so it is tested
directly -- a leftover level, chips that do not land, a raise credited to a
seat another seat reached first.

The ATTRIBUTION: the open-3bet-call shape is the hand the final-totals
reading could not read at all, and it is the first test here. If it ever goes
back to naming nobody, every stat below it silently shrinks.

The DENOMINATORS: facing-one-raise is a 3bet spot whether the seat raised,
called or folded, and a seat that folded to an open is in the 3bet
denominator. These are the rules of betting order rather than observations,
and they are what makes the family defensible; a test that only checked
numerators would not notice them drifting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import ladder, paths, stats
from railbird.model import (Commitments, Hand, Seat, SeatCheck,
                            SeatCommitment, Step, TableId)

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)
BUTTON = 0
SEATS = list(range(9))
ORDER = [3, 4, 5, 6, 7, 8, 0, 1, 2]     # UTG .. CO, BTN, SB, BB
UTG, UTG1, MP, MP1, MP2, CO, BTN, SB, BB = ORDER


def _hand(paths_by_seat, *, button=BUTTON, trusted=True, checks=()):
    """A hand from TRAJECTORIES, written the way a reader thinks about them.

    `paths_by_seat` maps a seat to the TOTAL levels it passed through, in
    order -- so an opener that gets 3bet and calls is [3.0, 10.0]. The
    fixture converts to the stack FALLS the channel actually records, which
    is where the blinds come off: a big blind calling an open to 3 falls 2.

    Frames are handed out in the order the levels were really reached: by
    level, and within a level the seat for which it is an EARLIER step got
    there first -- a raiser jumps straight to the level it sets while a caller
    passes through the levels beneath it. A test that needs a tie or an
    inversion sets the frames itself.
    """
    posted = {s: 0.0 for s in SEATS}
    posted[SB] = TABLE.sb / TABLE.bb
    posted[BB] = 1.0
    seats = []
    frame = 10
    flat = []
    for n, (seat, levels) in enumerate(paths_by_seat.items()):
        for step, lv in enumerate(levels):
            flat.append((lv, step, n, seat))
    flat.sort()
    frames = {}
    for lv, _step, _n, seat in flat:
        frames[(seat, lv)] = frame
        frame += 2
    for seat in SEATS:
        levels = paths_by_seat.get(seat, [])
        steps = [Step(frame=frames[(seat, lv)],
                      amount=round(lv - posted[seat], 4)) for lv in levels]
        if not steps:
            continue
        seats.append(SeatCommitment(seat=seat, amount=steps[-1].amount,
                                    settled_frame=steps[-1].frame,
                                    frames_read=5, steps=steps))
    return Hand(hand_id="h1", video_id="v", table_session_id="s", table=TABLE,
                frame_start=0, frame_end=99, max_seats=9, button_seat=button,
                seats=[Seat(seat=n, dealt_in=True) for n in SEATS],
                commitments=Commitments(
                    seats=seats, trusted=trusted,
                    checks=[SeatCheck(seat=x, basis="badge")
                            for x in checks]))


def _flags(hand):
    pos = stats.positions(hand)
    return ladder.flags(hand, stats.action_order(hand),
                        stats._ladder(hand, pos))


def _replay(hand):
    """The Path itself, built the way `ladder.flags` builds it."""
    order = stats.action_order(hand)
    posted = {s: 0.0 for s in order}
    posted[SB] = TABLE.sb / TABLE.bb
    posted[BB] = 1.0
    lad = stats._ladder(hand, stats.positions(hand))
    levels = paths.seat_levels(hand, posted)
    return paths.read(order, posted, lad["totals"], levels)


# ------------------------------------------------------- the hand that was lost

def test_an_open_that_is_3bet_and_called_names_both_raisers():
    """The shape the final-totals reading cannot read at all.

    Open to 3, 3bet to 10, opener calls. The final totals are {10, 10} and the
    3 is gone, which is why `db/ladder` could only ever name the top rung --
    and on this hand the top rung is shared, so it named nobody. The
    trajectory keeps the 3, and the turn order does the rest: UTG was asked
    first and arrived at 3, so UTG opened it.
    """
    hand = _hand({UTG: [3.0, 10.0], CO: [10.0]})
    path = _replay(hand)
    assert path.raisers == [UTG, CO]
    assert path.levels == [3.0, 10.0]
    f = _flags(hand)
    assert f[UTG]["rfi"] == 1
    assert f[CO]["p_3bet"] == 1
    assert f[UTG]["fold_3bet"] == 0        # faced the 3bet and called it
    assert f[UTG]["path_read"] == 1


def test_the_old_reading_still_runs_when_there_is_no_trajectory():
    """An artifact parsed before the steps existed must not go blank.

    The fallback is the whole reason `path_read` is reported: these two
    readings produce the same two stats and one of them is weaker.
    """
    hand = _hand({UTG: [3.0], CO: [3.0]})
    for s in hand.commitments.seats:
        s.steps = []
    f = _flags(hand)
    assert f[UTG]["path_read"] == 0
    assert f[UTG]["rfi"] is not None       # still readable, by the old rules
    assert f[UTG]["cold_call"] is None     # and the new flags stay unfilled


# ---------------------------------------------------------------- denominators

def test_folding_to_an_open_is_a_3bet_opportunity_declined():
    """The half of the denominator a witnessed-action tracker loses."""
    hand = _hand({CO: [3.0]})
    f = _flags(hand)
    assert f[CO]["rfi"] == 1
    for seat in (BTN, SB, BB):
        assert f[seat]["p_3bet_opp"] == 1, seat
        assert f[seat]["p_3bet"] == 0, seat
    # Nobody ahead of the raiser ever faced it: their turn came first.
    assert f[UTG]["p_3bet_opp"] is None


def test_a_seat_that_folds_to_a_3bet_is_in_the_4bet_denominator():
    hand = _hand({MP: [3.0], CO: [9.0]})
    f = _flags(hand)
    assert f[MP]["p_4bet_opp"] == 1 and f[MP]["p_4bet"] == 0
    assert f[MP]["fold_3bet"] == 1 and f[MP]["fold_3bet_opp"] == 1


def test_a_4bet_is_scored_to_the_seat_that_made_it():
    hand = _hand({MP: [3.0, 22.0], CO: [9.0]})
    f = _flags(hand)
    assert f[MP]["p_4bet"] == 1
    assert f[MP]["fold_3bet"] == 0
    # CO was asked again, with a 4bet standing, and declined to make it five.
    assert f[CO]["p_4bet_opp"] == 1 and f[CO]["p_4bet"] == 0
    assert _replay(hand).raisers == [MP, CO, MP]


def test_a_cold_call_is_a_call_with_nothing_in_yet():
    """And a limper that calls the raise is NOT one -- it had chips in."""
    hand = _hand({UTG: [1.0, 3.0], MP: [3.0], CO: [3.0]})
    f = _flags(hand)
    assert f[CO]["cold_call"] == 1 and f[CO]["cold_call_opp"] == 1
    # UTG called the same raise for the same price and is NOT a cold caller:
    # it already had a big blind in, which is the whole distinction.
    assert f[UTG]["cold_call_opp"] is None
    # The limp closed the first-in window: MP raised over a limper, so it is
    # not a raise first in.
    assert f[MP]["rfi_opp"] is None and f[MP]["p_3bet_opp"] is None


def test_the_blinds_are_not_cold_callers():
    """Posting is not investing, and defending a blind is a different price."""
    hand = _hand({CO: [3.0], BB: [3.0]})
    f = _flags(hand)
    assert f[BB]["cold_call_opp"] is None
    assert f[BB]["p_3bet_opp"] == 1        # it still faced the raise


# --------------------------------------------------------------------- steals

def test_a_steal_attempt_is_a_first_in_open_from_a_late_seat():
    hand = _hand({BTN: [2.5]})
    f = _flags(hand)
    assert f[BTN]["steal_att"] == 1 and f[BTN]["steal_att_opp"] == 1
    assert f[BTN]["steal_success"] == 1    # both blinds folded
    assert f[BB]["fold_bb_steal"] == 1
    assert f[SB]["fold_sb_steal"] == 1
    # An open from under the gun is an open, not a steal.
    assert _flags(_hand({UTG: [2.5]}))[UTG]["steal_att_opp"] is None


def test_a_defended_steal_is_not_a_successful_one():
    hand = _hand({BTN: [2.5], BB: [2.5]})
    f = _flags(hand)
    assert f[BTN]["steal_att"] == 1 and f[BTN]["steal_success"] == 0
    assert f[BB]["fold_bb_steal"] == 0


def test_a_cold_caller_voids_the_blinds_steal_defence():
    """Two seats in and the blind is no longer answering a steal.

    The opportunity is withheld rather than counted, because what the blind
    faced was a multiway pot at the same price -- a different decision from
    the one the stat is named after.
    """
    hand = _hand({CO: [2.5], BTN: [2.5], BB: [2.5]})
    f = _flags(hand)
    assert f[CO]["steal_att"] == 1
    assert f[BB]["fold_bb_steal_opp"] is None
    assert f[SB]["fold_sb_steal_opp"] is None


def test_3betting_a_late_open_is_a_3bet_against_a_steal():
    """The same decision as a plain 3bet, over the opens that are mostly
    position. The stealer is named by the replay -- it is the seat whose
    first-in raise put the standing count at one."""
    hand = _hand({BTN: [2.5], BB: [9.0]})
    f = _flags(hand)
    assert f[BB]["p_3bet_steal"] == 1 and f[BB]["p_3bet_steal_opp"] == 1
    assert f[SB]["p_3bet_steal"] == 0 and f[SB]["p_3bet_steal_opp"] == 1
    # The stealer is not in its own denominator.
    assert f[BTN]["p_3bet_steal_opp"] is None


def test_an_early_open_is_not_a_steal_to_3bet_against():
    hand = _hand({UTG: [2.5], BB: [9.0]})
    f = _flags(hand)
    assert f[BB]["p_3bet"] == 1                   # still a 3bet
    assert f[BB]["p_3bet_steal_opp"] is None      # just not against a steal


def test_the_small_blind_cannot_be_stolen_from_by_itself():
    hand = _hand({SB: [2.5]})
    f = _flags(hand)
    assert f[SB]["steal_att"] == 1
    assert f[SB]["fold_sb_steal_opp"] is None
    assert f[BB]["fold_bb_steal_opp"] == 1


# --------------------------------------------------------------- the refusals

def test_a_level_the_order_cannot_explain_refuses_the_hand():
    """A seat whose trajectory still has a level left when the round ends.

    This is the self-check doing its job: the replay has to consume every
    fall the channel recorded, and a leftover one means the story it told was
    not the hand that was played.
    """
    hand = _hand({UTG: [3.0]})
    # A second level nobody could have been responding to: it is below the
    # standing bet and above what the seat has in, which is an all-in for
    # less -- the replay cannot represent it and must refuse.
    hand.commitments.seats[0].steps.append(Step(frame=99, amount=1.0))
    assert _replay(hand) is None
    f = _flags(hand)
    assert f[UTG]["path_void"] == 1


def test_a_raise_somebody_else_reached_first_is_refused():
    """Two of one seat's falls merging between samples is the one failure the
    turn order cannot see, so the frames veto it."""
    hand = _hand({UTG: [3.0], CO: [3.0]})
    # UTG is credited with the open by order, but CO was SEEN at 3 earlier --
    # so UTG's two falls (a limp, then the call) merged into one read.
    byseat = {s.seat: s for s in hand.commitments.seats}
    byseat[UTG].steps[0].frame = 40
    byseat[CO].steps[0].frame = 20
    assert _replay(hand) is None


def test_an_unreconciled_hand_is_never_replayed():
    """The gate every money stat shares: a failed sum cannot say which seat
    is wrong, so no amount in the hand is attributable to anyone."""
    hand = _hand({UTG: [3.0, 10.0], CO: [10.0]}, trusted=False)
    f = _flags(hand)
    assert all(v is None for v in f[UTG].values())


def test_a_hand_with_no_corroborated_button_is_never_replayed():
    """Every flag here is a walk over the betting order, and the order is the
    button. A button the neighbouring hands contradict yields nothing."""
    hand = _hand({UTG: [3.0, 10.0], CO: [10.0]})
    hand.button_seat = None
    f = _flags(hand)
    assert all(v is None for v in f[UTG].values())


# ------------------------------------------------------------ limped and walked

def test_a_limped_pot_scores_no_raise_and_no_opportunity_it_did_not_offer():
    hand = _hand({UTG: [1.0], CO: [1.0], SB: [1.0]})
    f = _flags(hand)
    assert f[UTG]["rfi"] == 0 and f[UTG]["rfi_opp"] == 1
    assert f[CO]["rfi_opp"] is None        # a limp closed the window
    assert f[UTG]["p_3bet_opp"] is None    # there was no raise to 3bet
    assert f[BB]["cold_call_opp"] is None


def test_a_walk_leaves_the_big_blind_with_nothing_to_answer():
    """Everybody folds to the big blind. Nothing was offered to anyone."""
    hand = _hand({SB: [1.0]})
    f = _flags(hand)
    assert f[SB]["rfi"] == 0 and f[SB]["rfi_opp"] == 1
    assert f[BB]["rfi_opp"] is None
    assert f[BB]["p_3bet_opp"] is None


def test_a_raise_the_replay_names_is_a_preflop_raise():
    """PFR must not contradict the two columns beside it.

    The rung rule in `db/stats._pfr` can only credit a seat alone on the top
    rung, so an opener that got 3bet and called scored PFR 0 while scoring
    RFI 1 -- and a 3bettor whose rung was matched scored a 3bet without a
    raise. The replay names both, and this pins that the three agree.
    """
    hand = _hand({UTG: [3.0, 10.0], CO: [10.0]})
    rows = {r["seat"]: r for r in stats.rows(hand)}
    assert rows[UTG]["pfr"] == 1 and rows[UTG]["rfi"] == 1
    assert rows[CO]["pfr"] == 1 and rows[CO]["p_3bet"] == 1
    for seat in (MP, BTN, SB, BB):
        assert rows[seat]["pfr"] == 0, seat


def test_a_raise_over_a_called_open_is_a_squeeze_and_not_just_a_3bet():
    """Two players to get through and dead money in the pot: a different
    decision, so it is counted apart from the 3bet rate rather than inside
    it. Both are still true of the same raise."""
    hand = _hand({UTG: [3.0], MP: [3.0], CO: [10.0]})
    f = _flags(hand)
    assert f[CO]["squeeze"] == 1 and f[CO]["squeeze_opp"] == 1
    assert f[CO]["p_3bet"] == 1
    # MP faced the open with nobody in between, so it had no squeeze spot.
    assert f[MP]["squeeze_opp"] is None and f[MP]["p_3bet_opp"] == 1
    # And the seats behind the squeeze are facing two raises, not one.
    assert f[BTN]["squeeze_opp"] is None and f[BTN]["p_4bet_opp"] == 1


# ------------------------------------- the questions the same walk also answers

def test_folding_to_an_open_shares_cold_calls_denominator_and_skips_the_blinds():
    """Fold to an open is the same decision cold call scores, answered the
    other way -- so the two must agree about who was ASKED.

    UTG opens to 3, MP calls, everyone else folds. The seat in between folded
    to the open and the seat behind it called it; both faced one raise with
    nothing of their own in. The blinds are in neither: their money was
    posted, and what they face is a different price, which is what Defend is
    for.
    """
    f = _flags(_hand({UTG: [3.0], MP: [3.0]}))
    assert (f[UTG1]["fold_rfi"], f[UTG1]["fold_rfi_opp"]) == (1, 1)
    assert (f[MP]["fold_rfi"], f[MP]["fold_rfi_opp"]) == (0, 1)
    assert (f[MP]["cold_call"], f[MP]["cold_call_opp"]) == (1, 1)
    assert f[UTG]["fold_rfi_opp"] is None        # the opener is not asked
    assert all(f[s]["fold_rfi_opp"] is None for s in (SB, BB))


def test_a_blind_defends_against_any_open_not_only_against_a_steal():
    """The wider denominator, and the version players quote.

    The steal pair asks what the blinds do against late position. This asks
    what they do with their own money against ANY open, so UTG's raise -- which
    is not a steal and gives neither blind a steal opportunity -- still counts
    here.
    """
    f = _flags(_hand({UTG: [3.0], MP: [3.0]}))
    assert (f[BB]["defend_bb"], f[BB]["defend_bb_opp"]) == (0, 1)
    assert (f[SB]["defend_sb"], f[SB]["defend_sb_opp"]) == (0, 1)
    assert f[BB]["fold_bb_steal_opp"] is None    # UTG cannot steal
    assert f[SB]["fold_sb_steal_opp"] is None
    # And defending is not folding: a call scores a 1.
    g = _flags(_hand({UTG: [3.0], BB: [3.0]}))
    assert (g[BB]["defend_bb"], g[BB]["defend_bb_opp"]) == (1, 1)


def test_raising_over_limpers_is_an_isolation_and_calling_is_an_over_limp():
    """Neither is RFI, and that is the point of having them.

    UTG limps, MP limps behind, CO raises to 4. RFI's window shut when UTG
    entered, so without these two flags the second limp and the raise over
    them both vanish from the battery -- the replay separates them from an
    open for nothing, since it knows the standing bet was still one big blind.
    """
    f = _flags(_hand({UTG: [1.0], MP: [1.0], CO: [4.0]}))
    assert (f[CO]["isolate"], f[CO]["isolate_opp"]) == (1, 1)
    assert f[CO]["rfi_opp"] is None              # not first in
    assert (f[MP]["over_limp"], f[MP]["over_limp_opp"]) == (1, 1)
    assert (f[MP]["isolate"], f[MP]["isolate_opp"]) == (0, 1)
    # The FIRST limper had a first-in chance instead, and declined it.
    assert f[UTG]["over_limp_opp"] is None
    assert (f[UTG]["rfi"], f[UTG]["rfi_opp"]) == (0, 1)


def test_the_3bettor_answering_a_4bet_is_asked_the_same_way_the_opener_is():
    """One rung up from Fold to 3Bet, and asked only of the seat that 3bet.

    UTG opens to 3, CO 3bets to 10, UTG 4bets to 30, CO folds. The opener
    faced the 3bet and raised it, so it scores a 0 for folding to one; the
    3bettor faced the 4bet and folded.
    """
    f = _flags(_hand({UTG: [3.0, 30.0], CO: [10.0]}))
    assert (f[CO]["fold_4bet"], f[CO]["fold_4bet_opp"]) == (1, 1)
    assert (f[UTG]["p_4bet"], f[UTG]["p_4bet_opp"]) == (1, 1)
    assert (f[UTG]["fold_3bet"], f[UTG]["fold_3bet_opp"]) == (0, 1)
    assert f[CO]["fold_3bet_opp"] is None        # it did not open


def test_folding_to_a_squeeze_is_not_folding_to_a_3bet():
    """Same price, different question, so they get different denominators.

    UTG opens to 3, MP cold-calls, CO squeezes to 12, both fold. The opener
    answers a 3bet; the cold caller answers a squeeze, with dead money in the
    pot and two players already in front of it.
    """
    f = _flags(_hand({UTG: [3.0], MP: [3.0], CO: [12.0]}))
    assert (f[CO]["squeeze"], f[CO]["squeeze_opp"]) == (1, 1)
    assert (f[MP]["fold_squeeze"], f[MP]["fold_squeeze_opp"]) == (1, 1)
    assert (f[UTG]["fold_3bet"], f[UTG]["fold_3bet_opp"]) == (1, 1)
    assert f[UTG]["fold_squeeze_opp"] is None    # the opener, not a caller
    assert f[MP]["fold_3bet_opp"] is None


def test_a_3bet_is_split_by_whether_it_will_act_after_the_opener():
    """One bit off the order the replay already walked.

    The cutoff 3betting UTG will be last to speak on every street after this
    one; the big blind doing it will be first. Postflop the ring starts at the
    small blind, which is the only arithmetic involved.
    """
    f = _flags(_hand({UTG: [3.0], CO: [10.0]}))
    assert (f[CO]["p_3bet_ip"], f[CO]["p_3bet_ip_opp"]) == (1, 1)
    assert f[CO]["p_3bet_oop_opp"] is None
    g = _flags(_hand({UTG: [3.0], BB: [10.0]}))
    assert (g[BB]["p_3bet_oop"], g[BB]["p_3bet_oop_opp"]) == (1, 1)
    assert g[BB]["p_3bet_ip_opp"] is None


def test_the_rungs_report_what_they_were_to():
    """Sizing is arithmetic over the trajectory, not a new observation.

    Open to 3, 3bet to 10, opener calls: the levels are already in the record,
    so the open size, the 3bet size and the 3bet as a multiple of the open
    cost nothing and are gated on nothing the rates are not.
    """
    f = _flags(_hand({UTG: [3.0, 10.0], CO: [10.0]}))
    assert f[UTG]["open_size"] == 3.0
    assert f[CO]["p_3bet_size"] == 10.0
    assert f[CO]["p_3bet_mult"] == 3.333
    assert f[UTG]["p_3bet_size"] is None         # it did not 3bet
    assert f[CO]["open_size"] is None


# ------------------------------------------------ AFq's two extra terms

def test_a_limped_pot_witnesses_the_big_blinds_check_with_no_frames_at_all():
    """Preflop the pot caption is an ABSOLUTE reading of a non-zero pot, not a
    difference of two, so a big blind that had in fact raised and gone unread
    would leave the sum short of the caption and the hand would never
    reconcile. Somebody limping is enough to make the check arithmetic."""
    hand = _hand({UTG: [1.0], BB: []})
    f = _flags(hand)
    assert f[BB]["af_p_check"] == 1, f[BB]["af_p_check"]
    assert f[UTG]["af_p_call"] == 1 and f[UTG]["af_p_check"] == 0
    # The folds are AFq's fourth term and are witnessed the same way.
    assert f[CO]["af_p_fold"] == 1, f[CO]["af_p_fold"]


def test_a_walk_has_no_trajectory_to_replay_so_afq_is_absent_there():
    """The one preflop shape with the postflop problem, and it never arrives.

    In a walk nobody enters, the caption is just the dead money and every
    seat reads zero -- so the big blind's check would be as invisible as a
    check on a street nobody bet. But a walk also produces no stack fall for
    anybody, so there is no trajectory, the replay never runs, and the hand
    falls to the final-totals reading which fills none of AFq's terms. The
    stat is therefore absent rather than wrong, by a different route than the
    guard in `ladder._witness`, which stands for the frames that do catch it.
    """
    f = _flags(_hand({}))
    assert f[BB]["af_p_check"] is None, f[BB]["af_p_check"]
    assert f[BB]["af_p_agg"] is None and f[UTG]["af_p_fold"] is None
    assert f[BB]["path_read"] == 0, f[BB]["path_read"]
    print("AFq preflop              ok (limp witnessed, a walk is not scored)")


def test_what_a_limper_did_when_the_pot_was_raised_behind_it():
    """UTG limps, CO raises to 4, UTG folds.

    The limp on its own says little -- most limps are never punished and the
    seat is never asked again. The answer to the raise is the read, and it is
    a decision the replay already walked.
    """
    f = _flags(_hand({UTG: [1.0], CO: [4.0]}))
    assert (f[UTG]["limp_fold"], f[UTG]["limp_fold_opp"]) == (1, 1)
    assert (f[UTG]["limp_call"], f[UTG]["limp_raise"]) == (0, 0)
    # The raiser limped nothing, so it is asked nothing.
    assert f[CO]["limp_fold_opp"] is None


def test_the_limp_call_and_the_limp_reraise_share_that_denominator():
    f = _flags(_hand({UTG: [1.0, 4.0], CO: [4.0]}))
    assert (f[UTG]["limp_fold"], f[UTG]["limp_fold_opp"]) == (0, 1)
    assert (f[UTG]["limp_call"], f[UTG]["limp_raise"]) == (1, 0)

    g = _flags(_hand({UTG: [1.0, 12.0], CO: [4.0]}))
    assert (g[UTG]["limp_raise"], g[UTG]["limp_fold"]) == (1, 0)
    assert g[UTG]["limp_fold_opp"] == 1


def test_a_limp_nobody_raised_asks_no_second_question():
    """UTG limps, MP limps behind, and the blinds see a flop. Neither limper
    was ever asked, so neither is in the denominator -- counting an unasked
    limp as a limp-call would read every passive table as a trapping one."""
    f = _flags(_hand({UTG: [1.0], MP: [1.0], BB: [1.0]}))
    assert f[UTG]["limp_fold_opp"] is None, f[UTG]["limp_fold_opp"]
    assert f[MP]["limp_fold_opp"] is None, f[MP]["limp_fold_opp"]


def test_a_blind_is_not_a_limper_even_though_its_chips_are_in():
    """SB completing and BB checking are posted money, not a limp. UTG raises
    to 3 and the blinds answer -- which is the defend pair, not this."""
    f = _flags(_hand({UTG: [3.0], SB: [3.0], BB: [3.0]}))
    assert f[SB]["limp_fold_opp"] is None, f[SB]["limp_fold_opp"]
    assert f[BB]["limp_fold_opp"] is None, f[BB]["limp_fold_opp"]
    assert f[BB]["defend_bb_opp"] == 1


# ------------------------------------------- what refused the replay, by name

def test_a_closing_replay_gives_no_reason_and_a_refused_one_names_a_clause():
    """`read` keeps its Path-or-None answer; `read_why` says which clause of
    the self-check refused, so the refusals can be ranked instead of counted
    as one undivided number."""
    order = [1, 2]
    levels = {1: [(2.0, 1)], 2: [(2.0, 3)]}
    path, why = paths.read_why(order, {1: 0.0, 2: 0.0},
                               {1: 2.0, 2: 2.0}, levels)
    assert path is not None and why == ""

    # Seat 1's second level is a fall the betting order cannot explain: the
    # only other seat folded to the first one.
    path, why = paths.read_why(order, {1: 0.0, 2: 0.0},
                               {1: 5.0, 2: 0.0},
                               {1: [(2.0, 1), (5.0, 5)], 2: []})
    assert path is None
    assert why in paths.REFUSALS and why != ""


def test_an_all_in_for_less_is_refused_under_its_own_name():
    path, why = paths.read_why([1, 2], {1: 0.0, 2: 0.0}, {1: 4.0, 2: 1.5},
                               {1: [(4.0, 1)], 2: [(1.5, 3)]})
    assert path is None and why == "all-in for less"
