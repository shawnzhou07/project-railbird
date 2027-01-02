"""Tracker logic on synthetic frame states: sessions, boundaries, consensus.

No pixels. Every case here is one the real 60-frame slice actually produced,
reduced to the smallest sequence that reproduces it.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.frame import FrameState, SeatState, TableState
from railbird.model import TableId
from railbird.tracker import (BREAKS, _runs, _stable_buttons, build_hands,
                              hand_boundaries,
                              table_sessions)

T1 = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)
T2 = TableId("NLHA", "Purple", "17", 0.25, 0.50, 0.10, bracket_n=9)
FLOP = ["Ah", "Kd", "7c"]


def _seat(i, name, stack, hero=False, action=None, lit=None):
    return SeatState(seat=i, anchor=(0.5, 0.9), name=name, name_text=name,
                     stack=stack, stack_text="", is_hero=hero, is_dealer=False,
                     action=action, has_cards=lit)


def _table(table, *, board=(), pot=None, dealer=None, seats=(), notes=()):
    return TableState(slot=0, bbox=(0, 0, 100, 100), clipped=(), title_text="",
                      table=table, max_seats=9, layout="", seats=list(seats),
                      board=list(board), pot=pot, dealer_seat=dealer,
                      notes=list(notes))


def _states(rows):
    return [FrameState(frame_index=i, width=100, height=100, tables=[t])
            for i, t in enumerate(rows, start=1)]


def test_sessions_split_on_gaps():
    """Identity is the title; contiguity is part of it. Rejoining a table later
    in the same recording is a NEW session -- stacks and seating have moved on."""
    rows = []
    for f in range(1, 21):
        tbl = T1 if f <= 5 or f >= 15 else None
        rows.append(FrameState(frame_index=f, width=100, height=100,
                               tables=[_table(tbl)] if tbl else []))
    s = table_sessions(rows, "vid")
    assert len(s) == 2, [(x.frame_start, x.frame_end) for x in s]
    assert (s[0].frame_start, s[0].frame_end) == (1, 5)
    assert (s[1].frame_start, s[1].frame_end) == (15, 20)
    assert s[0].table_session_id != s[1].table_session_id

    # Two tables in one frame are two sessions, not one.
    both = [FrameState(frame_index=f, width=100, height=100,
                       tables=[_table(T1), _table(T2)]) for f in range(1, 6)]
    assert len(table_sessions(both, "vid")) == 2
    print("table sessions           ok (gap split, per-table)")


def test_button_flicker_is_not_a_move():
    assert _stable_buttons([2, 2, 2, 3, 4, 3, 3]) == [2, 2, 2, None, None, 3, 3]
    assert _stable_buttons([6, 6, None, 7, 7]) == [6, 6, None, 7, 7]
    # A real move still registers.
    s = table_sessions(_states(
        [_table(T1, dealer=2, pot=3.3)] * 3 + [_table(T1, dealer=3, pot=3.3)] * 3
    ), "vid")[0]
    assert [b.reasons for b in hand_boundaries(s.observations)] == [["button moved 2->3"]]
    print("button flicker           ok (excursion rejected, move kept)")


def test_pot_fall_is_not_a_reset():
    """A pot falls mid-hand when an uncalled bet is returned. Measured on the
    real slice: 8.4 -> 6.3 with the board unchanged, and 61.8 -> 30.9."""
    s = table_sessions(_states(
        [_table(T1, board=FLOP, pot=8.4, dealer=2)] * 2
        + [_table(T1, board=FLOP, pot=6.3, dealer=2)] * 2
    ), "vid")[0]
    assert hand_boundaries(s.observations) == []

    # A drop to around the opening pot (blinds + antes = 3.3 BB) IS a reset.
    s2 = table_sessions(_states(
        [_table(T1, board=FLOP, pot=6.3, dealer=2)] * 2
        + [_table(T1, pot=2.9, dealer=2)] * 2
    ), "vid")[0]
    reasons = [r for b in hand_boundaries(s2.observations) for r in b.reasons]
    assert "pot reset 6.3->2.9" in reasons, reasons
    assert "board cleared 3->0" in reasons, reasons
    print("pot reset                ok (fall vs reset distinguished)")


def test_hand_consensus_and_validity():
    """Per-seat modal voting over a hand's frames -- identity ladder rung 1."""
    reads = ["Fish_Slayer88", "Fish_S1ayer88", "Fish_Slayer88", "Fish_Slayer88"]
    rows = [_table(T1, pot=3.3, dealer=2, board=FLOP,
                   seats=[_seat(4, n, 48.0, hero=True)]) for n in reads]
    rows += [_table(T1, pot=2.9, dealer=3, board=[],
                    seats=[_seat(4, "Hero", 50.0, hero=True)])] * 3
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(hands) == 2, len(hands)
    h = hands[0]
    assert h.seats[0].name_raw == "Fish_Slayer88"
    assert h.seats[0].name_confidence == 0.75, h.seats[0].name_confidence
    assert h.seats[0].stack == 48.0          # earliest readable = starting stack
    assert h.board == FLOP
    assert h.hero_seat == 4 and h.button_seat == 2
    assert h.max_seats == 9

    # Both hands touch an edge of the observed span, so both are partial --
    # recorded and flagged, never dropped.
    assert all(x.validity == "partial" for x in hands)
    costs = [o.cost for o in h.occlusions if o.cause == "incomplete record"]
    assert "hand begins before the observed span" in costs, costs

    # Validity judges the finished record, not the frames. A note that cost
    # nothing -- a window clipped by the screen edge -- is recorded as an
    # occlusion but must NOT by itself make the hand partial, or
    # `WHERE validity = 'ok'` stops meaning anything.
    # The middle hand opens on empty felt, as a dealt hand does: a boundary is
    # only placed where there is no board.
    mid = [_table(T1, pot=3.3, dealer=2, board=[], notes=["window: clipped at bottom"],
                  seats=[_seat(4, "Hero", 48.0, hero=True)])] * 3
    mid += [_table(T1, pot=3.3, dealer=2, board=FLOP, notes=["window: clipped at bottom"],
                   seats=[_seat(4, "Hero", 48.0, hero=True,
                                action="check")])] * 5
    rows2 = ([_table(T1, pot=9.9, dealer=1, board=FLOP,
                     seats=[_seat(4, "Hero", 48.0, hero=True)])] * 5
             + mid
             + [_table(T1, pot=2.9, dealer=3, board=[],
                       seats=[_seat(4, "Hero", 50.0, hero=True)])] * 5)
    built = build_hands(table_sessions(_states(rows2), "vid")[0])
    assert len(built) == 3, [(h.frame_start, h.frame_end) for h in built]
    middle = built[1]
    # A window clipped at the screen edge is recorded, but it is not a fault:
    # the fields were read anyway, so it carries no `breaks` tag of its own.
    assert not any(o.breaks == "record" or o.breaks == "actions"
                   for o in middle.occlusions), middle.occlusions
    assert any(o.region == "window" for o in middle.occlusions)
    # Deterministic: the same parse yields the same ids.
    again = build_hands(table_sessions(_states(rows), "vid")[0])
    assert [x.hand_id for x in again] == [x.hand_id for x in hands]
    print("hand consensus           ok (modal name, validity, determinism)")


def main():
    test_sessions_split_on_gaps()
    test_button_flicker_is_not_a_move()
    test_pot_fall_is_not_a_reset()
    test_hand_consensus_and_validity()
    print("\nall tracker checks passed")


if __name__ == "__main__":
    main()


def _lit_seats(n, lit):
    return [SeatState(seat=i, anchor=(0.5, 0.9), name=f"p{i}", name_text="",
                      stack=None, stack_text="", is_hero=False, is_dealer=False,
                      action=None, has_cards=i < lit)
            for i in range(n)]


def test_deal_rise_starts_a_hand_when_the_button_is_hidden():
    """The lit-seat count only falls within a hand -- nobody un-folds -- so a
    rise is the next hand being dealt. It is the one primary signal that
    survives the button being occluded for a long stretch, which on a 300s
    parse ran to 79 consecutive frames.
    """
    rows = [_table(T1, seats=_lit_seats(9, k), dealer=None)
            for k in (6, 4, 2, 2, 8, 8)]
    s = table_sessions(_states(rows), "vid")[0]
    bounds = hand_boundaries(s.observations)
    assert [b.frame for b in bounds] == [5], [(b.frame, b.reasons) for b in bounds]
    assert any("seats dealt in" in r for r in bounds[0].reasons)
    print("deal rise                ok (hand starts with no button at all)")


def test_folding_alone_never_starts_a_hand():
    """Within a hand the count only falls. A falling count must never cut."""
    rows = [_table(T1, seats=_lit_seats(9, k), dealer=None)
            for k in (9, 8, 6, 5, 3, 2)]
    s = table_sessions(_states(rows), "vid")[0]
    assert hand_boundaries(s.observations) == []


def test_deal_animation_dip_is_not_a_deal():
    """The dealing animation slides cards over the plates and drops the count
    for a single frame (8, 3, 9). Without the median filter that reads as a
    mass fold followed by a fresh deal."""
    from railbird.tracker import _median3

    assert _median3([8, 8, 3, 9, 8]) == [8, 8, 8, 8, 8]
    assert _median3([1, 1, 8, 8]) == [1, 1, 8, 8]


def test_waiting_for_blinds_is_not_a_fold():
    """A player who sits down mid-orbit is seated but not dealt in until the
    blinds reach them. Counting that as a fold would put a hand in their
    VPIP/PFR denominator that they were never offered.
    """
    def row(dealer, *lit):
        return _table(T1, dealer=dealer, seats=[
            SeatState(seat=i, anchor=(0.1 + 0.3 * i, 0.9), name=f"p{i}",
                      name_text="", stack=None, stack_text="", is_hero=False,
                      is_dealer=False, action=None, has_cards=v)
            for i, v in enumerate(lit)])

    # Hand one, then a deal that lights two of the three seats. Seat 1 sat
    # down during hand one and is still waiting for the blinds.
    #
    # The button ADVANCES between the two, which it used not to in this
    # fixture: the disc read seat 2 in both hands, and two consecutive hands
    # on one button is a thing poker cannot do. `_rejoin_one_hand` reads it
    # the way the rules do -- as one hand cut in two -- and rejoined them, so
    # the fixture was asserting against a table state that cannot occur. What
    # the test is actually about, seat 1 being seated and not dealt in, is
    # untouched by moving the disc.
    rows = [row(2, True, True, True), row(2, False, False, False),
            row(2, False, False, False), row(0, True, False, True),
            row(0, True, False, True), row(0, False, False, True)]
    s = table_sessions(_states(rows), "vid")[0]
    hands = build_hands(s)
    assert len(hands) == 2, [(h.frame_start, h.frame_end) for h in hands]
    by = {x.seat: x for x in hands[1].seats}
    assert by[0].dealt_in is True and by[0].has_cards is False      # folded
    assert by[1].dealt_in is False and by[1].has_cards is False     # waiting
    assert by[2].dealt_in is True and by[2].has_cards is True       # still in
    print("waiting for blinds       ok (not dealt in is distinct from folded)")


def test_dealt_in_is_unknown_when_the_deal_was_not_seen():
    """With the hand's start unobserved, a player who folded before the first
    frame looks exactly like one who was never dealt in. That is None, not
    False -- guessing either way corrupts a stat denominator."""
    rows = [_table(T1, dealer=2, seats=[
        SeatState(seat=0, anchor=(0.5, 0.9), name="x", name_text="", stack=None,
                  stack_text="", is_hero=False, is_dealer=False, action=None,
                  has_cards=False)]) for _ in range(3)]
    s = table_sessions(_states(rows), "vid")[0]
    hand = build_hands(s)[0]
    assert hand.seats[0].dealt_in is None


def test_a_hole_pair_read_twice_beats_one_card_read_twenty_times():
    """The persistence test counts FRAMES, and the board refuses impostors.

    Both halves of this were wrong, and both cost real cards.

    It used `_frames(MIN_CARD_S, fps)` -- two seconds -- which meant the two
    agreeing frames its own note asks for at the 1 fps it was written for, and
    SIXTEEN frames at the 8 fps the ingest runs now. That is stricter than
    every exposure the same note measures as real: 3 frames at a fast
    showdown, 6-14 for the hero's own cards. So a pair that had been read was
    discarded and the seat came back holding one card -- of 1355 half-read
    seats over 23 recordings, 280 had shown two cards in some frame and 811
    are the hero's, whose cards are face up all hand.

    The flop in FLIGHT, which that threshold existed to refuse, is refused by
    a rule instead: during the deal two board cards can group as a pair whose
    centroid falls near a chair, and at 8 fps the animation outlasts any frame
    count worth using. But those cards end up ON THE BOARD, and one card
    cannot be in two places, so a candidate pair whose every card is in the
    hand's board is dropped however often it was read.
    """
    def hero_with(cards, **kw):
        st = _seat(4, "Hero", 50.0, hero=True, lit=True, **kw)
        st.hole_cards = list(cards)
        return st

    def session(pair, pair_frames):
        rows = [_table(T1, pot=3.0, dealer=2, board=[],
                       seats=[hero_with(pair[:1]),
                              _seat(6, "V", 40.0, lit=True)])] * 10
        rows += [_table(T1, pot=6.0, dealer=2, board=FLOP,
                        seats=[hero_with(pair),
                               _seat(6, "V", 40.0, lit=True)])] * pair_frames
        rows += [_table(T1, pot=6.0, dealer=2, board=FLOP,
                        seats=[hero_with(pair[:1]),
                               _seat(6, "V", 40.0, lit=True)])] * 10
        rows += [_table(T1, pot=0.0, dealer=3, board=[],
                        seats=[hero_with([]),
                               _seat(6, "V", 40.0, lit=True)])] * 8
        return build_hands(table_sessions(_states(rows), "vid")[0])[0]

    # Two frames of the pair beat twenty of one card. Under the old rule at
    # this rate the pair needed two frames too -- at 8 fps it needed sixteen,
    # which is the regression this pins.
    assert session(["Qs", "2d"], 2).seats[0].hole_cards == ["Qs", "2d"]
    # One frame is still a flicker, which is what the note measured.
    assert session(["Qs", "2d"], 1).seats[0].hole_cards == ["Qs"]
    # And the flop in flight is not a PAIR, however long it is read for: both
    # cards are on this hand's board.
    flight = session(FLOP[:2], 20)
    assert flight.seats[0].hole_cards != list(FLOP[:2]), flight.seats[0].hole_cards
    # What is left of it stays, and the hand carries the contradiction. The
    # rule says one of the two reads is wrong, never which, so resolving it in
    # the board's favour would be an answer the evidence does not hold -- and
    # MEASURED, it was also a loss: applying the board rule to a lone card as
    # well took the half-read fault from 1192 hands to 1365.
    assert flight.seats[0].hole_cards == [FLOP[0]], flight.seats[0].hole_cards
    assert flight.validity == "partial", flight.validity
    assert any("two places at once" in (o.cost or "")
               for o in flight.occlusions), [o.cost for o in flight.occlusions]
    print("hole pair persistence   ok (frames, and the board is not a pair)")


def _hero(hole=None, action=None, lit=None):
    s = _seat(4, "Hero", 48.0, hero=True, action=action, lit=lit)
    if hole:
        s.hole_cards = list(hole)
    return s


def _three_hands(board, hole=None):
    """Three hands at one table; the middle one is the one under test, so it
    is bounded on both sides and cannot be flagged merely for truncation.

    Each hand opens on empty felt, because that is what a real hand does and
    hand_boundaries will not place a boundary anywhere else -- boards are
    swept between hands. A fixture whose second hand showed a board from its
    very first frame was asking the tracker to find a hand that cannot exist.
    """
    rows = [_table(T1, pot=9.9, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=[_hero()])] * 5
    rows += [_table(T1, pot=3.3, dealer=2, board=[], seats=[_hero(hole)])] * 3
    rows += [_table(T1, pot=3.3, dealer=2, board=list(board),
                    seats=[_hero(hole, action="check")])] * 5
    rows += [_table(T1, pot=2.9, dealer=3, board=[], seats=[_hero()])] * 5
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 3, [(h.frame_start, h.frame_end) for h in built]
    return built[1]


def test_a_two_card_board_is_not_a_board():
    """A board is dealt 3 then 1 then 1, so it is 0, 3, 4 or 5 cards. The board
    kept is the FULLEST seen across the hand, so 1 or 2 is not a street caught
    mid-deal -- it is cards that were there and never read. A tournament
    overlay sat across the felt and cost a third of a flop, and the hand was
    being reported `ok`."""
    from railbird.tracker import INCOMPLETE

    for board, legal in ((["Ah", "Kd"], False), (["Ah"], False),
                         (FLOP, True), ([], True),
                         (FLOP + ["2d"], True), (FLOP + ["2d", "9s"], True)):
        h = _three_hands(board)
        costs = [o.cost for o in h.occlusions if o.cause == INCOMPLETE]
        said = any("no street deals" in c for c in costs)
        assert said != legal, (board, h.validity, costs)
        # Every fault demotes now, so the board's own legality is read off
        # whether an ACTIONS fault blames the board rather than off validity.
        board_fault = any("no street deals" in (o.cost or "")
                          and o.breaks == "actions" for o in h.occlusions)
        assert board_fault != legal, (board, costs)
    print("board legality           ok (1 and 2 card boards flagged)")


def test_a_card_cannot_be_in_two_places():
    """A duplicate does not say WHICH read is wrong, only that one of them is,
    so the hand must stop reading as complete -- but it is still kept."""
    from railbird.tracker import CONTRADICTION

    h = _three_hands(FLOP, hole=["Ah", "2s"])        # Ah is also on the flop
    assert h.validity == "partial", h.validity
    costs = [o.cost for o in h.occlusions if o.cause == CONTRADICTION]
    assert any("two places at once" in c and "Ah" in c for c in costs), costs
    assert h.seats[0].hole_cards == ["Ah", "2s"]     # kept, not scrubbed

    clean = _three_hands(FLOP, hole=["Qs", "2s"])
    assert not any("two places at once" in (o.cost or "")
                   for o in clean.occlusions), [o.cost for o in clean.occlusions]
    print("duplicate card           ok (contradiction, not omission)")


def test_a_badge_over_the_plate_does_not_get_a_vote():
    """GG paints the action badge across the name plate, so a frame with one up
    is a bad witness for the name -- OCR returns part badge, part name.

    Measured on the corpus: a read taken while a badge was up disagreed with
    its own seat's modal name 65.1% of the time (54 of 83) against 7.1% with
    no badge. Here the badge frames are the MAJORITY, so a plain vote would
    adopt the mangled string; the clean minority must still win.
    """
    rows = []
    for f in range(12):
        # Three clean reads, nine mangled by a 'Post Blind(s)' badge.
        if f < 3:
            st = _seat(0, "Zayveapoker_777", 100.0, hero=True)
        else:
            st = _seat(0, "Zayveapoker_/77", 100.0, hero=True, action="post")
        rows.append(_table(T1, board=FLOP, pot=1.0, dealer=0, seats=[st]))
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert hands, "no hand built"
    seat = hands[0].seats[0]
    assert seat.name_raw == "Zayveapoker_777", seat.name_raw
    assert seat.name_confidence == 1.0, seat.name_confidence
    print("badge over the plate     ok (excluded from the name vote)")


def test_an_all_badge_hand_still_gets_a_name():
    """If a badge was up for every frame there is nothing clean to fall back
    to, and a noisy name beats no name at all."""
    rows = [_table(T1, board=FLOP, pot=1.0, dealer=0,
                   seats=[_seat(0, "Tootall69", 50.0, hero=True, action="post")])
            for _ in range(6)]
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert hands and hands[0].seats[0].name_raw == "Tootall69"
    print("badge for the whole hand ok (falls back rather than losing it)")


def test_a_one_frame_stack_glitch_is_outvoted():
    """A stack changes the moment its owner acts, so it cannot be voted across
    the hand -- but the opening run should be constant, and a misread there is
    the measured shape: one frame off, then the number returns.

    Before this the hand took the FIRST readable stack, so a glitch on the
    opening frame became the recorded starting stack outright.
    """
    from railbird.tracker import _opening_stack

    # The measured glitch shape: one frame off, then the number returns.
    assert _opening_stack([100.0, 170.0, 100.0, 100.0]) == (100.0, 0.75)
    # A clean read is unanimous.
    assert _opening_stack([21.7, 21.7, 21.7]) == (21.7, 1.0)
    # A real change -- confirmed by the next read -- ends the run, so the
    # post-bet stack never dilutes the opening one.
    assert _opening_stack([100.0, 100.0, 99.0, 99.0, 99.0]) == (100.0, 1.0)
    assert _opening_stack([None, None]) == (None, None)

    # Honest limit: a glitch on the FIRST frame followed by the true value is
    # indistinguishable from posting a blind -- both are a confirmed decrease.
    # The rule keeps the earlier value, so this one is NOT recovered.
    assert _opening_stack([23.2, 21.7, 21.7, 21.7]) == (23.2, 1.0)
    print("opening stack            ok (glitch outvoted, real change ends run)")


def test_one_misread_board_frame_does_not_split_a_hand():
    """The board-cleared signal was the most easily fooled of the three.

    Taken raw, a SINGLE bad frame split a hand in two, and the fragment after
    the split had no preflop in it. On the real corpus that produced 20% of
    hands shorter than 8 seconds against a 29-second median, 18 of which had
    reached the flop, and left 24% of all flop-reaching hands with no preflop
    action at all -- which is what made VPIP look understated. The trigger
    seen at 8 fps was a board reading 5 -> 1 -> 5 across three frames.

    Two defects, so two cases: a board of 1 or 2 cards is IMPOSSIBLE rather
    than short -- no street deals one or two cards -- and a lone dip to a
    legal length must not fire the signal either.
    """
    # Every frame carries a seat plate and a pot, because a real swept felt
    # does: the plates stay put between hands. A frame with no plates, no pot
    # and no board read nothing at all, and is carried over rather than
    # believed -- see TableState.unread -- so a fixture without them tests a
    # frame shape the reader cannot produce.
    def bounds(lengths):
        rows = [_table(T1, board=["Xx"] * n, dealer=2, pot=3.3,
                       seats=[_hero()]) for n in lengths]
        s = table_sessions(_states(rows), "vid")[0]
        return [r for b in hand_boundaries(s.observations) for r in b.reasons]

    cleared = lambda rs: [r for r in rs if r.startswith("board cleared")]

    # The real misread: a length no street can deal.
    assert not cleared(bounds([5, 5, 5, 1, 5, 5, 5])), \
        "a 5->1->5 misread still split the hand"
    assert not cleared(bounds([3, 3, 3, 2, 3, 3, 3])), \
        "a 3->2->3 misread still split the hand"

    # A one-frame dip to a legal length is still a blip, not a new deal.
    assert not cleared(bounds([5, 5, 5, 0, 5, 5, 5])), \
        "a single-frame 5->0 dip still split the hand"

    # A TWO-frame misread is past what a three-frame median can reject, so
    # the drop also has to HOLD before it is believed.
    assert not cleared(bounds([5, 5, 5, 0, 0, 5, 5, 5])), \
        "a two-frame 5->0->5 misread still split the hand"

    # A genuine new hand must STILL fire, or the filter has bought its
    # stability by going blind.
    assert cleared(bounds([5, 5, 5, 0, 0, 0, 0, 3])), \
        "a real board clear was filtered away"
    # ...including one at the very end, where there are no later frames to
    # confirm it: absence of contradiction is all there can be.
    assert cleared(bounds([5, 5, 5, 5, 0])), \
        "a clear at the end of a session was filtered away"
    print("board clear              ok (blip rejected, real clear kept)")


def test_a_table_the_hero_never_sat_at_does_not_flag_for_a_missing_hero():
    """Filming a table is not a failed parse.

    A recording can be made of tables the hero is only watching -- on the
    waiting list, or filming. Every hand then has no hero, and judging that as
    an incomplete record flagged 100% of one real 75-hand session while 367 of
    373 seat stacks read cleanly.

    The distinction is per table session, not per hand: inside one hand "no
    hero found" looks identical whether they were absent or missed.
    """
    from railbird.model import Action, Hand, Seat, TableId
    from railbird.tracker import _validity

    def a_hand():
        return Hand(hand_id="h", video_id="v", table_session_id="ts",
                    table=TableId(game="NLHA", pool="Purple", table_no="23",
                                  sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                    frame_start=0, frame_end=10, hero_seat=None,
                    button_seat=3, seats=[Seat(seat=1, name_raw="x", has_cards=True)],
                    actions=[Action(street="preflop", seq=0, seat=1,
                                    kind="fold")],
                    board=[])

    from railbird.tracker import HERO

    seated, faults = _validity(a_hand(), False, False, hero_seated=True)
    hero_faults = [f for f in faults if "hero" in f[1]]
    assert hero_faults, \
        "a hero who was at the table and went unread is still a fault"
    assert hero_faults[0][2] == HERO, hero_faults
    # It demotes, as every fault now does (see tracker.DEMOTES).
    assert seated == "partial", seated

    watching, faults = _validity(a_hand(), False, False, hero_seated=False)
    assert not any("hero" in cost for _, cost, _breaks in faults), \
        "a table the hero never sat at must not flag for a missing hero"
    assert watching == "ok", "nothing else about the hand was wrong"
    print("railing a table raises nothing; a missed hero flags but does not demote")


def test_a_boundary_is_not_believed_while_cards_are_on_the_felt():
    """A hand cannot begin while there is a board, so a signal firing there is
    misfiring mid-hand.

    The button is the tracker's most trusted signal and it still loses to
    this: its measured failure mode is a misread that holds for two frames,
    which is exactly long enough to fire. Here it fires on the turn card, and
    the felt overrules it.

    The weaker version of this rule -- veto only where the board GREW --
    changed nothing at all on a 300s span, because these splits fire where a
    flicker returns rather than where the board grows.
    """
    rows = [_table(T1, pot=3.3, dealer=2, board=FLOP, seats=[_hero()])] * 4
    # The turn lands, and the dealer reads one seat over from there on.
    rows += [_table(T1, pot=6.0, dealer=3, board=FLOP + ["2d"],
                    seats=[_hero()])] * 6
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 1, [(h.frame_start, h.frame_end, h.board) for h in built]
    assert len(built[0].board) == 4, built[0].board


def test_a_suppressed_boundary_is_moved_to_the_sweep_not_discarded():
    """A button move while the board is up is still a hand boundary -- it is
    just late, because the button is occluded exactly when it moves and can
    stay dark for long stretches. Discarding it merged two hands into one
    record; it now slides to the frame where the previous board was swept.

    Measured: 12 of 61 candidates on a 300s span were suppressed and TEN were
    button moves. Recovering them cut seats committing chips after folding
    from 34 to 27 and the per-table hand-count error against the button
    advances from 18 to 16.
    """
    # Hand one runs to the river; its board is swept; hand two is dealt and
    # reaches its own flop before the button move is finally read.
    rows = [_table(T1, pot=9.9, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=[_hero()])] * 4
    rows += [_table(T1, pot=3.3, dealer=1, board=[], seats=[_hero()])] * 4
    rows += [_table(T1, pot=6.0, dealer=2, board=FLOP, seats=[_hero()])] * 4
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 2, [(h.frame_start, h.frame_end, h.board) for h in built]
    # The second hand must start at the SWEEP, so that it owns its own
    # preflop. Sliding to the last empty frame instead put the boundary right
    # before the flop and handed it a board with no preflop at all.
    assert built[1].frame_start == 5, [h.frame_start for h in built]
    assert built[0].board == FLOP + ["2d", "9s"]


def test_two_settled_buttons_in_one_record_is_flagged():
    """When no empty felt exists to place the boundary on, the record really
    is two hands. The button advances once per hand, so this is a rule, and
    flagging beats guessing a split: every action in it is real, only the
    grouping is wrong, so `WHERE validity = 'ok'` keeps it out of the stats
    while nothing is discarded."""
    from railbird.tracker import CONTRADICTION

    rows = [_table(T1, pot=3.3, dealer=1, board=FLOP, seats=[_hero()])] * 4
    rows += [_table(T1, pot=6.0, dealer=2, board=FLOP, seats=[_hero()])] * 4
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 1, [(h.frame_start, h.frame_end) for h in built]
    h = built[0]
    assert h.validity == "partial", h.validity
    assert any(o.cause == CONTRADICTION and "more than one hand" in o.cost
               for o in h.occlusions), [(o.cause, o.cost) for o in h.occlusions]


def test_a_real_new_hand_still_starts_when_the_board_is_swept():
    """The veto must not cost a genuine boundary: a cleared board is a DROP,
    and the next hand's flop comes long after it."""
    rows = [_table(T1, pot=9.9, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=[_hero()])] * 5
    rows += [_table(T1, pot=3.3, dealer=2, board=[], seats=[_hero()])] * 5
    rows += [_table(T1, pot=6.0, dealer=2, board=FLOP, seats=[_hero()])] * 5
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 2, [(h.frame_start, h.frame_end, h.board) for h in built]


def test_a_misread_pool_name_does_not_fork_a_table_in_two():
    """The title is the table's identity, so one bad character forks it.

    Measured on a 1436x1052 recording: 27 of 75 hands read "Punrple" for
    "Purple", which turned 6 real tables into 38 table sessions and flagged
    half the hands as truncated for being the first or last of a session of
    one. Correcting the pool took it to 6 sessions and 43 hands.

    The correction must be evidence from the recording itself, never a
    hardcoded list of GG's pools: a pool that is simply new has to survive.
    """
    from railbird.tracker import _canonical_pools, _edits, _pool_group

    assert _edits("Purple", "Punrple") == 1
    assert _edits("Purple", "Punple") == 1
    assert _edits("Purple", "Bronze") > 2, "real pool names stay far apart"

    def state(frame, pool, table_no="35"):
        tid = TableId(game="NLHA", pool=pool, table_no=table_no,
                      sb=0.25, bb=0.5, ante=0.1, bracket_n=9)
        fs = FrameState(frame_index=frame, width=1436, height=1052)
        fs.tables.append(TableState(slot=0, bbox=(0, 0, 715, 522), clipped=(),
                                    title_text="", table=tid, max_seats=9,
                                    layout="9max"))
        return fs

    states = [state(i, "Purple") for i in range(8)]
    states += [state(8, "Punrple"), state(9, "Punple")]
    fixes = _canonical_pools(states)
    group = _pool_group(states[0].tables[0].table)
    assert fixes.get(group + ("Punrple",)) == "Purple"
    assert fixes.get(group + ("Punple",)) == "Purple"
    assert group + ("Purple",) not in fixes, "the common reading is not rewritten"

    # A pool nobody has seen before must survive untouched, even alone.
    novel = [state(i, "Sapphire") for i in range(4)]
    assert _canonical_pools(novel) == {}

    # Two real pools that happen to share a table number must NOT merge, and
    # they will not, because their names are nowhere near each other.
    mixed = [state(i, "Purple") for i in range(6)] + [state(6, "Bronze")]
    assert _canonical_pools(mixed) == {}
    print("misread pool names merge; real and novel pool names do not")


def test_a_title_cut_short_rejoins_the_table_it_was_cut_from():
    """The ante is in the key, so a cut title forks the table on the ante.

    A narrow window shows "NLHA Red 12 - $0.10 / $0.25" and a wide one shows
    the same table with "($0.05) [8]". `TableId.key()` holds the ante, so
    those are two tables, one of them with a session per frame-run -- which is
    the whole fault this vote exists to close. The table states its own ante
    wherever the window is wide enough; the reads that were cut take it.
    """
    from railbird.tracker import _ante_group, _canonical_antes, canonicalise

    def state(frame, ante, game="NLHA"):
        tid = TableId(game=game, pool="Red", table_no="12",
                      sb=0.1, bb=0.25, ante=ante, bracket_n=None)
        fs = FrameState(frame_index=frame, width=1920, height=1080)
        fs.tables.append(TableState(slot=0, bbox=(0, 0, 620, 460), clipped=(),
                                    title_text="", table=tid, max_seats=9,
                                    layout="9max"))
        return fs

    states = [state(i, 0.05) for i in range(4)] + [state(i, None)
                                                   for i in range(4, 20)]
    antes = _canonical_antes(states)
    assert antes[_ante_group(states[0].tables[0].table)] == 0.05

    fix = canonicalise(states)
    keys = {fix(fs.tables[0].table).key() for fs in states}
    assert len(keys) == 1, "one table, one key, however the title was cut"

    # A table that NEVER shows an ante keeps None rather than borrowing one
    # from a different table.
    never = [state(i, None) for i in range(6)]
    assert _canonical_antes(never) == {}
    assert canonicalise(never)(never[0].tables[0].table).ante is None


def test_a_misread_game_name_does_not_fork_a_table_either():
    """Same vote as the pool, on the other text field.

    One recording read "WNLHA" for "NLHA" on 574 window reads across three
    tables, plus "NUHA" and "NCHA" on a dozen more. Each variant is a key of
    its own, so each is a table of its own.
    """
    from railbird.tracker import _canonical_games, _game_group

    def state(frame, game):
        tid = TableId(game=game, pool="Red", table_no="15",
                      sb=0.1, bb=0.25, ante=0.05, bracket_n=None)
        fs = FrameState(frame_index=frame, width=1920, height=1080)
        fs.tables.append(TableState(slot=0, bbox=(0, 0, 620, 460), clipped=(),
                                    title_text="", table=tid, max_seats=9,
                                    layout="9max"))
        return fs

    states = [state(i, "NLHA") for i in range(10)] + [state(10, "WNLHA"),
                                                      state(11, "NUHA")]
    fixes = _canonical_games(states)
    group = _game_group(states[0].tables[0].table)
    assert fixes.get(group + ("WNLHA",)) == "NLHA"
    assert fixes.get(group + ("NUHA",)) == "NLHA"
    # PLO and NLHA are different games at one pool and number over a long
    # recording, and three edits apart, so they must never merge.
    both = [state(i, "NLHA") for i in range(8)] + [state(8, "PLO")]
    assert _canonical_games(both) == {}


def test_a_frame_that_read_nothing_does_not_end_a_hand():
    """Two paths through `read_table` give up before reading anything, and
    both leave a state with no seats, no pot and no board. Taken at face value
    that is a swept felt and a table that all folded at once, so the board and
    lit-seat detectors both fire and a hand is split in two.

    Measured on recording A: three such frames mid-hand split one hand whose
    board, pot and button were IDENTICAL either side of the gap, and the same
    signature appeared three times in one table session. See
    TableState.unread.
    """
    live = _table(T1, board=FLOP, pot=13.3, dealer=3, seats=[_hero()])
    blank = _table(T1)                      # nothing read: no seats, no pot
    assert blank.unread and not live.unread
    rows = [live] * 6 + [blank] * 3 + [live] * 6
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 1, [(h.frame_start, h.frame_end) for h in built]


def test_the_button_never_returns_to_a_seat_it_left():
    """A -> B -> A cannot happen: the button advances one seat and does not
    come back. The hold filter cannot catch these because the flicker is
    between two ADJACENT plates and holds for two to four seconds.

    Measured on recording A: 11 of 30 advances over four table sessions were
    impossible returns, 10 of them in one session reading
    3,4,3,4,3,4,3,4,3,4,5,6,5,6 -- an oscillation, not a button going round a
    table. Enforcing the rule took that session from 9 records to 6 against 6
    real advances, an exact hand count where it had been out by five.
    """
    runs = lambda raw: [v for v, _a, _b in _runs(_stable_buttons(raw, hold=2))]

    # The unambiguous case: the excursion is the minority reading on BOTH
    # sides, so it is the misread.
    assert runs([3] * 8 + [4] * 2 + [3] * 8) == [3]
    # A real advance is untouched, however short the hand.
    assert runs([3] * 8 + [4] * 8) == [3, 4]
    assert runs([6, 6, 7, 7, 8, 8, 0, 0]) == [6, 7, 8, 0]
    # Ambiguous: a LONG middle run between two short ones. The rule says one
    # side is wrong but not which, so neither is touched.
    assert runs([3] * 2 + [4] * 9 + [3] * 2) == [3, 4, 3]
    # A gap does not end a run -- the button is occluded exactly when it moves.
    assert runs([3] * 4 + [None] * 3 + [3] * 4) == [3]


def test_any_fault_at_all_demotes_a_hand():
    """`ok` means "nothing is wrong with this record", not "good enough".

    DECIDED by the user, 2026-12-12: a flagged hand counts in no statistic.
    Every tag in BREAKS demotes, so the peripheral faults that used to leave a
    hand usable -- an unread hero hole card, a seat plate nobody could read,
    an unknown outcome, an uncorroborated button -- now take it out of every
    denominator. The reply to the bias that costs is to make flags rarer, not
    to tolerate them.

    Every fault is still written to `occlusions` with its tag beside it, so
    none of this is discarded, all of it is filterable, and the per-flag cost
    stays measurable.
    """
    from railbird.model import Action, Hand, Seat, TableId
    from railbird.tracker import ACTIONS, CARDS, DEMOTES, IDENTITY, _validity

    def a_hand(**kw):
        base = dict(hand_id="h", video_id="v", table_session_id="ts",
                    table=TableId(game="NLHA", pool="Purple", table_no="23",
                                  sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                    frame_start=0, frame_end=10, hero_seat=4, button_seat=3,
                    seats=[Seat(seat=1, name_raw="x", has_cards=True)],
                    actions=[Action(street="preflop", seq=0, seat=1,
                                    kind="fold")], board=[])
        return Hand(**(base | kw))

    # A clean record is still the only `ok` one.
    v, faults = _validity(a_hand(), False, False)
    assert v == "ok", (v, faults)
    assert faults == [], faults

    # Peripheral: recorded, tagged, and now demoting too.
    half = a_hand(seats=[Seat(seat=1, name_raw="x", hole_cards=["Ah"], has_cards=True)])
    v, faults = _validity(half, False, False)
    assert v == "partial", (v, faults)
    assert [f[2] for f in faults] == [CARDS], faults

    nameless = a_hand(seats=[Seat(seat=1, name_raw=None, has_cards=True)])
    v, faults = _validity(nameless, False, False)
    assert v == "partial", (v, faults)
    assert [f[2] for f in faults] == [IDENTITY], faults

    # Betting: demotes, as it always did.
    v, faults = _validity(a_hand(), True, False)
    assert v == "partial", (v, faults)
    assert [f[2] for f in faults] == [ACTIONS], faults

    v, faults = _validity(a_hand(button_seat=None), False, False)
    assert v == "partial" and faults[0][2] == ACTIONS, faults

    # A board no street can deal is ACTIONS, not CARDS: the board is what says
    # which street an action belongs to.
    v, faults = _validity(a_hand(board=["Ah", "Kd"]), False, False)
    assert v == "partial", (v, faults)
    assert [f[2] for f in faults] == [ACTIONS], faults

    # Nothing a fault can carry leaves a hand `ok`.
    assert set(DEMOTES) == set(BREAKS)


def test_a_record_with_no_action_at_all_did_not_witness_a_hand():
    """A span of frames showing a table is not evidence of a hand being played.

    Without this the flag model fabricates zeros. `vpip_opp` is 1 for every
    dealt seat and `vpip` is 0 unless something was seen, so a 4-frame
    fragment where nothing was read writes nine "had the chance and declined"
    rows from no evidence at all. Measured on one video: 204 of 880 clean
    hands spanned ten frames or fewer, and 36.7% of dealt seat-hands had no
    preflop action -- 25.5% on fragments against 78.7% on hands of real
    length. The fragments are where the deflation comes from.

    Tagged ACTIONS, so it demotes and the battery's `validity = 'ok'` filter
    keeps those rows out. The record is still written, as always.
    """
    from railbird.model import Action, Hand, Seat, TableId
    from railbird.tracker import ACTIONS, INCOMPLETE, _validity

    def a_hand(actions):
        return Hand(hand_id="h", video_id="v", table_session_id="ts",
                    table=TableId(game="NLHA", pool="Purple", table_no="23",
                                  sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                    frame_start=0, frame_end=10, hero_seat=4, button_seat=3,
                    seats=[Seat(seat=1, name_raw="x", has_cards=True)], actions=actions,
                    board=[])

    v, faults = _validity(a_hand([]), False, False)
    assert v == "partial", (v, faults)
    assert [(f[0], f[2]) for f in faults] == [(INCOMPLETE, ACTIONS)], faults
    assert "no action of any kind" in faults[0][1], faults

    # The blinds are posted by the dealer, not chosen by a player, so a record
    # holding only posts has still witnessed nothing.
    posts = [Action(street="preflop", seq=0, seat=1, kind="post", amount=0.5),
             Action(street="preflop", seq=1, seat=1, kind="ante", amount=0.1)]
    v, faults = _validity(a_hand(posts), False, False)
    assert v == "partial", (v, faults)

    v, faults = _validity(
        a_hand([Action(street="preflop", seq=0, seat=1, kind="fold")]),
        False, False)
    assert v == "ok", (v, faults)
    print("no action observed      ok (a fragment is not a hand)")


def test_street_presence_separates_never_came_from_never_seen():
    """Gate B (docs/stats.md): who still held cards when each street came.

    This is what `Saw Flop %` and `WTSD` are made of, and it needs no action
    ORDER -- a frame showing three board cards says who was still in on the
    flop without saying who bet first. tracker already read `has_cards` per
    seat per frame and already had the board beside it; it collapsed both to
    one end-of-hand value and threw the rest away.

    The three states have to stay three. Coercing "never observed" to "did
    not see it" would count a street nobody watched as one the player had
    folded before, which is a different claim and a false one.
    """
    from railbird.tracker import _presence

    class R:
        def __init__(self, lit): self.has_cards = lit

    # The flop came and the seat was lit through it.
    reads, boards = [R(True)] * 4, [0, 0, 3, 3]
    assert _presence(reads, boards, 3, False)[0] is True

    # The flop came and the seat was dark for all of it: they folded.
    reads = [R(True), R(True), R(False), R(False)]
    assert _presence(reads, boards, 3, False)[0] is False

    # The hand ended preflop, so nobody saw a flop. That is False, not None --
    # it is a fact about the hand, not a gap in the record.
    assert _presence([R(True)] * 4, [0] * 4, 0, False)[0] is False

    # ... but if the record is cut short we do not know whether it came.
    assert _presence([R(True)] * 4, [0] * 4, 0, True)[0] is None

    # The flop came but this seat was only read once in it: not enough.
    assert _presence([R(True)] * 4, [0, 0, 0, 3], 3, False)[0] is None

    # Streets are independent: in on the flop, gone by the turn.
    reads = [R(True), R(True), R(False), R(False)]
    flop, turn, river, show = _presence(reads, [3, 3, 4, 4], 4, False)
    assert (flop, turn) == (True, False), (flop, turn)
    # The hand ended on the turn, so the river never came: False, not None.
    # A street that did not happen is a fact about the hand; only a street
    # that happened unwatched is a gap.
    assert river is False and show is False, (river, show)

    # Showdown is presence carried to the last river frame.
    seen = _presence([R(True)] * 2, [5, 5], 5, False)
    assert seen == (True, True, True, True), seen
    gone = _presence([R(True), R(False)], [5, 5], 5, False)
    assert gone[2] is True and gone[3] is False, gone


def test_a_record_that_never_shows_the_hand_ending_knows_no_street_never_came():
    """"Three cards and nobody at showdown" means two different things.

    From a record that shows the hand ending it means the hand ended on the
    flop: the turn never came, which is False. From a record that stops with
    four plates still lit and three cards down it means the turn and river
    went unwatched, which is None. The two were indistinguishable and both
    came out False, so every such hand put a 0 in WTSD's numerator for a
    showdown nobody had looked at. 16 of 35 hands on one video are this.

    A hand ends with one player left or with five cards out. The flag it sets
    (tracker.OUTCOME) deliberately does not demote the hand -- the betting up
    to that point is fine -- so the correction has to land in the presence
    flags themselves rather than in a filter.
    """
    lead = [_table(T1, pot=9.9, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=[_hero(lit=True),
                          _seat(6, "Villain", 40.0, lit=False)])] * 5
    rows = lead + [_table(T1, pot=3.3, dealer=2, board=[],
                   seats=[_hero(action="check", lit=True),
                          _seat(6, "Villain", 40.0, lit=True)])] * 4
    rows += [_table(T1, pot=6.0, dealer=2, board=FLOP,
                    seats=[_hero(action="check", lit=True),
                           _seat(6, "Villain", 40.0, lit=True)])] * 5
    rows += [_table(T1, pot=2.9, dealer=3, board=[],
                    seats=[_hero(lit=True),
                           _seat(6, "Villain", 40.0, lit=True)])] * 5
    built = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(built) == 3, [(x.frame_start, x.frame_end) for x in built]
    h = built[1]
    assert len(h.seats) == 2
    # Both plates still lit on a three-card board: this record did not watch
    # the hand finish, so the turn is unknown and so is the showdown.
    assert all(s.has_cards is True for s in h.seats), \
        [(s.seat, s.has_cards) for s in h.seats]
    for s in h.seats:
        assert s.saw_flop is True, (s.seat, s.saw_flop)
        assert s.saw_turn is None, (s.seat, s.saw_turn)
        assert s.saw_river is None, (s.seat, s.saw_river)
        assert s.saw_showdown is None, (s.seat, s.saw_showdown)
    from railbird.tracker import CONTRADICTION, OUTCOME
    # ...and yet the hand is NOT faulted for failing to show its ending,
    # because the felt clears in the frames right after this record -- which
    # is where every hand's ending lands, since a boundary is placed on the
    # first frame of the empty felt. The two questions are different: the
    # HAND ended (the sweep says so), while whether the TURN came is unknown
    # (a stalled board read looks just like a hand that ended on the flop).
    assert not [o for o in h.occlusions
                if o.cause == CONTRADICTION and o.breaks == OUTCOME], \
        [(o.cause, o.breaks, o.cost) for o in h.occlusions]
    assert h.validity == "ok", (h.validity,
                                [(o.breaks, o.cost) for o in h.occlusions])

    # One survivor on a three-card board IS a hand ending: the turn never came.
    rows2 = lead + [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=[_hero(action="check", lit=True),
                           _seat(6, "Villain", 40.0, lit=True)])] * 4
    rows2 += [_table(T1, pot=6.0, dealer=2, board=FLOP,
                     seats=[_hero(action="check", lit=True),
                            _seat(6, "Villain", 40.0, action="fold",
                                  lit=False)])] * 5
    rows2 += [_table(T1, pot=2.9, dealer=3, board=[],
                     seats=[_hero(lit=True),
                            _seat(6, "Villain", 40.0, lit=True)])] * 5
    done = build_hands(table_sessions(_states(rows2), "vid")[0])[1]
    hero = [s for s in done.seats if s.seat == 4][0]
    assert hero.saw_turn is False, hero.saw_turn
    assert hero.saw_showdown is False, hero.saw_showdown
    # And the fault still fires where nothing after the record says the hand
    # ended. `_validity` asked of a record alone -- no frames beside it, which
    # is what a synthetic record or one read back off an artifact is -- gets
    # the conservative answer.
    from railbird.model import Action, Hand, Seat, TableId
    from railbird.tracker import _validity
    stuck = Hand(hand_id="h", video_id="v", table_session_id="ts",
                 table=TableId(game="NLHA", pool="Purple", table_no="23",
                               sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                 frame_start=0, frame_end=10, hero_seat=4, button_seat=3,
                 seats=[Seat(seat=1, name_raw="x", has_cards=True),
                        Seat(seat=2, name_raw="y", has_cards=True)],
                 actions=[Action(street="preflop", seq=0, seat=1,
                                 kind="fold")], board=list(FLOP))
    v, faults = _validity(stuck, False, False)
    assert v == "partial", (v, faults)
    assert [f[2] for f in faults] == [OUTCOME], faults
    # Told that the ending WAS seen, the same record raises nothing.
    v, faults = _validity(stuck, False, False, showed_ending=True)
    assert v == "ok", (v, faults)

    # A hand that never read a board cannot be cleared by empty felt. Every
    # frame of a preflop-only hand shows empty felt, and so does every frame
    # after it, so "the felt is empty afterwards" is trivially true there and
    # is no evidence of an ending -- measured, 104 of the 218 hands that
    # looked swept over 23 recordings had never read a board card.
    #
    # What CAN speak for such a record is the button moving on, or cards
    # being dealt: both are rules, not detectors. 831 and 116 of the 962
    # boardless hands respectively; 15 have neither. So the fault stands only
    # where neither arrives, and this pins both halves.
    def preflop_session(after_button, after_seats):
        rows = lead + [_table(T1, pot=3.3, dealer=2, board=[],
                              seats=[_hero(action="check", lit=True),
                                     _seat(6, "Villain", 40.0, lit=True)])] * 8
        rows += [_table(T1, pot=1.5, dealer=after_button, board=[],
                        seats=after_seats)] * 20
        return build_hands(table_sessions(_states(rows), "vid")[0])[1]

    # There is deliberately no frame-level case for "nothing after" here, and
    # the reason is the measurement: 15 of 962. A record ends where the next
    # one begins, and the next one begins because the button moved or cards
    # went out -- so a record with neither in the frames after it is hard to
    # build and rare in footage. The conservative answer is pinned instead on
    # `_validity` asked of a record with no frames beside it, below.
    # The button moves on: the hand is over, by the rules of the game.
    done_pre = preflop_session(3, [_hero(lit=True),
                                   _seat(6, "Villain", 40.0, lit=True)])
    assert not [o for o in done_pre.occlusions if o.breaks == OUTCOME], \
        [(o.breaks, o.cost) for o in done_pre.occlusions]

    # Cards are dealt to a seat that was not in this hand: same conclusion.
    redealt = preflop_session(2, [_hero(lit=True),
                                  _seat(6, "Villain", 40.0, lit=True),
                                  _seat(8, "Third", 30.0, lit=True)])
    assert not [o for o in redealt.occlusions if o.breaks == OUTCOME], \
        [(o.breaks, o.cost) for o in redealt.occlusions]

    print("unconcluded record       ok (no street is known not to have come)")


def test_a_plate_that_was_never_judged_is_not_a_player_still_in_the_hand():
    """`has_cards` is three states, not two, and this is why.

    It used to default to True, with the fallback `dealt_in is not False` when
    no frame judged the plate -- so a seat nobody could read came out as still
    holding cards at the end. Measured on the corpus that produced 36 clean
    hands in which all NINE players survived, which no hand of poker ends
    like, and it quietly defeated every rules-based completeness check: "folds
    plus survivors equals players dealt" cannot be tested when a survivor is
    what unknown decays to.

    seats.SeatRead.has_cards was always bool | None. The unknown was being
    thrown away one layer up, the same way per-street presence was.
    """
    def row(*lit):
        return _table(T1, dealer=2, seats=[
            SeatState(seat=i, anchor=(0.1 + 0.3 * i, 0.9), name=f"p{i}",
                      name_text="", stack=None, stack_text="", is_hero=False,
                      is_dealer=False, action=None, has_cards=v)
            for i, v in enumerate(lit)])

    # A deal, then seat 0 stays lit, seat 1 goes dim, and seat 2's plate is
    # never judged in any frame of the hand.
    rows = [row(False, False, None), row(False, False, None),
            row(True, True, None), row(True, True, None),
            row(True, False, None)]
    s = table_sessions(_states(rows), "vid")[0]
    by = {x.seat: x for x in build_hands(s)[-1].seats}

    assert by[0].has_cards is True,  "a lit plate is a player still in"
    assert by[1].has_cards is False, "a dim plate is a player who folded"
    assert by[2].has_cards is None, \
        "a plate nobody could read must not be reported as still in the hand"
    print("unjudged plate           ok (unknown, not a survivor)")


def test_consecutive_hands_audit_each_others_buttons():
    """The one audit this project gets for free.

    The button advances exactly one OCCUPIED seat per hand, clockwise, and the
    occupied seats are known -- so consecutive hands at one table check each
    other with no ground truth anywhere. Measured across two videos, 92
    adjacent pairs: 66 step by exactly one, 15 do not move at all, which no
    two real consecutive hands do, and 11 jump further. Position is `seats off
    the button`, so one seat out swaps the buckets rather than blurring them.

    Blame is localised. A hand both its neighbours contradict is the wrong
    one; a hand that agrees with one side is merely next to the error, and
    flagging both ends of every disagreement would double the fault.
    """
    from railbird.tracker import POSITION, _audit_buttons
    from railbird.model import Hand, Seat, TableId

    def h(button, seats=(1, 2, 3, 4)):
        return Hand(hand_id=f"h{button}", video_id="v", table_session_id="ts",
                    table=TableId(game="NLHA", pool="Purple", table_no="1",
                                  sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                    frame_start=0, frame_end=9, button_seat=button,
                    seats=[Seat(seat=n, dealt_in=True, has_cards=True)
                           for n in seats],
                    board=[])

    def flagged(hands):
        _audit_buttons(hands)
        return [n for n, x in enumerate(hands)
                if any(o.breaks == POSITION for o in x.occlusions)]

    # A clean orbit: 1 -> 2 -> 3 -> 4, every hand confirmed by a neighbour.
    assert flagged([h(1), h(2), h(3), h(4)]) == []

    # Confirmation from one side is enough: the first and last hand of a
    # session have one neighbour and no more is available. Here the last hand
    # skips a chair -- possible, since a player can leave -- so nothing
    # confirms it and only it is flagged.
    assert flagged([h(1), h(2), h(4)]) == [2]

    # A button outside the ring either hand witnessed cannot be compared at
    # all, so it confirms nothing and is not refuted by anything.
    assert flagged([h(1), h(2), h(9)]) == []

    # Nothing here corroborates anything: the steps are 3 and 3, both of which
    # are possible on their own, so no hand can be trusted and all three say
    # so. Pinning it on the middle hand would be a guess about which read was
    # bad.
    assert flagged([h(1), h(4), h(3)]) == [0, 1, 2]

    # A button that does not move at all. Both hands lose their positions:
    # either one button is misread or the two records are one hand, and
    # neither can be told from inside the pair.
    assert flagged([h(1), h(2), h(2), h(3)]) == [1, 2]

    # With no neighbour to ask, there is nothing to say.
    assert flagged([h(7)]) == []

    # The ring is the LATER hand's seating. A seat that empties between hands
    # is one the dealer correctly skips, and counting the step over the UNION
    # of the two hands kept it in the ring and made that skip a step of two --
    # refusing a hand for the dealer following the rules. Seat 3 leaves, so
    # 2 -> 4 is one occupied seat on and the orbit stays confirmed.
    assert flagged([h(1, (1, 2, 3, 4)), h(2, (1, 2, 3, 4)),
                    h(4, (1, 2, 4)), h(1, (1, 2, 4))]) == []
    # Measured: 43 of 333 all-neutral refusals over 23 recordings.

    # It does not blunt the rule. With that seat still in its chair, the same
    # buttons skip a live player and nothing is confirmed.
    assert flagged([h(2, (1, 2, 3, 4)), h(4, (1, 2, 3, 4))]) == [0, 1]

    # A step of zero where exactly ONE of the two hands is corroborated from
    # outside. The chain 1 -> 2 steps by one, so hand 1's disc agrees with the
    # hand before it -- a misread there would have broken that step too -- and
    # the error is in its partner. Hand 3 is outside any ring here, so it says
    # nothing about hand 2 either way, and hand 2 stands alone.
    assert flagged([h(1), h(2), h(2), h(9)]) == [2]
    # The same, mirrored: now it is the LATER hand of the pair that the chain
    # after it corroborates, and the earlier one that is wrong. The first
    # hand's disc was never read, so it says nothing about hand 1.
    assert flagged([h(None), h(2), h(2), h(3)]) == [1]
    # The commonest real shape, at the start of a session: a first record that
    # reads the previous hand's stale disc. The second hand is confirmed by
    # the third, so only the first loses its positions.
    assert flagged([h(1), h(1), h(2)]) == [0]
    print("button audit             ok (blame localised to the odd hand)")


def test_the_sweep_and_the_deal_are_one_boundary_not_two():
    """The dealing gap is not a hand.

    Two signals fire on the same hand start a couple of seconds apart -- the
    board is swept, and then the cards go out -- and both were kept, so the
    gap between them became a record of its own. docs/stats.md section 10 has
    the signature, read at the ingest rate of 8 fps:

        FLAG btn=1 vote=0.77 n= 13 partial dur= 2.1s board=0   <- a sliver
        FLAG btn=1 vote=1.00 n=488 ok      dur=60.9s board=5   <- the hand

    It cost TWO hands each time, which is why 19 of the 24 hands the positions
    audit refused arrived in pairs: the sliver witnessed no action, and the
    real hand sat next to a record holding the SAME button, which the rules
    forbid -- the button advances one occupied seat per hand.

    MERGE_S cannot reach it. The gap runs 2.1s against a 2.0s window, so it
    very nearly worked, which is why this is written at 8 fps: at 1 fps the
    merge window swallows the gap and the bug cannot be reproduced at all.
    """
    fps = 8.0
    # Hand one runs to the river with two players left. Its board is swept,
    # and the cards for hand two go out 20 frames (2.5s) later. The button is
    # dark through the deal and reads as the old seat throughout, exactly as
    # the signature above has it.
    rows = [_table(T1, pot=9.9, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=_lit_seats(9, 2))] * 40
    rows += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 2))] * 20
    rows += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 9))] * 60
    rows += [_table(T1, pot=6.0, dealer=1, board=FLOP,
                    seats=_lit_seats(9, 9))] * 60
    s = table_sessions(_states(rows), "vid", fps=fps)[0]
    bounds = hand_boundaries(s.observations, fps=fps)
    assert len(bounds) == 1, [(b.frame, b.reasons) for b in bounds]
    assert bounds[0].frame == 41, [(b.frame, b.reasons) for b in bounds]
    # The deal is kept as evidence for the one boundary, not thrown away.
    assert any("seats dealt in" in r for r in bounds[0].reasons), bounds[0].reasons

    built = build_hands(s, fps=fps)
    assert len(built) == 2, [(h.frame_start, h.frame_end, len(h.board))
                             for h in built]
    # The surviving record starts at the SWEEP and owns its whole preflop.
    assert built[1].frame_start == 41, [h.frame_start for h in built]
    assert built[1].board == FLOP, built[1].board
    # And it is no longer a pair of records sharing one button, which is the
    # fault the audit was reporting.
    assert [h.button_seat for h in built] == [1, 1]
    assert not [o for o in built[1].occlusions
                if o.cost and "more than one hand" in o.cost]
    print("sweep and deal           ok (the dealing gap is not a hand)")


def test_two_preflop_only_hands_inside_one_empty_run_stay_two_hands():
    """The guard on the rule above, and the reason the rejoin-afterwards
    version of it was kept out of the tree: it can CHAIN.

    A hand that never sees a flop never puts a card on the felt, so a whole
    orbit of them sits inside ONE run of empty felt and the board cannot
    separate them. Two things do, and either is enough: the deal, which
    happens once per hand, and the button, which advances one occupied seat
    per hand and never stands still.
    """
    def deal_and_fold(dealer):
        rows = [_table(T1, pot=3.3, dealer=dealer, board=[],
                       seats=_lit_seats(9, 9))] * 4
        rows += [_table(T1, pot=3.3, dealer=dealer, board=[],
                        seats=_lit_seats(9, 2))] * 4
        return rows

    rows = deal_and_fold(1) + deal_and_fold(2) + deal_and_fold(3)
    s = table_sessions(_states(rows), "vid")[0]
    bounds = hand_boundaries(s.observations)
    assert [b.frame for b in bounds] == [9, 17], [(b.frame, b.reasons)
                                                  for b in bounds]
    print("preflop-only orbit       ok (one empty run, three hands)")


def test_a_badge_whose_word_was_unreadable_still_blocks_the_name():
    """A pill is painted over the name plate whether or not its text reads.

    The exclusion above asked `action is None`, which is whether the badge
    was LEGIBLE. The two channels are far apart -- the fuzzy matcher reads a
    word off 60.7% of badge reads, and the colour survives the rounded border
    that ruins the text -- so around two in five badge-up frames were voting
    on the name while a badge sat across it.
    """
    from railbird.seats import CLASS_FOLD

    rows = []
    for f in range(12):
        st = _seat(0, "Zayveapoker_777" if f < 3 else "Zayveapoker_/77",
                   100.0, hero=True)
        if f >= 3:
            # The pill is up and its colour read; its word did not.
            st.action_class = CLASS_FOLD
        rows.append(_table(T1, board=FLOP, pot=1.0, dealer=0, seats=[st]))
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    seat = hands[0].seats[0]
    assert seat.name_raw == "Zayveapoker_777", seat.name_raw


def test_a_static_false_pill_cannot_cost_a_name():
    """The widening above is safe before it is measured because it cannot lose
    a name: a flag or avatar ring mistaken for a pill is STATIC, so it is up
    in every frame, every read is excluded, and the fallback gives back
    exactly the vote taken today."""
    from railbird.seats import CLASS_FOLD

    rows = []
    for _ in range(6):
        st = _seat(0, "Tootall69", 50.0, hero=True)
        st.action_class = CLASS_FOLD
        rows.append(_table(T1, board=FLOP, pot=1.0, dealer=0, seats=[st]))
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert hands[0].seats[0].name_raw == "Tootall69"


def test_the_disc_before_the_deal_is_the_last_hand_s_button():
    """A record begins at the sweep, and the disc does not move until the
    cards go out, so the opening frames of every record read the PREVIOUS
    hand's button.

    Counting those made "the button settles in two places" -- the one direct
    test for two hands in one record -- fire on hands holding exactly one. On
    a five-hand synthetic span with a 2.5s dealing gap it flagged four of the
    five, every one a single clean hand, which is a demotion: RECORD is one of
    the two faults that take a hand below `ok`.

    The rule is not blunted by this. A record that really holds two hands
    holds two DEALS, so the count starts at the first of them and still sees
    both buttons -- `test_two_settled_buttons_in_one_record_is_flagged` is
    that case and has no deal in it at all.
    """
    fps = 8.0
    # A hand runs to the river with the disc at seat 1.
    rows = [_table(T1, pot=14.0, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=_lit_seats(9, 2))] * 40
    # The sweep: that hand's two survivors still lit, and the disc still
    # reading the seat it sat at for the hand that just finished.
    rows += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 2))] * 20
    # The deal, and this hand played out with the disc one seat on.
    rows += [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=_lit_seats(9, 9))] * 40
    rows += [_table(T1, pot=9.0, dealer=2, board=FLOP,
                    seats=_lit_seats(9, 3))] * 40
    s = table_sessions(_states(rows), "vid", fps=fps)[0]
    built = build_hands(s, fps=fps)
    assert len(built) == 2, [(h.frame_start, h.frame_end) for h in built]
    hand = built[1]
    assert hand.button_seat == 2, hand.button_seat
    assert not [o for o in hand.occlusions
                if o.cost and "more than one hand" in o.cost], [
                    o.cost for o in hand.occlusions]

    # And the BUTTON THE RECORD KEEPS is read from the deal too, which is the
    # half that reaches positions. Here the pre-deal span is longer than the
    # hand that follows it -- a slow table, a long sweep -- so the modal over
    # the whole record returns the PREVIOUS hand's disc, and the record then
    # reads one seat behind its neighbour. That is the "same button in two
    # consecutive hands" pair the audit refuses: 532 pairs over 23 recordings,
    # of which only 23 are one hand counted twice, so the rest are this.
    slow = [_table(T1, pot=14.0, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=_lit_seats(9, 2))] * 40
    slow += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 2))] * 60
    slow += [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=_lit_seats(9, 9))] * 20
    slow += [_table(T1, pot=9.0, dealer=2, board=FLOP,
                    seats=_lit_seats(9, 3))] * 15
    late = build_hands(table_sessions(_states(slow), "vid", fps=fps)[0],
                       fps=fps)[1]
    assert late.button_seat == 2, late.button_seat

    # But only where the post-deal span can be VOTED on, and that guard is a
    # measured repair rather than a precaution. Without it, bisected over 23
    # recordings, the button audit went from 1309 hands / 523 sole to
    # 1697 / 751 and the clean count from 1089 to 868 -- 221 clean hands lost
    # -- because where the deal is detected late the tail is a handful of
    # frames and can hold the NEXT hand's disc, which reads as no movement
    # against the following record and refuses both hands.
    #
    # So a tail shorter than BUTTON_HOLD_S of readable frames falls back to
    # the modal over the whole record. That answer can be the previous hand's
    # disc, which is the trade: it is what the module did before any of this,
    # and the measurement says it is the cheaper of the two errors.
    thin = [_table(T1, pot=14.0, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=_lit_seats(9, 2))] * 40
    thin += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 2))] * 40
    thin += [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=_lit_seats(9, 9))] * 8
    short = build_hands(table_sessions(_states(thin), "vid", fps=fps)[0],
                        fps=fps)[1]
    assert short.button_seat == 1, short.button_seat

    # A GAP is not a change. The settle test asks for BUTTON_HOLD_S of
    # CONSECUTIVE frames reading one seat, and an unread frame breaks that run
    # exactly as a different seat would -- so a disc read twenty times after
    # the deal, every read the same seat, with a blank frame between each,
    # never settles and the record falls back to the stale modal. `_runs`
    # steps over gaps for this reason and the settle test was not taught it.
    #
    # MEASURED (scripts/unexplained_census.py, 70 artifacts): 201 of the 304
    # step-0 pairs nothing else explains are a post-deal span that never
    # settled -- two thirds of the residue, 139 hands whose only demoting
    # fault is the button. Unanimity over the readable frames answers it
    # without a vote: there is no disagreement to resolve.
    gappy = [_table(T1, pot=14.0, dealer=1, board=FLOP + ["2d", "9s"],
                    seats=_lit_seats(9, 2))] * 40
    gappy += [_table(T1, pot=3.3, dealer=1, board=[],
                     seats=_lit_seats(9, 2))] * 60
    for _ in range(20):
        gappy += [_table(T1, pot=3.3, dealer=2, board=[],
                         seats=_lit_seats(9, 9)),
                  _table(T1, pot=3.3, dealer=None, board=[],
                         seats=_lit_seats(9, 9))]
    flickery = build_hands(table_sessions(_states(gappy), "vid", fps=fps)[0],
                           fps=fps)[1]
    assert flickery.button_seat == 2, flickery.button_seat

    # A span too short to vote on and a span the disc was rarely legible in
    # ARE different things, and the frame floor is asked of both -- which is
    # wrong in principle and right in practice. Splitting them (the span must
    # cover BUTTON_HOLD_S, two agreeing reads inside it are enough) was built
    # and REVERTED on its own A/B over a frozen 70-artifact subset: clean 2773
    # against 2774, button audit 2427 hands against 2415. A disc read three
    # times in 139 frames is often read WRONG, so believing it makes new
    # contradictions as fast as it clears old ones. docs/stats.md 41.6.
    #
    # This pins the refusal, so that rebuilding it fails here first.
    rare = [_table(T1, pot=14.0, dealer=1, board=FLOP + ["2d", "9s"],
                   seats=_lit_seats(9, 2))] * 40
    rare += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 2))] * 60
    rare += [_table(T1, pot=3.3, dealer=None, board=[],
                    seats=_lit_seats(9, 9))] * 20
    rare += [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=_lit_seats(9, 9))] * 3
    rare += [_table(T1, pot=9.0, dealer=None, board=FLOP,
                    seats=_lit_seats(9, 3))] * 37
    seldom = build_hands(table_sessions(_states(rare), "vid", fps=fps)[0],
                         fps=fps)[1]
    assert seldom.button_seat == 1, seldom.button_seat

    # It is unanimity, not a modal: a post-deal span holding TWO candidates is
    # a choice between reads, which was measured and refuted (8e17081), so it
    # still falls back. Here the tail reads seat 3 twice, and the record keeps
    # the whole-record modal rather than picking a winner.
    split = list(gappy)
    split += [_table(T1, pot=3.3, dealer=3, board=[],
                     seats=_lit_seats(9, 9))] * 2
    two = build_hands(table_sessions(_states(split), "vid", fps=fps)[0],
                      fps=fps)[1]
    assert two.button_seat == 1, two.button_seat


def test_opening_stack_is_not_defined_by_the_first_read():
    """A glitch in frame one must not become the hand's opening stack.

    `_opening_stack` exists because the first readable value is the wrong
    answer -- but the rule it replaced it with still took its BASE from read
    one, so a single bad first frame ended the opening run immediately (the
    true value differs from the base and the next read confirms it) and the
    run was the glitch by itself. Only a LOW first read is recovered: chips
    cannot flow back into a stack mid-hand, so a settled value above the first
    read refutes it, while one below it is what a posted blind looks like. The seat then opened the hand on a number
    nothing else in the hand agreed with, reported at confidence 1.0, and that
    number is the ceiling on what the seat can commit (the `stacks` argument
    to actions.reconstruct) as well as the `committed_pf` baseline.

    Reads that lose this way still count in the denominator, so the
    confidence shows the disagreement instead of hiding it.
    """
    from railbird.tracker import _opening_stack

    # The regression: one glitched first read against four agreeing ones. A
    # stack cannot RISE during a hand, so the 91 is the misread.
    assert _opening_stack([91.0, 100.0, 100.0, 100.0, 100.0]) == (100.0, 0.8)
    # Two of them, still outvoted.
    assert _opening_stack([91.0, 7.0, 100.0, 100.0, 100.0]) == (100.0, 0.6)
    # And the real change after it still ends the run.
    assert _opening_stack([91.0, 100.0, 100.0, 95.0, 95.0]) == (100.0, 2 / 3)
    # The other direction is NOT recovered, and must not be: a first read
    # above the settled value is what posting a blind looks like.
    assert _opening_stack([23.2, 21.7, 21.7, 21.7]) == (23.2, 1.0)

    # Unchanged where it was already right: a real change ends the run, and a
    # mid-run glitch is outvoted and reported.
    assert _opening_stack([100.0, 100.0, 100.0, 95.0, 95.0]) == (100.0, 1.0)
    assert _opening_stack([100.0, 91.0, 100.0, 100.0]) == (100.0, 0.75)
    # Nothing is ever confirmed, so there is nothing better than read one.
    assert _opening_stack([100.0, 95.0]) == (100.0, 0.5)
    assert _opening_stack([100.0]) == (100.0, 1.0)
    assert _opening_stack([None, None]) == (None, None)
    print("opening stack            ok (base is a confirmed read)")


def test_a_plate_that_was_never_judged_is_reported_as_unknown():
    """The "plate never read" fault must be reachable, and must not demote.

    Its first form asked for `dealt_in is True and has_cards is None`, a pair
    `_hand` cannot produce: `dealt_in` is True only where some frame judged
    the plate lit, and that same non-empty list is what makes `has_cards` a
    bool rather than None. The rule was dead for every hand the tracker
    builds. This test drives the case it was written for -- a seat whose plate
    is never judged at all -- through build_hands, so the dead form fails here.

    It is tagged OUTCOME: the claim is about what became of a player, and the
    fragments it was reaching for are demoted by the no-action rule instead.
    """
    from railbird.tracker import OUTCOME, build_hands, table_sessions

    rows = [_table(T1, dealer=2, pot=1.0,
                   seats=[_seat(1, "Ann", 100.0, lit=True),
                          _seat(2, "Bob", 100.0, lit=True),
                          _seat(4, "Cal", 100.0, lit=None)])
            for _ in range(7)]
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(hands) == 1, hands
    hand = hands[0]

    four = next(s for s in hand.seats if s.seat == 4)
    assert (four.dealt_in, four.has_cards) == (None, None), four

    unknown = [o for o in hand.occlusions if "plate never read" in o.cost]
    assert len(unknown) == 1, hand.occlusions
    assert unknown[0].breaks == OUTCOME, unknown[0]
    assert "4" in unknown[0].cost and "1" not in unknown[0].cost, unknown[0].cost
    print("unjudged plate fault     ok (reachable, and records without demoting)")


def test_the_money_channel_can_witness_a_hand_the_badges_missed():
    """Both channels get asked before a record is called unwitnessed.

    The no-action rule read `actions` only -- the badge channel, unreadable on
    about 60% of lit seat-frames. A record whose badges all fell between
    samples but whose per-seat commitments reconcile against a separately-read
    pot caption did witness the hand, and the battery already uses exactly
    that gate for PFR-from-money and `committed_pf`. Demoting it hid the stats
    the stack channel was built to supply.

    An untrusted commitment is not a witness: the summed money disagrees with
    the pot, so one seat's number is wrong and there is no telling which.
    """
    from railbird.model import Commitments, Hand, Seat, SeatCommitment, TableId
    from railbird.tracker import ACTIONS, _validity

    def a_hand(commitments):
        return Hand(hand_id="h", video_id="v", table_session_id="ts",
                    table=TableId(game="NLHA", pool="Purple", table_no="23",
                                  sb=0.25, bb=0.5, ante=0.1, bracket_n=9),
                    frame_start=0, frame_end=40, hero_seat=4, button_seat=3,
                    seats=[Seat(seat=1, name_raw="x", has_cards=True)],
                    actions=[], board=[], commitments=commitments)

    money = Commitments(seats=[SeatCommitment(seat=1, amount=3.0, rung=1)],
                        trusted=True, raises=1)
    v, faults = _validity(a_hand(money), False, False)
    assert v == "ok", (v, faults)
    assert not [f for f in faults if "no action of any kind" in f[1]], faults

    untrusted = Commitments(seats=[SeatCommitment(seat=1, amount=3.0)],
                            trusted=False)
    # The sliver, and the reason `trusted` alone is not the gate: a record
    # that opens on a fresh pot reconciles trivially -- nobody has committed
    # anything and the caption shows the dead money -- so it would have been
    # promoted to `ok` while being the very thing this fault detects.
    fresh = Commitments(seats=[SeatCommitment(seat=1, amount=0.0)],
                        trusted=True, raises=0)
    for c in (None, untrusted, fresh):
        v, faults = _validity(a_hand(c), False, False)
        assert v == "partial", (c, v, faults)
        assert [(f[0], f[2]) for f in faults
                if "no action of any kind" in f[1]] == [("incomplete record",
                                                         ACTIONS)], faults
    print("money channel witness    ok (trusted commitments are evidence)")


def test_hands_carry_their_place_in_the_table_session():
    """The order hands came out in is RECORDED, not left to be re-derived.

    Two readings already rest on it and neither can state it: `pots.attribute`
    reads a hand's payout off the NEXT hand's opening stacks, and
    `_audit_buttons` checks a button against the PREVIOUS hand's. Both take
    adjacency in the list on trust, so the list's order is part of the parse
    and belongs in the record.
    """
    rows = []
    for n in range(3):
        # One hand: dealt on empty felt, then a flop, then swept.
        rows += [_table(T1, pot=1.5, dealer=2 + n, board=[],
                        seats=[_seat(4, "Hero", 50.0 - n, hero=True)])] * 2
        rows += [_table(T1, pot=4.0, dealer=2 + n, board=FLOP,
                        seats=[_seat(4, "Hero", 48.0 - n, hero=True)])] * 2
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert [h.hand_no for h in hands] == list(range(1, len(hands) + 1)), \
        [h.hand_no for h in hands]
    # The ordinal agrees with the clock, which is the invariant anything
    # ordering by t_start_ms downstream depends on.
    stamps = [(h.hand_no, h.frame_start) for h in hands]
    assert stamps == sorted(stamps, key=lambda x: x[1]), stamps
    print("hand ordinal             ok (%d hands numbered in play order)"
          % len(hands))


def _lit_row(dealer, board, n_lit, total=9):
    """One frame: `n_lit` of `total` plates holding cards, one board, one disc."""
    return _table(T1, dealer=dealer, board=board, pot=3.0, seats=[
        _seat(i, f"p{i}", 100.0, hero=(i == 0), lit=(i < n_lit))
        for i in range(total)])


def test_two_records_on_one_button_are_one_hand_rejoined():
    """One spurious boundary costs two hands, not one: the positions audit
    refuses the fragment for sharing a button with its neighbour and refuses
    the neighbour for the same reason. The button advances one occupied seat
    per hand and never stands still, so two adjacent records reading the SAME
    disc are one hand cut in two, and the repair is to rejoin them.

    Here the board goes dark for three frames between the flop and the turn
    and sticks, so 'board cleared' fires mid-hand. The disc reads seat 3 on
    both sides of the cut and the board only grows across it, so the two
    records are one hand.
    """
    rows = ([_lit_row(3, [], 0)] * 3                    # empty felt, the sweep
            + [_lit_row(3, [], 9)] * 4                  # dealt, preflop
            + [_lit_row(3, FLOP, 4)] * 4                # the flop
            + [_lit_row(3, [], 4)] * 8                  # the board goes dark
            + [_lit_row(3, FLOP + ["2d"], 4)] * 4)      # the turn
    s = table_sessions(_states(rows), "vid")[0]
    assert any("board cleared" in r
               for b in hand_boundaries(s.observations, fps=2.0)
               for r in b.reasons)
    built = build_hands(s, fps=2.0)
    assert len(built) == 1, [(h.frame_start, h.frame_end, h.board)
                             for h in built]
    assert built[0].board == FLOP + ["2d"]
    assert not any(o.region == "button" for o in built[0].occlusions)
    print("rejoin one hand          ok (same disc, board only grew)")


def test_two_hands_whose_boards_disagree_stay_two_records():
    """The other reading of the same contradiction: these really are two
    hands and one of the two discs is misread. Rejoining would fuse two real
    hands into one record, which is worse than two refused ones, so the
    boards get the veto -- a fresh deal brings a fresh flop."""
    rows = ([_lit_row(3, [], 0)] * 2
            + [_lit_row(3, FLOP, 5)] * 4                # hand one's flop
            + [_lit_row(3, [], 0)] * 2                  # swept
            + [_lit_row(3, ["2d", "9s", "Qh"], 5)] * 4)  # a DIFFERENT flop
    built = build_hands(table_sessions(_states(rows), "vid")[0], fps=2.0)
    assert len(built) == 2, [(h.frame_start, h.frame_end, h.board)
                             for h in built]
    print("conflicting boards       ok (two hands, not rejoined)")


def test_a_second_deal_stops_the_rejoin_chaining():
    """The chaining bound. A disc that reads one seat across an orbit --
    stuck, or dark and carried -- would otherwise swallow the orbit. A hand is
    dealt once, so a joined span holding two deals is not one hand."""
    rows = ([_lit_row(3, [], 0)] * 2
            + [_lit_row(3, [], 9)] * 4                  # first deal
            + [_lit_row(3, [], 2)] * 2
            + [_lit_row(3, [], 0)] * 2
            + [_lit_row(3, [], 9)] * 4                  # second deal
            + [_lit_row(3, [], 2)] * 2)
    built = build_hands(table_sessions(_states(rows), "vid")[0], fps=2.0)
    assert len(built) == 2, [(h.frame_start, h.frame_end) for h in built]
    print("rejoin chaining          ok (two deals are two hands)")


def test_the_edge_of_a_recording_is_not_a_hole_in_a_hand():
    """Truncation is a fact about the RECORD, never about where it sits.

    `_hand` already applies that to the start: a record whose own first frames
    show a board began before the deal wherever it sits, and being first was
    only the cause that was easy to see. Run the other way it was never
    applied, so the FIRST hand of every table session was reported as having
    begun before the span even when its frames opened on empty felt and then
    showed the cards go out, and the LAST hand as having ended after the span
    even when it reached a full board and left one player holding cards.
    Across 23 recordings those two faults carry on ~1050 hands each and are
    the sole reason ~190 hands each are excluded from every statistic, which
    is far more than two per recording.

    What can clear the end is exactly a hand that concluded inside its own
    span: `swept`, `moved` and `dealt` read frames AFTER the record and a last
    record has none, so this is `not unconcluded` and nothing looser.
    """
    def hero(hole=None, lit=None):
        return _hero(hole, lit=lit)

    rows = [_table(T1, pot=None, dealer=2, board=[],
                   seats=[hero(lit=False), _seat(6, "V", 40.0, lit=False)])] * 3
    rows += [_table(T1, pot=1.5, dealer=2, board=[],
                    seats=[hero(["Qs", "2d"], lit=True),
                           _seat(6, "V", 40.0, lit=True)])] * 6
    rows += [_table(T1, pot=9.0, dealer=2, board=FLOP + ["2d", "9s"],
                    seats=[hero(["Qs", "2d"], lit=True),
                           _seat(6, "V", 40.0, lit=False)])] * 6
    hands = build_hands(table_sessions(_states(rows), "vid")[0])
    assert len(hands) == 1, [(h.frame_start, h.frame_end) for h in hands]
    costs = [o.cost or "" for o in hands[0].occlusions]
    assert not any("observed span" in c for c in costs), costs
    print("span faults              ok (asked of the record, not the edge)")


def test_a_record_that_never_saw_a_deal_contradicts_nothing():
    """"The button advances once per hand" says something only if the later
    record IS the next hand, and the evidence for that is its own deal.

    MEASURED (`scripts/step0_census.py`, 23 recordings): of the 534 pairs of
    adjacent records reading the SAME button -- three quarters of every button
    refusal -- 366 have no observed deal in one of the two, at a median record
    length of 212 frames, so they are not slivers. 340 of those hands carry
    this as their ONLY demoting fault. Where such a record is one hand split
    in two, reading the same button is CORRECT, and the repair is in the
    boundaries; the audit was reading a boundary problem as a button problem
    and refusing both hands of the pair for it.

    Two attempts to find a better button read inside the records themselves
    were measured and refuted first (docs/stats.md 34.6), which is what
    pointed here.
    """
    from railbird.tracker import _audit_buttons

    fps = 8.0
    rows = [_table(T1, pot=0.0, dealer=1, board=[], seats=_lit_seats(9, 0))] * 8
    rows += [_table(T1, pot=3.3, dealer=1, board=[],
                    seats=_lit_seats(9, 9))] * 20
    rows += [_table(T1, pot=9.0, dealer=1, board=FLOP,
                    seats=_lit_seats(9, 3))] * 20
    rows += [_table(T1, pot=0.0, dealer=2, board=[],
                    seats=_lit_seats(9, 0))] * 8
    rows += [_table(T1, pot=3.3, dealer=2, board=[],
                    seats=_lit_seats(9, 9))] * 20
    rows += [_table(T1, pot=9.0, dealer=2, board=FLOP,
                    seats=_lit_seats(9, 3))] * 20
    hands = build_hands(table_sessions(_states(rows), "vid", fps=fps)[0],
                        fps=fps)
    assert len(hands) == 2, [(h.frame_start, h.frame_end) for h in hands]

    def refused(dealt, second_button):
        for h in hands:
            h.occlusions = [o for o in h.occlusions if o.region != "button"]
        hands[1].button_seat = second_button
        _audit_buttons(hands, dealt)
        return [h.hand_no for h in hands
                if any(o.region == "button" for o in h.occlusions)]

    # The pair as read: the disc moved one seat on, nothing is refused.
    assert refused([True, True], 2) == []
    # The same button in two records that each saw their own deal is not
    # poker, and both ends of the pair are refused -- unchanged.
    assert refused([True, True], 1) == [1, 2]
    # But if the later record never saw the cards go out, it may be the same
    # hand, and the pair says nothing about either button.
    assert refused([True, False], 1) == []
    # Only the CONTRADICTION is suppressed, never the confirmation: a disc that
    # moved exactly one seat is evidence that something advanced, whoever dealt
    # it, and the ambiguity is only in a step of zero. This is worth 78 of the
    # 247 all-neutral refusals that remain -- pairs whose later record saw no
    # deal and whose disc still moved one seat.
    #
    # It takes three records to see, because a hand is refused only when
    # NOTHING confirms it: the middle one is two seats on from its left
    # neighbour, which corroborates nothing, and one seat before its right
    # neighbour, which does -- and that right neighbour never saw a deal.
    three = hands + [copy.deepcopy(hands[1])]
    for h, seat in zip(three, (1, 3, 4)):
        h.occlusions = [o for o in h.occlusions if o.region != "button"]
        h.button_seat = seat
    _audit_buttons(three, [True, True, False])
    middle = [o for o in three[1].occlusions if o.region == "button"]
    assert not middle, [o.cost for o in middle]
    print("button audit             ok (no deal, no contradiction)")


def test_a_stack_that_grows_and_holds_starts_a_hand():
    """A stack only falls while a hand is played -- chips leave it for the
    middle and nothing comes back until a pot is awarded -- so a stack seen
    to grow and HOLD the higher value is a hand that has just ended. Every
    way a stack can grow (a pot won, a top-up, a new player in the chair) is
    a between-hands event, so the boundary cannot land inside a hand."""
    from railbird.tracker import _risen

    # 100 -> 97 as it bets, then the pot comes back and stays.
    assert _risen([100.0, 97.0, 97.0, 130.0, 130.0, 130.0], 3) == [3]
    # A single misread frame, which this corpus has in quantity.
    assert _risen([100.0, 97.0, 8300.0, 97.0, 97.0], 3) == []
    # A gap in the reading is a gap, not a fall: the rise is still seen.
    assert _risen([100.0, 97.0, None, 130.0, None, 130.0], 3) == [3]
    # A damaged glyph on a big stack: 100 read as 101 is not a pot.
    assert _risen([100.0, 100.0, 101.0, 101.0, 101.0], 3) == []


def test_a_grown_stack_is_a_boundary_the_other_signals_missed():
    """The stacks are a channel no other boundary signal reads, which is why
    this was added: the hands whose money overshoots the pot are the hands
    containing a grown stack, 77% against 40%."""
    stacks = (100.0, 97.0, 97.0, 130.0, 130.0, 130.0)
    rows = [_table(T1, seats=[_seat(1, "a", v, lit=True),
                              _seat(2, "b", 100.0, lit=True)], dealer=None)
            for v in stacks]
    s = table_sessions(_states(rows), "vid")[0]
    bounds = hand_boundaries(s.observations)
    assert [b.frame for b in bounds] == [4], \
        [(b.frame, b.reasons) for b in bounds]
    assert any("stack grew" in r for r in bounds[0].reasons)


def test_a_hand_the_button_audit_refuses_is_not_ok():
    """`_validity` runs inside `_hand`, before the audit can say anything --
    the audit compares a hand with its NEIGHBOURS, so it needs every hand in
    the session. Its verdict used to be appended to `occlusions` with nothing
    re-judging the hand, so an audited hand stayed `ok` and counted in every
    statistic. Measured on the corpus: 2,573 of 6,912 `ok` hands carried a
    demoting fault, 2,542 of them this one."""
    from railbird.tracker import DEMOTES, _audit_buttons
    from railbird.model import Hand, Occlusion

    def hand(button):
        h = Hand(hand_id=f"h{button}", video_id="v", table_session_id="s",
                 table=T1, frame_start=1, frame_end=2, button_seat=button)
        h.validity = "ok"
        return h

    # Two adjacent hands reading the same button is not poker, and the outer
    # neighbours do not say which of the two is wrong, so both are refused.
    hands = [hand(1), hand(2), hand(2), hand(3)]
    _audit_buttons(hands)
    refused = [h for h in hands
               if any(o.breaks in DEMOTES for o in h.occlusions)]
    assert [h.button_seat for h in refused] == [2, 2]
    # The bug: the audit flagged them and left validity alone.
    assert all(h.validity == "ok" for h in refused)
    # build_hands now judges validity after the audit. Same rule, applied
    # here directly, because the audit's fault is not derivable from the hand.
    for h in hands:
        if h.validity == "ok" and any(o.breaks in DEMOTES for o in h.occlusions):
            h.validity = "partial"
    assert [h.validity for h in hands] == ["ok", "partial", "partial", "ok"]


def test_a_table_drawn_in_two_windows_is_one_hand_not_two():
    """Two windows on one table share a frame index, and that collided ids.

    `table_sessions` groups by the table's identity, so a table open in two
    windows put two readings of every frame into one session. `build_hands`
    cut on every observation whose frame was a boundary, so the second reading
    of a boundary frame opened a one-frame phantom hand starting where the real
    one starts -- and `hand_id` is (video, session, frame_start), so the two
    hands got the same id. 357 of 23,773 hands on the corpus.
    """
    import dataclasses as dc

    def states(windows: int):
        out = []
        for f in range(1, 41):
            t = _table(T1, board=FLOP if f % 20 >= 10 else [], pot=3.0,
                       dealer=1 if f < 21 else 2,
                       seats=[_seat(1, "aa", 100.0, lit=True),
                              _seat(2, "bb", 100.0, lit=True)])
            tables = [t]
            if windows == 2:
                # The second window is cut off at the capture edge, so it is
                # the worse reading of the two and must lose.
                tables.append(dc.replace(t, slot=1, clipped=("right",),
                                         seats=[], pot=None))
            out.append(FrameState(frame_index=f, width=100, height=100,
                                  tables=tables))
        return out

    def hands(windows):
        return [h for s in table_sessions(states(windows), "v")
                for h in build_hands(s)]

    one, two = hands(1), hands(2)
    # The second window changes nothing: same hands, same spans, no phantom.
    assert len(one) > 1
    assert ([(h.frame_start, h.frame_end) for h in two]
            == [(h.frame_start, h.frame_end) for h in one])
    assert len({h.hand_id for h in two}) == len(two)
    # The unclipped window is the one kept.
    for s in table_sessions(states(2), "v"):
        assert [o.table.slot for o in s.observations] == [0] * len(s.observations)
    print("two windows, one table   ok (one hand, one id)")


def _ranked(names):
    """One frame of a table, numbered the way a clipped window numbers it.

    By RANK over the plates the frame actually read, which is what
    `frame.assign_seat_indices` falls back to when the anchors will not snap
    to the calibrated ring.
    """
    return _table(T1, pot=3.0, dealer=0, seats=[
        SeatState(seat=rank, anchor=(0.5, 0.9), name=n, name_text=n,
                  stack=None, stack_text="", is_hero=False, is_dealer=False,
                  action=None, has_cards=True)
        for rank, n in enumerate(names)])


def test_a_plate_that_goes_unread_does_not_deal_a_player_in_twice():
    """One missed plate shifts every seat number after it, and the player who
    moved used to come back as two seats of one hand.

    `registry._compatible` reads two seats in one hand as two people
    absolutely, so that split a regular into several player ids for good: on
    the corpus one opponent held six, sharing 47 hands.
    """
    # The shifted frames are the MAJORITY, which is the case that survives
    # per-seat voting: where they are the minority the modal read absorbs
    # them, and where they are not, both numbers settle on the same name.
    rows = [_ranked(["Alice99", "Bobcat77", "Carlsson"])] * 4
    rows += [_ranked(["Alice99", "Carlsson"])] * 8      # Bobcat's plate unread
    hand = build_hands(table_sessions(_states(rows), "vid")[0])[0]
    names = sorted(s.name_raw for s in hand.seats)
    assert names.count("Carlsson") == 1, hand.seats
    assert len({s.seat for s in hand.seats}) == len(hand.seats), hand.seats


def test_two_seats_read_side_by_side_keep_their_seats_and_lose_the_name():
    """The fold reads CO-OCCURRENCE, not similarity. Two numbers carrying one
    name in the SAME frame were drawn side by side, so they are two plates and
    not one seat counted twice -- only a number that MOVED is folded.

    But two plates at one table cannot carry one username, so the name is
    wrong on at least one of them and nothing says which. Measured 2026-12-19,
    a 9-max hand read "aQp-thevagos" at three consecutive seats whose stacks
    were 199.8, 273.7 and 103.0. So both seats stand and neither keeps the
    name: a bled read that reaches resolution becomes a second identity for a
    real opponent, and two seats of one hand then veto putting them back
    together for good.
    """
    rows = [_ranked(["Alice99", "Twinned1", "Twinned1"])] * 8
    hand = build_hands(table_sessions(_states(rows), "vid")[0])[0]
    assert len(hand.seats) == 3, hand.seats
    assert sum(1 for s in hand.seats if s.name_raw == "Twinned1") == 0, hand.seats
    assert [s.name_raw for s in hand.seats].count(None) == 2, hand.seats
    assert sum(1 for s in hand.seats if s.name_raw == "Alice99") == 1, hand.seats


def test_a_scrap_of_a_plate_is_not_a_name_two_seats_can_share():
    """Two players really can be cut down to the same two characters, so a
    short read is never evidence that one seat was counted twice.
    """
    rows = [_ranked(["Alice99", "Bobcat77", "ic"])] * 4
    rows += [_ranked(["Alice99", "ic"])] * 6        # Bobcat's plate unread
    hand = build_hands(table_sessions(_states(rows), "vid")[0])[0]
    # Both numbers settle on "ic" and the two are never read together, which
    # is the shape the fold is for -- but two characters is not a username, so
    # the pair is left standing.
    assert sum(1 for s in hand.seats if s.name_raw == "ic") == 2, hand.seats


def test_the_dealing_animation_is_one_deal_and_not_two():
    """GG lights the plates in two steps, about a second and a half apart, so
    the lit count rises TWICE for one deal (docs/stats.md 53, 56).

    Measured at 8 fps over four recordings: of 166 short-tail records whose
    successor deals again, 101 do so 10-16 frames later, in a tight peak at
    11-15 -- the animation -- against 51 at 40 frames or more, which are real
    next hands. Taken raw, the second rise cuts the hand it belongs to about
    one and a half seconds after the cards go out.

    `collapses_into` cannot reach it. Its chaining bound refuses a collapse
    with a deal lying between the two boundaries, and here that intervening
    deal IS the animation's own first rise. So the rule goes where the rises
    are counted: a hand is dealt ONCE, so rises closer together than MERGE_S
    are one deal.
    """
    from railbird.tracker import _deal_indices

    # Two rises 2 frames apart: one animation, one deal.
    assert _deal_indices([2, 2, 5, 5, 8, 8], merge=16) == {2}
    # The same two rises with no merge window is the old, doubled answer.
    assert _deal_indices([2, 2, 5, 5, 8, 8]) == {2, 4}
    # A second hand far enough away stays a second deal.
    lit = [2, 2, 9] + [9] * 30 + [2, 9]
    assert _deal_indices(lit, merge=16) == {2, 34}


def test_the_second_rise_does_not_cut_the_hand_it_belongs_to():
    """End to end: a sweep, a deal that lights the table in two steps, and
    play. One boundary, not two, and the hand keeps the frames after its own
    deal -- which is what `post_deal_button` needs to read the disc at all.
    """
    rows = [_table(T1, seats=_lit_seats(9, k), dealer=None)
            for k in (2, 2, 5, 5, 9, 9, 9, 9, 9, 9)]
    s = table_sessions(_states(rows), "vid")[0]
    bounds = hand_boundaries(s.observations)
    assert [b.frame for b in bounds] == [3], [
        (b.frame, b.reasons) for b in bounds]
    assert bounds[0].reasons == ["seats dealt in 2->5"]


def test_the_pot_landing_after_the_deal_does_not_cut_the_new_hand():
    """A stack that grows is a between-hands event -- but the event can be
    SEEN after the next hand is dealt, because GG deals while the pot is still
    sliding to the winner.

    Measured at 8 fps over 12 recordings (docs/stats.md 56): of 2,163
    boundaries, 381 land within BUTTON_HOLD_S after a deal, 357 of them carry
    a stack rise, and the gap is a tight 8 to 11 frames -- about a second. No
    hand ends a second after the cards go out, so these are the PREVIOUS
    hand's pot, and the disc advancing for the hand just dealt, both read
    late.

    This is the mirror of the sweep collapsing forward into the deal: between
    the deal and a second later no poker has been played, so a hand that began
    at the deal cannot begin again.
    """
    def row(lit, stacks, board=()):
        return _table(T1, dealer=None, board=board, seats=[
            SeatState(seat=i, anchor=(0.1 * i, 0.9), name=f"p{i}",
                      name_text="", stack=stacks[i], stack_text="",
                      is_hero=False, is_dealer=False, action=None,
                      has_cards=i < lit)
            for i in range(9)])

    flat = [100.0] * 9
    won = [100.0] * 9
    won[3] = 160.0
    board = ("Ah", "Kd", "2c", "5s", "9h")
    # The old hand's board is out, so its sweep is seen and the deal that
    # follows collapses INTO that sweep -- which is what leaves the new
    # hand's own deal 25 frames inside the record and the stack rise out on
    # its own, 40 frames from the boundary and past the plain merge window.
    rows = [row(3, flat, board)] * 6
    rows += [row(3, flat)] * 25                # swept, empty felt
    rows += [row(9, flat)] * 10                # the deal, then a second of play
    rows += [row(9, won)] * 30                 # and only THEN the pot lands
    s = table_sessions(_states(rows), "vid")[0]
    bounds = hand_boundaries(s.observations, fps=8.0)
    assert len(bounds) == 1, [(b.frame, b.reasons) for b in bounds]
    assert any("seats dealt in" in r for r in bounds[0].reasons)
    assert any("stack grew" in r and "own deal" in r
               for r in bounds[0].reasons), bounds[0].reasons


def test_a_chair_that_declined_the_deal_is_not_an_unreadable_seat():
    """A nameless seat only flags the hand if it was IN the hand.

    "seats present but unreadable" was third on the corpus ranking of sole
    reasons a hand counts in no statistic -- 835 hands where nothing else was
    wrong. Characterised on the four A/B clips, 10 of the 11 such seats were
    never dealt in at all, and 8 of those were watched declining the deal:
    `dealt_in` False, `has_cards` False, a stack read cleanly off the plate.
    A chair waiting for the blinds puts no money in, takes no action and
    appears in no denominator, so whether its name read is not a fact about
    this hand, and voiding the whole hand over it threw away the other
    players' money for nothing.

    `dealt_in is False` is knowledge, the same distinction the "plate never
    read" fault above already draws: a plate we never judged still flags,
    because then we do not know. Only the watched decline is dropped.
    """
    from railbird.tracker import IDENTITY, build_hands, table_sessions

    # Opens on empty felt and then watches the cards go out, so the record
    # holds its own beginning and `dealt_in` can be False rather than unknown.
    def session(five_lit):
        dark = [_table(T1, dealer=2, pot=0.0,
                       seats=[_seat(1, "Ann", 100.0, lit=False),
                              _seat(2, "Bob", 100.0, lit=False),
                              _seat(5, None, 83.9, lit=False)])
                for _ in range(2)]
        dealt = [_table(T1, dealer=2, pot=1.0,
                        seats=[_seat(1, "Ann", 100.0, lit=True),
                               _seat(2, "Bob", 100.0, lit=True),
                               _seat(5, None, 83.9, lit=five_lit)])
                 for _ in range(7)]
        return build_hands(table_sessions(_states(dark + dealt), "vid")[0])

    hands = session(False)
    hand = hands[-1]

    five = next(s for s in hand.seats if s.seat == 5)
    assert (five.dealt_in, five.has_cards, five.name_raw) == (False, False, None), five
    assert not [o for o in hand.occlusions if "unreadable" in o.cost], hand.occlusions

    # The same seat dealt in, and still nameless, must still flag.
    hand = session(True)[-1]
    unread = [o for o in hand.occlusions if "unreadable" in o.cost]
    assert len(unread) == 1, hand.occlusions
    assert unread[0].breaks == IDENTITY, unread[0]
    assert "5" in unread[0].cost, unread[0].cost
    print("declined chair           ok (not counted as a seat that failed to read)")
