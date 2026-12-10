"""Scoring a parse against the hands a person checked by eye.

The point of these cases is the three-way verdict. A parse that says nothing
and a parse that says the wrong thing are different facts about the reader,
and the whole value of ground truth is lost if they are added together: the
badge channel misses most actions by design, so the misses would bury every
real error.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import truth as T
from railbird import truth_compare as TC
from railbird.model import Action, Hand, Seat, TableId

TABLE = TableId("NLHA", "Purple", "10", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(actions=(), board=(), names=None, t_start_ms=1_385_500):
    names = names or {}
    return Hand(
        hand_id="h1", video_id="v", table_session_id="ts", table=TABLE,
        frame_start=0, frame_end=9, max_seats=9,
        t_start_ms=t_start_ms, t_end_ms=t_start_ms + 20_000,
        board=list(board),
        seats=[Seat(seat=s, dealt_in=True, name_raw=n)
               for s, n in sorted(names.items())],
        actions=[Action(street=st, seq=i, seat=se, kind=k, amount=a)
                 for i, (st, se, k, a) in enumerate(actions)])


def _truth(actions=(), board=(), names=None, t_ms=1_385_500, unsure=()):
    return T.TruthHand(
        pool="Purple", table_no="10", t_ms=t_ms, board=list(board),
        actions=[T.TruthAction(street=st, seat=se, kind=k, amount=a)
                 for st, se, k, a in actions],
        names=dict(names or {}), unsure=set(unsure))


def test_an_action_the_parse_never_saw_is_missing_and_not_wrong():
    """The distinction the whole module exists for. A chip label is legible
    on about 13% of lit seat-frames, so a parse that misses an action is the
    ordinary case; calling it an error would make the error count useless."""
    found = TC.compare(_truth([("preflop", 7, "raise", 3.0)]), _hand())
    assert [f.verdict for f in found] == [TC.MISSING], found
    assert "not witnessed" in found[0].line()


def test_the_parse_reading_a_different_action_is_wrong():
    found = TC.compare(_truth([("preflop", 7, "raise", 3.0)]),
                       _hand([("preflop", 7, "call", 3.0)]))
    assert [f.verdict for f in found] == [TC.WRONG], found


def test_the_same_action_at_a_different_size_is_wrong():
    found = TC.compare(_truth([("preflop", 7, "raise", 3.0)]),
                       _hand([("preflop", 7, "raise", 11.0)]))
    assert [f.verdict for f in found] == [TC.WRONG], found


def test_an_action_the_hand_did_not_contain_is_wrong():
    """Over-reporting is a defect in the reading, unlike under-reporting."""
    found = TC.compare(_truth(), _hand([("flop", 1, "bet", 8.3)]))
    assert [f.verdict for f in found] == [TC.WRONG], found
    assert found[0].expected == "-"


def test_actions_are_paired_per_seat_and_not_by_position():
    """Two actions inside one sampling interval are seen as one state change
    and the order of simultaneous changes across seats is not observed at
    all, so the parse never claims an ordering across seats. Holding it to
    the truth's order would report a fault it did not commit."""
    truth = _truth([("preflop", 3, "fold", None),
                    ("preflop", 7, "raise", 3.0)])
    hand = _hand([("preflop", 7, "raise", 3.0),      # the other order
                  ("preflop", 3, "fold", None)])
    assert {f.verdict for f in TC.compare(truth, hand)} == {TC.AGREED}


def test_a_seat_acting_twice_is_matched_in_its_own_order():
    truth = _truth([("preflop", 7, "raise", 3.0), ("preflop", 7, "call", 11.0)])
    hand = _hand([("preflop", 7, "raise", 3.0), ("preflop", 7, "call", 11.0)])
    assert {f.verdict for f in TC.compare(truth, hand)} == {TC.AGREED}


def test_the_board_is_compared_as_a_prefix():
    """A label written while watching the turn records three cards and the
    parse may legitimately hold five. Longer is not a disagreement."""
    agree = TC.compare(_truth(board=["Ah", "Kd", "7c"]),
                       _hand(board=["Ah", "Kd", "7c", "2s", "9h"]))
    assert [f.verdict for f in agree] == [TC.AGREED], agree
    differ = TC.compare(_truth(board=["Ah", "Kd", "7c"]),
                        _hand(board=["Ah", "Kd", "8c"]))
    assert [f.verdict for f in differ] == [TC.WRONG], differ


def test_only_seats_the_reviewer_typed_are_scored_as_names():
    """`names` is the authoritative half; the `# label` comments are the
    parse's own reads riding along as decoration. Scoring those would make
    the parse its own ground truth."""
    th = _truth(names={5: "nncc"})
    th.actions = [T.TruthAction("preflop", 6, "fold", None, label="KOORA3")]
    hand = _hand([("preflop", 6, "fold", None)],
                 names={5: "nncc", 6: "K00RA3"})
    found = TC.compare(th, hand)
    assert [(f.field, f.verdict) for f in found] == [
        ("name s5", TC.AGREED), ("preflop s6", TC.AGREED)], found


def test_a_misread_name_the_reviewer_corrected_is_wrong():
    found = TC.compare(_truth(names={7: "SlyShark_188"}),
                       _hand(names={7: "SIyShark_l88"}))
    assert [f.verdict for f in found] == [TC.WRONG], found


def test_a_label_pairs_with_the_parsed_hand_a_boundary_shift_moved():
    """Why the pairing has slack at all: a boundary change moves where a
    hand starts, and the label was written against an older parse."""
    tf = T.TruthFile("v", [_truth([("preflop", 7, "raise", 3.0)])])
    moved = _hand([("preflop", 7, "raise", 3.0)], t_start_ms=1_385_500 + 2_000)
    pairs = TC.pair(tf, [moved])
    assert pairs[0][1] is moved


def test_a_label_the_parse_no_longer_produces_is_reported_not_dropped():
    """Silently reporting one fewer hand would hide a real regression."""
    tf = T.TruthFile("v", [_truth([("preflop", 7, "raise", 3.0)])])
    far = _hand(t_start_ms=1_385_500 + 60_000)
    assert TC.pair(tf, [far]) == [(tf.hands[0], None)]
    text, wrong = TC.report(tf, [far])
    assert "NO PARSED HAND" in text
    assert wrong == 0, "an unmatched label is not a misread action"


def test_the_report_counts_the_three_verdicts_apart_and_returns_only_wrong():
    tf = T.TruthFile("v", [_truth([("preflop", 7, "raise", 3.0),
                                   ("preflop", 3, "fold", None)],
                                  board=["Ah", "Kd", "7c"])])
    hand = _hand([("preflop", 7, "call", 3.0)], board=["Ah", "Kd", "7c"])
    text, wrong = TC.report(tf, [hand])
    assert wrong == 1, text
    assert "agreed  1" in text and "missing 1" in text and "WRONG   1" in text


def test_a_seat_the_reviewer_could_not_read_is_skipped_not_scored_wrong():
    """`unsure sN` means "I could not make this seat out", so the label
    claims nothing about it. Scoring it would read that silence as a denial
    and report the parse's actions as WRONG against nobody's word."""
    tf = T.TruthFile("v", [_truth([("preflop", 7, "raise", 3.0)],
                                  unsure=[3])])
    hand = _hand([("preflop", 7, "raise", 3.0),
                  ("preflop", 3, "call", 3.0)])
    text, wrong = TC.report(tf, [hand])
    assert wrong == 0, text
    assert "s3" not in text


def test_a_typed_name_still_scores_for_a_seat_also_marked_unsure():
    """The checkbox is overridden by actually typing a name."""
    tf = T.TruthFile("v", [_truth(names={4: "SlyShark_188"}, unsure=[4])])
    hand = _hand(names={4: "SIyShark_l88"})
    findings = TC.compare(tf.hands[0], hand)
    assert [f.verdict for f in findings] == [TC.WRONG]
