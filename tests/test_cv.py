"""Checks for the CV stages: windows -> title -> seats.

The pure parsing functions are checked unconditionally. The pixel stages need a
real frame, and frames/ is gitignored because it is regenerated from the video,
so those checks skip with a message rather than failing on a fresh checkout.

Expected values come from frames/pv_001.png read by eye; see the module
docstrings for how each threshold was measured.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.seats import (NINE_MAX, classify_layout, looks_like_stack,
                            parse_action, parse_stack)
from railbird.title import parse_title

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "frames" / "pv_001.png"
FRAME_565 = ROOT / "frames" / "survey20" / "s565.png"


def test_title_parsing():
    t = parse_title("NLHA Purple 17 - $0.25 / $0.50 ($0.10) [9] CO, SF")
    assert t is not None
    assert (t.game, t.pool, t.table_no) == ("NLHA", "Purple", "17")
    assert (t.sb, t.bb, t.ante, t.max_seats) == (0.25, 0.50, 0.10, 9)

    # table_no is a string: zero padding is part of the table's name.
    assert parse_title("NLHA Purple 08 - $0.25 / $0.50 [8]").table_no == "08"
    assert parse_title("NLHA Purple 08 - $0.25 / $0.50 [8]").ante is None

    # tesseract drops the closing bracket when a toolbar icon runs into it
    assert parse_title("NLHA Purple 01 - $0.25 / $0.50 ($0.10) [10 CO, SF").max_seats == 10
    assert parse_title("nothing resembling a title") is None
    print("title parsing            ok")


def test_stack_parsing():
    assert parse_stack("203.6 BB") == 203.6
    assert parse_stack("80.1 8B") == 80.1      # B/8 confusion in the suffix
    assert parse_stack("200 BB") == 200.0

    # A digit that came back unreadable yields None -- never a guess.
    assert parse_stack("67./ BB") is None
    # ...but the line is still recognisably a seat, so the seat is kept.
    assert looks_like_stack("67./ BB")

    # Things that are not a seat's stack.
    for junk in ("", "Hrvat25", "Total Pot : 4.1 BB", "| ;", "ee |"):
        assert not looks_like_stack(junk), junk
    print("stack parsing            ok")


def test_action_parsing():
    assert parse_action("Fold") == "fold"
    assert parse_action("f29[ Fold am") == "fold"      # badge band holds other UI
    assert parse_action("ALL IN") == "allin"
    assert parse_action("All-In") == "allin"
    assert parse_action("Check") == "check"
    assert parse_action("Raise") == "raise"
    for junk in ("", "Hrvat25", "29", ": > oo"):
        assert parse_action(junk) is None, junk
    print("action parsing           ok")


def test_layout_classification():
    # A subset of a known ring still identifies the ring: seats sit empty.
    assert classify_layout(NINE_MAX[:5]) == (9, "matched the 9-max ring")
    assert classify_layout(NINE_MAX)[0] == 9

    # An unseen layout falls back to counting, rather than being forced onto a
    # known ring. No 6-max footage exists yet, so 6-max must take this path.
    seats, how = classify_layout([(0.30, 0.20), (0.70, 0.20), (0.10, 0.50),
                                  (0.90, 0.50), (0.30, 0.85), (0.70, 0.85)])
    assert seats == 6, seats
    assert "counted" in how
    print("layout classification    ok")


def test_rank_templates():
    from railbird.cards import templates
    for corner in (False, True):
        have = set(templates(corner))
        # '0' stands in for a ten: its '1' is too thin to survive detection,
        # and no other rank contains a zero.
        assert have == set("23456789JQKA0"), (corner, sorted(have))
    print("rank templates           ok")


def test_cards_on_real_frames():
    if not (FRAME.exists() and FRAME_565.exists()):
        print("card reads               skipped (frames absent)")
        return
    import cv2
    from railbird.cards import read_cards
    from railbird.windows import detect_windows

    # Boards and hole cards read off the frames by eye.
    expected = {
        (FRAME, 3): "Jc Th 6h 7c 9h",     # board, includes a ten
        (FRAME, 1): "Qh 9d",              # hero hole cards, corner-rank path
        (FRAME_565, 2): "2d 5s Kd 5d Jc",  # board
        (FRAME_565, 0): "Ad Kd",          # hero hole cards
    }
    for (path, slot), want in expected.items():
        frame = cv2.imread(str(path))
        wins = detect_windows(frame, green_v_min=80)
        got = " ".join(str(c) for c in read_cards(frame, wins[slot]))
        assert got == want, f"{path.name} slot {slot}: got {got!r}, want {want!r}"
    print("card reads               ok (2 boards, 2 hole-card pairs)")


def test_on_real_frame():
    if not FRAME.exists():
        print(f"pixel stages             skipped (no {FRAME.name}; run the ffmpeg slice)")
        return
    import cv2
    from railbird.seats import read_seats
    from railbird.title import read_title
    from railbird.windows import detect_windows

    frame = cv2.imread(str(FRAME))
    wins = detect_windows(frame, green_v_min=80)
    assert len(wins) == 4, f"expected 4 windows, got {len(wins)}"

    for w in wins:
        assert w.bbox is not None, "every window should have extents"
        _, _, ww, wh = w.bbox
        assert 1100 < ww < 1200 and 820 < wh < 900, w.bbox

    titles = {read_title(frame, w).table_id.table_no for w in wins}
    assert titles == {"17", "01", "08", "27"}, titles

    # Purple 08, bottom-left: seven occupied seats, counted by eye.
    seats = read_seats(frame, wins[2])
    assert len(seats) == 7, f"expected 7 seats, got {len(seats)}"
    assert sum(s.is_hero for s in seats) == 1, "exactly one hero seat"
    assert {s.stack for s in seats} == {200.0, 40.9, 67.9, 214.5, 80.1, 203.6, 206.2}

    # Every seat sits on the calibrated nine-seat ring, so the table is 9-max
    # even though only seven seats are occupied in this frame.
    assert classify_layout([s.anchor for s in seats]) == (9, "matched the 9-max ring")
    print("pixel stages             ok (4 windows, 4 titles, 7 seats, 9-max)")


def main():
    test_title_parsing()
    test_stack_parsing()
    test_action_parsing()
    test_layout_classification()
    test_rank_templates()
    test_on_real_frame()
    test_cards_on_real_frames()
    print("\nall cv checks passed")


if __name__ == "__main__":
    main()
