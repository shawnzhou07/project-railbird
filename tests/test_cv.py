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
# Five seconds later: the same hand, now at showdown with two hands face up.
FRAME_SHOWDOWN = ROOT / "frames" / "pv_006.png"
# Purple 01 mid-hand, read by eye: Jay321 in for 0.5 BB and folding, el_parcero
# in for 1 BB, lanbo_one raising to 2 BB, 1.8 BB already in the middle, and
# only those last two still live. Every number here came from the screenshot.
FRAME_BETS = ROOT / "frames" / "pv_011.png"


def test_title_parsing():
    t = parse_title("NLHA Purple 17 - $0.25 / $0.50 ($0.10) [9] CO, SF")
    assert t is not None
    assert (t.game, t.pool, t.table_no) == ("NLHA", "Purple", "17")
    assert (t.sb, t.bb, t.ante, t.bracket_n) == (0.25, 0.50, 0.10, 9)

    # table_no is a string: zero padding is part of the table's name.
    assert parse_title("NLHA Purple 08 - $0.25 / $0.50 [8]").table_no == "08"
    assert parse_title("NLHA Purple 08 - $0.25 / $0.50 [8]").ante is None

    # tesseract drops the closing bracket when a toolbar icon runs into it
    assert parse_title("NLHA Purple 01 - $0.25 / $0.50 ($0.10) [10 CO, SF").bracket_n == 10
    assert parse_title("nothing resembling a title") is None

    # THE BRACKET IS OPTIONAL TOO, and that is the fix worth a test of its
    # own. Five or six tables tiled makes the window ~620px wide, the title
    # strip stops at the window edge, and the line is cut after the blinds.
    # The text is perfect and the old regex refused it for a group that is not
    # part of the table's identity -- 26% of one recording's window reads.
    cut = parse_title("NLHA Red 12 - $0.10 / $0.25 ")
    assert cut is not None, "a title cut after the blinds still names a table"
    assert (cut.game, cut.pool, cut.table_no) == ("NLHA", "Red", "12")
    assert (cut.sb, cut.bb, cut.ante, cut.bracket_n) == (0.1, 0.25, None, None)

    # And the price of that, refused where it shows: a line cut MID-NUMBER
    # reads as a stake no table has. Two recordings produced "$0.10 / $0",
    # whose hands then divided by a big blind of zero.
    assert parse_title("NLHA Red 12 - $0.10 / $0") is None
    assert parse_title("NLHA Red 12 - $0 / $0.25") is None
    assert parse_title("NLHA Red 12 - $0.25 / $0.1") is None, "bb under sb"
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
        keys = set(templates(corner))
        # '0' stands in for a ten: its '1' is too thin to survive detection,
        # and no other rank contains a zero.
        ranks = {k.split("#")[0] for k in keys}
        assert ranks == set("23456789JQKA0"), (corner, sorted(ranks))
        hero = {k.split("#")[0] for k in keys if "#h" in k}
        if not corner:
            assert not hero, sorted(hero)      # big glyphs are one scale only
            continue
        # The hero's own cards are drawn larger, so corner ranks carry a second
        # template at that scale. 'Q' must NOT: at hero scale its tail blurs
        # away and it outscores '0' on a ten's zero, and a lone '0' is how a
        # ten is identified at all.
        assert hero, "corner templates lost their hero-scale entries"
        assert "Q" not in hero
        assert hero <= ranks
    print("rank templates           ok (two corner scales, no hero Q)")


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


def test_seat_indexing():
    """The bottom-centre chair is seat 0, and the ring runs clockwise.

    Regression: that chair sits exactly on the 0/2*pi branch cut, so an anchor a
    thousandth of a window to the right of centre used to wrap to 359.9 deg and
    sort last. Both sides of centre must give seat 0.
    """
    from railbird.frame import assign_seat_indices, ring_angle

    ring = [(0.40, 0.26), (0.60, 0.26), (0.19, 0.32), (0.81, 0.32),
            (0.075, 0.54), (0.925, 0.54), (0.21, 0.79), (0.79, 0.79)]
    for hero_x in (0.496, 0.500, 0.504):
        anchors = [(hero_x, 0.91)] + ring
        idx = assign_seat_indices(anchors)
        assert idx[0] == 0, f"hero at x={hero_x} got seat {idx[0]}"
        # Clockwise: the seat to the hero's left on screen is next.
        assert anchors[idx.index(1)] == (0.21, 0.79)
        assert anchors[idx.index(8)] == (0.79, 0.79)
        assert sorted(idx) == list(range(9))

    # A partial roster still starts at the chair nearest bottom-centre.
    sparse = [(0.81, 0.32), (0.50, 0.91), (0.075, 0.54)]
    assert assign_seat_indices(sparse) == [2, 0, 1]

    # Snapped to a calibrated ring, an index names a CHAIR. A missed seat must
    # therefore leave a gap rather than shifting everyone after it up one.
    from railbird.seats import NINE_MAX
    assert assign_seat_indices(ring, NINE_MAX) == [4, 5, 3, 6, 2, 7, 1, 8]
    assert assign_seat_indices(sparse, NINE_MAX) == [6, 0, 2]
    # A seat off the ring falls back to ranking rather than snapping wrongly.
    assert assign_seat_indices([(0.50, 0.91), (0.44, 0.50)], NINE_MAX) == [0, 1]
    assert assign_seat_indices([]) == []
    assert abs(ring_angle((0.50, 0.91))) < 1e-9
    print("seat ring indexing       ok (branch cut, partial rosters)")


def test_pot_parsing():
    from railbird.frame import POT_RE

    for text, want in [("Total Pot : 13.5 BB", "13.5"), ("Total Pot: 3 BB", "3"),
                       ("Total Pot : 206,2 BB", "206,2"), ("Tota| Pot : 38.3 B8", "38.3")]:
        m = POT_RE.search(text)
        assert m and m.group(1) == want, (text, m and m.group(1))
    for bad in ("Total Pot :", "13.5", "Waiting for players"):
        assert POT_RE.search(bad) is None, bad
    print("pot pill parsing         ok")


def test_frame_state_on_real_frame():
    if not FRAME.exists():
        print(f"frame composition        skipped (no {FRAME.name})")
        return
    import cv2
    from railbird.frame import read_frame

    fs = read_frame(cv2.imread(str(FRAME)), 1)
    assert len(fs.tables) == 4, len(fs.tables)
    # Slots are in reading order and stable, so the table in each is known.
    assert [t.table.table_no for t in fs.tables] == ["17", "01", "08", "27"]
    for t in fs.tables:
        assert t.max_seats == 9, (t.slot, t.max_seats)
        assert t.hero_seat == 0, (t.slot, t.hero_seat)
        assert sum(s.is_hero for s in t.seats) == 1
        assert len(t.board) <= 5
        # Seat index is a CHAIR on the ring, not a rank among the seats that
        # happened to read, so an empty chair leaves a gap and that is correct.
        idx = [s.seat for s in t.seats]
        assert len(set(idx)) == len(idx), idx
        assert all(0 <= i < t.max_seats for i in idx), idx
        assert idx == sorted(idx), idx

    purple27 = fs.tables[3]
    assert purple27.board == ["Jc", "Th", "6h", "7c", "9h"], purple27.board
    assert purple27.pot == 13.5, purple27.pot
    assert purple27.dealer_seat == 6, purple27.dealer_seat

    if not FRAME_SHOWDOWN.exists():
        print("frame composition        ok (4 tables, hero@0; no showdown frame)")
        return
    # Five seconds on, the same table is at showdown: two opponents' hands are
    # face up and must land on THEIR seats, not in the board.
    sd = read_frame(cv2.imread(str(FRAME_SHOWDOWN)), 6).tables[3]
    assert sd.board == ["Jc", "Th", "6h", "7c", "9h"], sd.board
    exposed = {s.seat: s.hole_cards for s in sd.seats if s.hole_cards}
    assert exposed == {4: ["Kc", "9s"], 8: ["Js", "2s"]}, exposed
    print("frame composition        ok (4 tables, hero@0, board/hole split)")


def test_occlusion_causes():
    """Clean plates must classify clean, or every hand gets a false cause.

    Measured: clean name plates sit at 0.0-0.1% overlay colour and blocked
    ones at 1.0-10.2%, so the two do not overlap.
    """
    import numpy as np
    from railbird.occlusion import GOLD_MIN_FRAC, classify, gold_fraction

    # Flat dark plate and plain white text: nothing in the way.
    plate = np.full((30, 200, 3), 24, np.uint8)
    assert gold_fraction(plate) == 0.0
    assert classify(plate) is None
    plate[10:20, 20:180] = 240
    assert classify(plate) is None
    assert classify(np.zeros((0, 0, 3), np.uint8)) is None

    # A band of GG's warm overlay colour across the plate is an occlusion.
    blocked = np.full((30, 200, 3), 24, np.uint8)
    blocked[12:18, :] = (40, 180, 240)          # BGR amber
    assert gold_fraction(blocked) > GOLD_MIN_FRAC
    found = classify(blocked)
    assert found is not None and found.cause

    if not FRAME.exists():
        print("occlusion causes         ok (synthetic only; no frames)")
        return
    # On a real frame every readable name must come back clean.
    import cv2
    from railbird.seats import read_seats
    from railbird.windows import detect_windows

    frame = cv2.imread(str(FRAME))
    wins = detect_windows(frame, green_v_min=80)
    clean = total = 0
    for w in wins:
        for seat in read_seats(frame, w):
            if not seat.name:
                continue
            nx, ny, nw, nh = seat.name_box
            total += 1
            clean += classify(frame[ny:ny+nh, nx:nx+nw]) is None
    assert total >= 20, total
    assert clean == total, f"{total - clean} readable plates called occluded"
    print(f"occlusion causes         ok ({total}/{total} readable plates clean)")


def test_bet_labels_on_real_frame():
    """Chip amounts on the felt, and the arithmetic that checks them.

    GG prints its own "Total Pot" caption, so the bets plus the collected pile
    must add up to it. That is an end-to-end check no single reading can fake.
    """
    if not FRAME_BETS.exists():
        print("bet labels               SKIP (no frames/pv_011.png)")
        return
    import cv2

    from railbird.frame import read_frame

    table = read_frame(cv2.imread(str(FRAME_BETS)), 11).tables[1]
    bets = {s.seat: s.committed for s in table.seats if s.committed is not None}
    assert sorted(bets.values()) == [0.5, 1.0, 2.0], bets
    assert table.centre_pile == 1.8, table.centre_pile
    assert table.pot == 5.3, table.pot
    assert abs(table.centre_pile + sum(bets.values()) - table.pot) < 0.051
    print(f"bet labels               ok (bets {sorted(bets.values())} "
          f"+ pile {table.centre_pile} == pot {table.pot})")


def test_folded_plates_read_as_dim():
    """GG dims a seat's plate once it is out of the hand. On this frame only
    el_parcero and lanbo_one are still in, and both of them are betting."""
    if not FRAME_BETS.exists():
        print("folded plates            SKIP (no frames/pv_011.png)")
        return
    import cv2

    from railbird.frame import read_frame

    table = read_frame(cv2.imread(str(FRAME_BETS)), 11).tables[1]
    live = {s.seat for s in table.seats if s.has_cards}
    betting = {s.seat for s in table.seats if s.committed and s.committed >= 1.0}
    assert len(live) == 2, {s.seat: s.has_cards for s in table.seats}
    assert betting <= live, (betting, live)
    # A seat GG labelled "Fold" can never be lit -- two independent signals.
    folded_pill = {s.seat for s in table.seats if s.action == "fold"}
    assert not (folded_pill & live), (folded_pill, live)
    print(f"folded plates            ok ({len(live)} live, "
          f"{len(table.seats) - len(live)} dim, fold pill agrees)")


def test_hero_is_not_the_acting_player():
    """GG rings the seat whose turn it is with a gold glow in the same hue
    range as the hero's orange name. Exactly one seat per table is the hero,
    and the highlighted seat must keep its own name rather than having the
    orange ink mask applied to its white text.
    """
    if not FRAME_BETS.exists():
        print("hero vs highlight        SKIP (no frames/pv_011.png)")
        return
    import cv2

    from railbird.frame import read_frame

    state = read_frame(cv2.imread(str(FRAME_BETS)), 11)
    for table in state.tables:
        heroes = [s for s in table.seats if s.is_hero]
        assert len(heroes) == 1, (table.slot, [s.name for s in heroes])
        # The hero's name is the same person at every table in one video.
        assert heroes[0].name and "ayve" in heroes[0].name.lower(), heroes[0].name
    # lanbo_one is the acting seat on this frame, gold ring and all.
    table = state.tables[1]
    acting = [s for s in table.seats if s.name and "anbo" in s.name]
    assert acting and not acting[0].is_hero, [(s.name, s.is_hero) for s in table.seats]
    print("hero vs highlight        ok (1 hero per table, acting seat keeps its name)")


def test_pip_gate_is_wider_than_the_rank_gate():
    """A suit pip is not a rank glyph. They shared one size gate, so a pip a
    couple of pixels wider than the widest rank disqualified the rank above it
    and the whole card vanished -- which is how the hero's second hole card
    was lost in all 67 frames of one hand. Measured over 314 pips, widths run
    to 0.0240 of window width against a 0.023 rank limit.
    """
    from railbird.cards import (CORNER_MAX_H, CORNER_MAX_W, PIP_MAX_H,
                                PIP_MAX_W)

    assert PIP_MAX_W > CORNER_MAX_W, (PIP_MAX_W, CORNER_MAX_W)
    assert PIP_MAX_H > CORNER_MAX_H, (PIP_MAX_H, CORNER_MAX_H)
    assert PIP_MAX_W >= 0.0240, PIP_MAX_W      # the widest pip measured
    print("pip vs rank gate         ok (pip gate clears the measured range)")


def main():
    test_title_parsing()
    test_stack_parsing()
    test_action_parsing()
    test_layout_classification()
    test_rank_templates()
    test_on_real_frame()
    test_cards_on_real_frames()
    test_seat_indexing()
    test_pot_parsing()
    test_frame_state_on_real_frame()
    test_occlusion_causes()
    test_bet_labels_on_real_frame()
    test_folded_plates_read_as_dim()
    test_hero_is_not_the_acting_player()
    test_pip_gate_is_wider_than_the_rank_gate()
    print("\nall cv checks passed")


if __name__ == "__main__":
    main()


def test_pip_pairs_with_the_rank_above_it_by_centre():
    """A ten's corner is a lone '0', but its pip is centred under '1'+'0' and
    is wider than the glyph. Pairing on left edges put them 14px apart against
    a 13.9px limit, so the card was dropped -- it cost the hero's second hole
    card in real hands. Centres are 6.5px apart and pair comfortably.
    """
    import numpy as np
    from railbird.cards import PIP_MAX_DX, _corner_boxes

    wh, ww = 864, 1159                       # a real 2x2 window
    win = np.zeros((wh, ww, 3), np.uint8)
    win[638:638 + 24, 587:587 + 13] = 255    # the '0' of a ten
    win[666:666 + 26, 573:573 + 28] = 255    # the suit pip, wider and centred

    assert abs(573 - 587) > PIP_MAX_DX * ww          # left edges: too far apart
    assert abs((573 + 14) - (587 + 6.5)) < PIP_MAX_DX * ww   # centres: fine

    found = [(x, y, w, h) for x, y, w, h, _ in _corner_boxes(win)]
    assert found == [(587, 638, 13, 24)], found
    print("corner pip pairing       ok (centres, not left edges)")


def test_a_fanned_card_still_reads():
    """GG fans the hero's hole cards: the right one sits ~8-10 degrees off
    vertical. An upright template misses it outright -- a fanned Ad scored
    0.322 as a '4' and 0.078 as an 'A' once straightened. Rotation is tried
    only after an upright match fails, so this can add a card but never
    change one that already reads.
    """
    import cv2
    import numpy as np
    from railbird.cards import ROT_MAX_DEG, _rotate, match_rank, templates

    for rank in ("A", "8", "K"):
        glyph = (templates(True)[rank] * 255).astype(np.uint8)
        glyph = cv2.resize(glyph, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        assert match_rank(glyph, corner=True)[0] == rank          # upright
        for deg in (-10, -8, 8, 10):
            turned = _rotate(glyph, deg)
            assert match_rank(turned, corner=True)[0] == rank, (rank, deg)

    # Beyond the searched range it must give up rather than guess wildly.
    far = _rotate((templates(True)["A"] * 255).astype(np.uint8), ROT_MAX_DEG + 50)
    assert match_rank(far, corner=True)[0] in (None, "A")
    print("fanned hole card         ok (rotation recovers the rank)")


def test_white_text_on_a_dark_panel_is_not_a_card():
    """A spade is identified by the ABSENCE of colour, so any white text on a
    dark panel used to read as one. A tournament leaderboard's countdown sat
    over the felt and produced board cards 'Ts', '9s', '8s'... ticking down
    with the clock. A real card carries its rank twice -- small over the suit
    pip in the corner, large on the face -- so the big glyph must have its
    corner partner. Measured: 706 of 706 coloured cards had one.
    """
    import cv2
    import numpy as np
    from railbird.cards import CORNER_TO_FACE, read_cards, templates
    from railbird.windows import TableWindow

    wh, ww = 860, 1160
    frame = np.zeros((wh, ww, 3), np.uint8)
    win = TableWindow(lights=((0, 0), (0, 0), (0, 0)), title_strip=(0, 0, 0, 0),
                      bbox=(0, 0, ww, wh))

    def draw(img, rank, x, y, h):
        g = (templates(True)[rank] * 255).astype(np.uint8)
        g = cv2.resize(g, (int(h * 0.7), h), interpolation=cv2.INTER_NEAREST)
        img[y:y + g.shape[0], x:x + g.shape[1]][g > 127] = 255

    # A big rank glyph alone, as the clock's digits were: no card behind it.
    draw(frame, "8", 560, 430, 45)
    assert read_cards(frame, win) == []

    # Give it the corner rank and the suit pip under it, and it is a card.
    fx, fy = 560 / ww, (430 + 22) / wh
    cx, cy = int((fx - CORNER_TO_FACE[0]) * ww), int((fy - CORNER_TO_FACE[1]) * wh)
    draw(frame, "8", cx, cy - 12, 24)
    frame[cy + 16:cy + 38, cx:cx + 24] = 255          # the pip
    assert [str(c) for c in read_cards(frame, win)] == ["8s"]
    print("card needs its corner     ok (clock digits rejected)")


def test_plate_border_is_not_part_of_the_name():
    """A vertical rule either side of the name plate gets swept into the crop.

    Measured over two recordings: 36 reads came back wrapped -- including
    '\\ DuzyAleWariat R' 26 times, often enough to become that player's
    resolved display name, which then failed to cluster with the clean reads.

    Only these glyphs, only at the ends. Usernames really do carry punctuation,
    so a blanket strip of non-alphanumerics would corrupt real names to tidy up
    a border artefact.
    """
    from railbird.seats import strip_name_border as strip

    assert strip("| Mathew Lewis |") == "Mathew Lewis"
    assert strip("\\D1G1TALHUMAN}") == "D1G1TALHUMAN"
    assert strip("PipinoPequet}") == "PipinoPequet"
    assert strip("|") == ""
    # Real names, untouched.
    for good in ("Tony @_@", "Moniu@", "DaLang@888&", "Zayveapoker_777",
                 "G Stepanyan", "yixn2026"):
        assert strip(good) == good, good
    print("name plate border        ok (stripped; real punctuation kept)")


def _synthetic_window(scale: float):
    """A minimal macOS-style window drawn at `scale`, 1.0 being 2x footage.

    Built rather than loaded because frames/ is gitignored, so a real-frame
    test for this would skip on a clean checkout -- and the claim under test is
    precisely that detection does not depend on the capture scale.
    """
    import cv2
    import numpy as np

    def s(v):
        return max(1, int(round(v * scale)))

    left, top, w, h = s(50), s(40), s(400), s(300)
    frame = np.full((top + h + s(60), left + w + s(60), 3), 90, np.uint8)
    # Window body: dark felt, deliberately noisy so no body row is mistaken
    # for the flat bottom border.
    rng = np.random.default_rng(0)
    frame[top:top + h, left:left + w] = rng.integers(
        15, 36, (h, w, 3), dtype=np.int16).astype(np.uint8)
    # Flat title band, then the bottom border row.
    frame[top:top + s(56), left:left + w] = 24
    frame[top + h - 1, left:left + w] = 58

    ry = top + s(28)
    rx = left + s(20)
    spacing = 40.0 * scale
    radius = max(2, int(round(9 * scale)))
    for i, bgr in enumerate(((60, 95, 255), (0, 189, 255), (62, 200, 39))):
        cv2.circle(frame, (int(round(rx + i * spacing)), ry), radius, bgr, -1)
    return frame, (left, top, w, h)


def test_window_detection_is_scale_invariant():
    """The same window is found at 2x and at 1x.

    The detector used to hardcode the 2x pixel measurements -- lights ~18px
    across, spaced 40px. A 1x capture halves every one of those at once, which
    silently produced zero windows (and so zero hands, reported as a clean
    `done`) across two entire recordings of good 4-table footage.
    """
    from railbird.windows import detect_windows

    for scale in (1.0, 0.5):
        frame, (left, top, w, h) = _synthetic_window(scale)
        wins = detect_windows(frame)
        assert len(wins) == 1, f"scale {scale}: got {len(wins)} windows"
        win = wins[0]
        assert abs(win.scale - scale) < 0.08, (scale, win.scale)
        assert win.bbox is not None, f"scale {scale}: no extents"
        bx, by, bw, bh = win.bbox
        # Extents are recovered in the frame's own pixels, so they track scale.
        assert abs(bx - left) <= 2 and abs(by - top) <= 2, (win.bbox, left, top)
        assert abs(bw - w) <= 4 and abs(bh - h) <= 4, (win.bbox, w, h)
    print("window scale invariance  ok (one window at 2x and at 1x)")


def test_scale_invariance_rejects_mismatched_lights():
    """Three lights at a plausible pitch are not a window if the sizes are wrong.

    Dropping the absolute area/width filters is only safe because the triplet
    must be self-consistent: evenly spaced AND sized in proportion to that
    spacing. Without this, loosening the filters for 1x would let noise through
    at 2x.
    """
    import cv2
    from railbird.windows import detect_windows

    frame, _ = _synthetic_window(1.0)
    # Same positions, but lights far too small for a 40px pitch.
    frame_bad, _ = _synthetic_window(1.0)
    ry, rx = 40 + 28, 50 + 20
    for i, bgr in enumerate(((60, 95, 255), (0, 189, 255), (62, 200, 39))):
        cv2.circle(frame_bad, (int(rx + i * 40), ry), 9, (24, 24, 24), -1)
        cv2.circle(frame_bad, (int(rx + i * 40), ry), 2, bgr, -1)
    assert len(detect_windows(frame)) == 1, "control frame should detect"
    assert detect_windows(frame_bad) == [], "undersized lights must be rejected"
    print("triplet size consistency ok (undersized lights rejected)")


def test_title_upscale_tracks_the_capture_scale():
    """UPSCALE is a multiple of 2x glyph height, not an absolute.

    At 1x the same title is drawn half as tall, and the documented 3x left it
    too small: 78.1% of 320 title strips parsed, against 100% on 2x footage.
    The failures were one character -- "[9}" for "[9]" -- but an unparsed
    title has no TableId, which ends the table session and splits the hand, so
    it fragmented one table into 33 sessions.

    Clamped at both ends: the sweep that chose 6 for 1x also measured 37.8% at
    10x, where cubic upscaling smooths the strokes away.
    """
    from railbird.title import UPSCALE, UPSCALE_MAX, upscale_for

    assert upscale_for(1.0) == UPSCALE, "2x footage must be left exactly as it was"
    assert upscale_for(0.5) == 2 * UPSCALE, "1x needs twice the upscale"
    # Never below the documented value, never past where it degrades.
    assert upscale_for(2.0) == UPSCALE
    assert upscale_for(0.1) == UPSCALE_MAX
    for bad in (0, None, -1):
        assert upscale_for(bad) == UPSCALE, bad
    print("title upscale by scale   ok (3x at 2x, 6x at 1x, clamped)")


def test_hero_thresholds_only_loosen_on_a_small_capture():
    """The 2x path must be left exactly as measured.

    Hero detection keys on orange ink in the middle of the name plate. At 1x
    the same name is drawn half as tall, so antialiasing blends it into the
    plate: saturation holds (S p75=196 vs 223) but value drops (V p75=90 vs
    117) and almost nothing clears a floor of 120. The hero's seat then goes
    unread -- it gets the grey-text gate meant for opponents -- which flagged
    67-78% of hands on both 1x recordings.

    The looser pair must NOT apply at 2x, where a sweep showed it finding a
    second hero in 2 of 20 windows that the documented pair got right.
    """
    from railbird.seats import (HERO_LO, HERO_LO_SMALL, HERO_MIN_FRAC,
                                HERO_MIN_FRAC_SMALL, SMALL_CAPTURE_SCALE)

    assert HERO_LO_SMALL[2] < HERO_LO[2], "the small-capture floor must be lower"
    assert HERO_MIN_FRAC_SMALL < HERO_MIN_FRAC
    # Hue and saturation are NOT relaxed: only value falls with scale.
    assert HERO_LO_SMALL[:2] == HERO_LO[:2], \
        "only the V floor moves; the ink keeps its hue and saturation at 1x"
    # 2x sits above the switch, 1x below it.
    assert SMALL_CAPTURE_SCALE < 1.0, "2x footage must take the documented path"
    assert 0.5 < SMALL_CAPTURE_SCALE, "1x footage must take the loosened path"
    print("hero thresholds by scale ok (2x untouched, 1x loosened)")


def test_driven_plans_batch_each_stage_across_windows():
    """ocr.drive merges same-stage crops, hands each plan back only its own.

    The thing worth pinning is the slicing: four windows' crops go into one
    call, so a plan that got another window's texts -- or its own in the wrong
    order -- would read a stack as a name and never say so.
    """
    import railbird.ocr as ocr_mod

    calls = []

    def fake_batch(images, psm="7"):
        if images:
            calls.append((psm, len(images)))
        return [f"{psm}:{im}" for im in images]

    real = ocr_mod.ocr_batch
    ocr_mod.ocr_batch = fake_batch
    try:
        def plan(tag, n):
            first = yield [f"{tag}a{i}" for i in range(n)], "7"
            second = yield [f"{tag}b{i}" for i in range(n)], "8"
            return first, second

        got = ocr_mod.drive([plan("x", 2), plan("y", 3), plan("z", 0)])
    finally:
        ocr_mod.ocr_batch = real

    assert got[0] == (["7:xa0", "7:xa1"], ["8:xb0", "8:xb1"])
    assert got[1] == (["7:ya0", "7:ya1", "7:ya2"], ["8:yb0", "8:yb1", "8:yb2"])
    # A plan with nothing to read gets empty lists, not someone else's crops.
    assert got[2] == ([], [])
    # Two stages, two psms, three plans: two calls, not six.
    assert calls == [("7", 5), ("8", 5)], calls
    print("drive batched 3 plans x 2 stages into 2 calls, slices correct")


def test_a_frame_reads_titles_and_seats_in_one_pass_each():
    """Per-stage calls must not scale with the window count.

    A frame holds four windows, and every stage of a window read used to spawn
    its own tesseract. Measured over 24 real frames against dee52b0: 21.2
    tesseract spawns per frame down to 5.1, 1.717s down to 0.860s, and an
    identical FrameState digest.
    """
    import railbird.frame as frame_mod
    import railbird.ocr as ocr_mod
    from railbird.windows import detect_windows

    frame, _ = _synthetic_window(1.0)
    wins = detect_windows(frame, green_v_min=80)
    assert wins, "fixture must produce at least one window"

    calls = []
    real = ocr_mod.ocr_batch

    def counting(images, psm="7"):
        if images:
            calls.append(psm)
        return real(images, psm)

    ocr_mod.ocr_batch = counting
    title_mod = frame_mod.title_mod
    title_mod.ocr_batch = counting
    seats_mod = frame_mod.seats_mod
    seats_mod.ocr_batch = counting
    try:
        frame_mod.read_frame(frame, 0)
    finally:
        ocr_mod.ocr_batch = real
        title_mod.ocr_batch = real
        seats_mod.ocr_batch = real

    # One per non-empty stage, and a synthetic felt has little to read, so the
    # ceiling is what matters: never one per window per stage.
    assert len(calls) <= 4, calls
    print(f"frame pass made {len(calls)} tesseract calls for {len(wins)} windows")


def test_the_hero_name_cap_is_looser_and_only_the_hero_feels_it():
    """The hero's merged letters must survive the plate-chrome filter.

    The hero mask reaches into the antialiased stroke edges, which at 1x welds
    adjacent letters into one component wider than half the plate -- so the
    filter meant to drop the plate rim dropped the name. 47 of 50 measured
    failures were exactly that. See HERO_NAME_W_MAX for the numbers.
    """
    from railbird.seats import HERO_NAME_W_MAX, NAME_W_MAX

    assert HERO_NAME_W_MAX > NAME_W_MAX, \
        "the hero's looser ink mask merges glyphs, so it needs a looser cap"
    # Not so loose that the neighbouring plate's name can be taken for ink:
    # measured, 0.95 pulled in an opponent's name.
    assert HERO_NAME_W_MAX <= 0.9
    # Opponents are gated on desaturation, which keeps glyphs apart; their cap
    # is what rejects the flag and the seat badge and must stay tight.
    assert NAME_W_MAX == 0.5
    print(f"name width caps: opponents {NAME_W_MAX}, hero {HERO_NAME_W_MAX}")


def test_a_neighbours_face_does_not_claim_a_cards_corner():
    """The corner fallback deduped against ANY nearby face, not its OWN.

    The hero's two cards sit 0.050-0.058 of the window apart and a corner rank
    sits 0.0319 to the LEFT of its own face (CORNER_TO_FACE). So when the left
    card's big glyph read and the right card's did not -- which is the normal
    case for the hero, whose faces are clipped by the seat plate -- the right
    card's corner sat 0.054-0.0319 = 0.022 from the LEFT card's claimed face,
    inside the old 0.045 window, and was thrown away as a duplicate. One card
    of two came back, in every frame of the hand, for the one seat whose cards
    are face up throughout. That is the half-read hole card fault.

    Board cards are 0.084-0.087 apart, so 0.085-0.032 = 0.053 cleared 0.045
    and the board never felt it: the bug was specific to hole-card spacing.

    The dedupe now projects the corner to where its own face would be and asks
    for a face THERE, within the measured spread of that offset.
    """
    import cv2
    import numpy as np
    from railbird.cards import CORNER_TO_FACE, read_cards, templates
    from railbird.windows import TableWindow

    wh, ww = 860, 1160
    frame = np.zeros((wh, ww, 3), np.uint8)
    win = TableWindow(lights=((0, 0), (0, 0), (0, 0)), title_strip=(0, 0, 0, 0),
                      bbox=(0, 0, ww, wh))

    def draw(rank, cx, cy, h, corner=True):
        """Draw a rank glyph centred on (cx, cy); return its centre in rel."""
        g = (templates(corner)[rank] * 255).astype(np.uint8)
        g = cv2.resize(g, (int(h * 0.7), h), interpolation=cv2.INTER_NEAREST)
        gh, gw = g.shape
        x, y = int(cx - gw / 2), int(cy - gh / 2)
        frame[y:y + gh, x:x + gw][g > 127] = 255
        return (x + gw / 2) / ww, (y + gh / 2) / wh

    def pip(cx, top):
        frame[int(top):int(top) + 22, int(cx) - 12:int(cx) + 12] = 255

    # Left card: corner, pip, and a big face glyph that read fine.
    ax, ay = 500.0, 640.0
    draw("8", ax, ay, 24)
    pip(ax, ay + 16)
    draw("8", ax + CORNER_TO_FACE[0] * ww, ay + CORNER_TO_FACE[1] * wh, 45,
         corner=False)
    # Right card, 0.054 of the window along: corner only, its face clipped away.
    bx = ax + 0.054 * ww
    draw("K", bx, ay, 24)
    pip(bx, ay + 16)

    got = sorted(str(c) for c in read_cards(frame, win))
    assert got == ["8s", "Ks"], got
    print("corner dedupe            ok (a neighbour's face claims nothing)")


def test_a_rank_on_a_COLOURED_card_survives_the_white_mask():
    """White text bleeds into the card it is printed on, and the mask felt it.

    GG's deck is four-coloured, so a rank glyph is white on a saturated blue,
    green or red body -- except a spade's, which is white on near-black. Where
    the stroke meets the body the pixels blend, and the blend is saturated.
    The glyph mask asked for S <= 60 and so ate the edges of every coloured
    card's rank while leaving a spade's untouched: measured over 955 coloured
    cards, 18% of the bright ink inside a rank's own box sits above 60.

    That is the half-read hole card. The hero holds two cards side by side; the
    dark one reads and the coloured one breaks into pieces that fit no
    template, so the hand comes back holding one card in every frame of it.
    Swept on three recordings, the hero read both cards in 1, 39 and 296
    seat-frames before and 490, 724 and 321 after, with the number of SPADE
    hole cards read unchanged to the card on all three.

    This draws the same card twice -- once black, once blue -- with the glyph
    antialiased into the body as the client draws it, and asks for both.
    """
    import cv2
    import numpy as np
    from railbird.cards import CORNER_TO_FACE, read_cards, templates
    from railbird.windows import TableWindow

    # A 1x capture's window, where the corner rank is 12px tall and a stroke
    # is two pixels wide -- the size the fault was measured at.
    wh, ww = 461, 612
    frame = np.zeros((wh, ww, 3), np.uint8)
    win = TableWindow(lights=((0, 0), (0, 0), (0, 0)), title_strip=(0, 0, 0, 0),
                      bbox=(0, 0, ww, wh))
    blue = cv2.cvtColor(np.uint8([[[105, 255, 210]]]), cv2.COLOR_HSV2BGR)[0, 0]

    def card(cx, cy, rank, body):
        """A card body with its corner rank and suit pip, antialiased on."""
        frame[int(cy) - 20:int(cy) + 80, int(cx) - 16:int(cx) + 40] = body
        for h, ox, oy, corner in (
                (12, 0.0, 0.0, True),
                (26, CORNER_TO_FACE[0] * ww, CORNER_TO_FACE[1] * wh, False)):
            g = (templates(corner)[rank] * 255).astype(np.uint8)
            a = cv2.resize(g, (int(h * 0.7), h), interpolation=cv2.INTER_AREA)
            a = (cv2.GaussianBlur(a, (3, 3), 0.8).astype(np.float32) / 255)[..., None]
            x, y = int(cx + ox - a.shape[1] / 2), int(cy + oy - a.shape[0] / 2)
            patch = frame[y:y + a.shape[0], x:x + a.shape[1]].astype(np.float32)
            frame[y:y + a.shape[0], x:x + a.shape[1]] = (
                patch * (1 - a) + 255 * a).astype(np.uint8)
        frame[int(cy) + 8:int(cy) + 20, int(cx) - 6:int(cx) + 6] = 255

    card(200.0, 160.0, "8", (12, 12, 12))        # a spade: white on near-black
    card(360.0, 160.0, "K", blue)                # a diamond: white on blue

    got = sorted(str(c)[0] for c in read_cards(frame, win))
    assert got == ["8", "K"], got
    print("coloured card's rank     ok (the mask no longer eats its edges)")


def test_a_dim_chip_label_reads_and_a_stack_line_is_not_one():
    """The felt's chip labels on a 1x capture, and the line that is not one.

    The mask that finds them asked for V >= 190 and S <= 60, measured off a 2x
    frame where the middle of a stroke really is that bright and that white. A
    1x capture draws the same text half as tall, so almost every pixel of it
    is white blended with green felt: dimmer, and saturated. Measured over 965
    windows of one 1x recording, the old gate read ONE chip label in all of
    them and never read the pot pile at all -- the committed-chips channel was
    dark, which is why nothing could corroborate a seat's money.

    Loose enough to catch that text, the mask also catches the blended rim of
    the CYAN stack line on a seat plate: at V >= 150, 724 of 2,020 readings
    were a seat's own stack. That is a bet read as a stack, and it lands on
    that seat's own ray where `assign_bets` cannot tell it from a real bet. So
    a candidate overlapping a cyan line is refused by position.
    """
    import cv2
    import numpy as np
    from railbird.bets import read_labels
    from railbird.seats import stack_candidates

    wh, ww = 461, 612
    win = np.full((wh, ww, 3), (44, 74, 44), np.uint8)          # felt
    win[388:432, 215:405] = (32, 32, 32)                        # a seat plate

    def text(s, x, y, colour, th=1):
        layer = np.zeros((wh, ww), np.uint8)
        cv2.putText(layer, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 255, th,
                    cv2.LINE_AA)
        a = (cv2.GaussianBlur(layer, (3, 3), 0.7).astype(np.float32) / 255)[..., None]
        win[:] = (win * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)

    cyan = cv2.cvtColor(np.uint8([[[100, 210, 245]]]), cv2.COLOR_HSV2BGR)[0, 0]
    text("5 BB", 210, 210, (255, 255, 255))             # a bet, out on the felt
    # A stack line, drawn as the client draws one this small: a cyan stroke
    # whose core washes out toward white, which is what clears the gate.
    text("99.5 BB", 240, 418, cyan, th=2)
    text("99.5 BB", 240, 418, (255, 255, 255))

    assert stack_candidates(win), "the stack line should be found as cyan"
    got = read_labels(win)
    assert [l.amount for l in got] == [5.0], [(l.text, l.anchor) for l in got]
    assert got[0].anchor[1] < 0.6, got[0].anchor
    print("dim chip label           ok (read, and the stack line is not a bet)")


def test_a_board_sliding_up_at_showdown_is_not_the_top_seats_hand():
    """When a hand ends GG slides the board upward, toward chairs 4 and 5.

    Measured over four recordings: 70 readings of a board card on that journey
    came to rest 0.146-0.149 from one of those two chairs and were filed as
    that player's hole cards, so the record held the same card twice -- once on
    the board and once in a hand. The same x, the same card, y falling from
    0.51 to 0.40 over eighty frames.

    Nothing needs to follow the movement. A hole card sits 0.065-0.119 from its
    own chair (1,437 assigned cards) and 0.1237 at the 99.5th percentile over
    17,168 readings, so the drift and the real thing do not overlap and the
    radius alone separates them.
    """
    from railbird.cards import Card
    from railbird.frame import split_cards

    chairs = [(4, (0.40, 0.29)), (5, (0.60, 0.29)), (0, (0.50, 0.91))]

    def card(rank, x, y):
        return Card(rank=rank, suit="h", confidence=1.0, rel=(x, y), box=(0, 0, 1, 1))

    # Two stragglers of a board part-way up: 0.147 from chairs 4 and 5.
    drifting = [card("7", 0.4243, 0.4232), card("6", 0.5960, 0.4242)]
    board, hole = split_cards(drifting, chairs)
    assert hole == {}, hole
    assert [str(c) for c in board] == ["7h", "6h"], board

    # The same two chairs' real hole cards, a pair each, still land on them.
    pair = [card("A", 0.374, 0.218), card("K", 0.426, 0.218)]
    board, hole = split_cards(pair, chairs)
    assert list(hole) == [4], (board, hole)
    print("showdown drift           ok (the board is not the top seats' hand)")


def test_the_dealer_button_is_read_on_a_small_capture():
    """The D's own score moves with the capture; the impostors' does not.

    `DEALER_ACCEPT` was put at 0.15 from 2x footage, where a D scored
    0.000-0.084 and everything else 0.214-0.299. A 1x window draws the disc
    7-21px across, so the match upscales it to the 24px template instead of
    shrinking it and the fit loosens by a fixed amount -- the same mis-fit that
    made every hero card rank score 0.222 against cards.MATCH_ACCEPT.

    Re-measured over two 1x recordings and ~3,100 windows: the D scores
    0.11-0.18 and nothing else gets under 0.23, so 0.15 sat inside the D's own
    spread. Every miss was a real button, on screen and through the shape
    gates, scoring 0.16, 0.17 or 0.18.

    This draws the template's own D at both scales on a yellow disc and asks
    for it at each. The 2x case must keep working; the 1x case is the fix.
    """
    import cv2
    import numpy as np
    from railbird.seats import DEALER_YELLOW, dealer_template, find_dealer

    tpl = (dealer_template() * 255).astype(np.uint8)
    lo = DEALER_YELLOW[0][0]
    yellow = cv2.cvtColor(np.uint8([[[(lo[0] + 35) // 2, 200, 220]]]),
                          cv2.COLOR_HSV2BGR)[0, 0]

    def window(ww, wh, disc):
        win = np.full((wh, ww, 3), (40, 70, 40), np.uint8)
        d = cv2.resize(tpl, (disc, disc), interpolation=cv2.INTER_AREA)
        x, y = int(0.3 * ww), int(0.4 * wh)
        patch = np.full((disc, disc, 3), yellow, np.uint8)
        patch[d > 110] = (20, 20, 20)                    # the dark D
        # The capture is not lossless, and that is the whole point: the same
        # softening costs a 26px disc almost nothing (0.079) and a 14px one
        # enough to cross 0.15 (0.168), because the small disc has fewer
        # pixels to carry the shape.
        win[y:y + disc, x:x + disc] = cv2.GaussianBlur(patch, (3, 3), 1.2)
        return win

    # 2x: a 1166px window draws the disc about 26px across.
    got = find_dealer(window(1166, 860, 26))
    assert got is not None, "the 2x button must still read"
    # 1x: a 612px window draws it about 14px across, which upscales to the
    # template and fits less well for no reason but its size.
    got = find_dealer(window(612, 461, 14))
    assert got is not None, "the 1x button is the one that was being lost"
    assert 0.25 < got[0][0] < 0.35, got
    print("dealer button at 1x      ok (read at both capture scales)")


def test_a_seat_wrongly_called_hero_still_gives_up_its_name():
    """The hero test is a pixel vote, and when it is wrong it eats a name.

    Over 20,219 window reads of the 1x recordings, 1,744 reported TWO hero
    seats and 2,235 reported none. The hand's own hero survives that --
    `tracker._hero_seat` votes across every frame of the hand -- but the NAME
    does not. A seat called hero has its name read with the orange ink mask,
    and on a seat that is merely ringed or glowing that mask returns the glow
    rather than the glyphs: one component the full width of the plate, which
    the chrome filter then drops, so no crop ever reaches tesseract. Measured
    over 152,999 readings:

        plain seat read      132,885      named  93.9%
        true hero read        17,708      named  99.3%
        FALSE hero read        2,414      named  70.6%

    The missing 29% is about 710 name readings thrown away on this corpus
    slice, and seats-present-but-unreadable is the third largest sole reason a
    hand is flagged (835 hands).

    So when the orange mask finds nothing name-shaped, the crop is read again
    with the ordinary desaturated gate. A real hero never gets that far, so
    nothing changes where the vote was right, and `is_hero` itself is left
    alone -- this buys back the name without touching the hero vote.
    """
    import cv2
    import numpy as np
    from railbird import seats as seats_mod
    from railbird.windows import TableWindow

    wh, ww = 461, 612
    win = np.full((wh, ww, 3), (44, 74, 44), np.uint8)
    win[388:432, 215:405] = (32, 32, 32)                      # the seat plate

    def text(s, x, y, colour, th=1, sig=0.7):
        layer = np.zeros((wh, ww), np.uint8)
        cv2.putText(layer, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 255, th,
                    cv2.LINE_AA)
        a = (cv2.GaussianBlur(layer, (3, 3), sig).astype(np.float32) / 255)[..., None]
        win[:] = (win * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)

    cyan = cv2.cvtColor(np.uint8([[[100, 210, 245]]]), cv2.COLOR_HSV2BGR)[0, 0]
    glow = cv2.cvtColor(np.uint8([[[14, 210, 150]]]), cv2.COLOR_HSV2BGR)[0, 0]
    win[391:409, 207:318] = glow                              # it is this seat's turn
    text("Lady1103", 214, 404, (255, 255, 255), sig=0.5)      # but the name is WHITE
    text("99.5 BB", 240, 418, cyan, th=2)
    text("99.5 BB", 240, 418, (255, 255, 255))

    frame = np.zeros((900, 900, 3), np.uint8)
    frame[100:561, 100:712] = win
    window = TableWindow(lights=((0, 0), (0, 0), (0, 0)), title_strip=(0, 0, 1, 1),
                         bbox=(100, 100, ww, wh), clipped=False, title=None,
                         scale=0.5)

    plan = seats_mod.plan_seats(frame, window)
    stack_crops, _ = plan.send(None)
    assert len(stack_crops) == 1, "the stack line should be the one candidate"
    name_crops, _ = plan.send(["99.5 BB"])
    assert len(name_crops) == 1, "the glow swallowed the name and nothing was sent to OCR"

    badge_crops, _ = plan.send(["Lady1103"])
    try:
        plan.send([""] * len(badge_crops))
    except StopIteration as done:
        got = done.value
    assert [s.name for s in got] == ["Lady1103"], [s.name for s in got]
    assert got[0].is_hero is True, "the hero vote itself must be left exactly as it was"
    print("false hero name          ok (read back as an ordinary seat)")
