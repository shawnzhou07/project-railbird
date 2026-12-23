"""Window geometry: title-band extents, and what happens when they are wrong.

These are synthetic frames rather than real ones. Window extents are pure
geometry -- a flat band of one colour, interrupted or not -- so a drawn frame
exercises the same code path as a screenshot and runs on a clean checkout where
frames/ does not exist.

Why this file exists: the recovered window WIDTH is the denominator of every
seat anchor, so a short read slides every seat in that window off the
calibrated ring at once. Measured on the corpus before the fix, 4 windows in
645 were read short -- by up to 23% -- and each one renumbered a whole table.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import frame as frame_mod
from railbird import seats as seats_mod
from railbird.windows import TITLE_SEED_DY, _title_band_extent

BAR = (25, 23, 23)          # the flat title-bar grey, as measured
DESKTOP = (90, 90, 90)      # what sits between two tiled windows
HIGHLIGHT = (76, 76, 76)    # a toolbar button's hover highlight, lum ~76


def _bar_frame(left=50, right=500, top=10, bottom=50, width=600):
    """A frame holding one window's title bar and nothing else."""
    f = np.zeros((200, width, 3), np.uint8)
    f[:, :] = DESKTOP
    f[top:bottom + 1, left:right + 1] = BAR
    return f


def _lights_y(top=10):
    """A light centre whose seed row lands inside the bar drawn above."""
    return top + TITLE_SEED_DY + 10      # seed_y = ry - TITLE_SEED_DY


def test_a_clean_title_bar_gives_the_window_width():
    f = _bar_frame()
    got = _title_band_extent(f, 70, _lights_y())
    assert got is not None
    left, right, _top = got
    assert (left, right) == (50, 500), got
    print("clean title bar          ok (width recovered exactly)")


def test_a_hover_highlight_does_not_shrink_the_window():
    """The real defect: hovering a toolbar icon lights it up and ends the walk.

    The highlight covers the seed row but not the whole bar, so walking several
    rows and taking the furthest recovers the true edge. Before this, the first
    break stopped the walk and the window came back 15% narrow.
    """
    f = _bar_frame()
    ry = _lights_y()
    seed = ry - TITLE_SEED_DY
    # A 70px highlight at the right end, over the seed row and below it.
    f[seed:seed + 7, 430:501] = HIGHLIGHT

    left, right, _ = _title_band_extent(f, 70, ry)
    assert (left, right) == (50, 500), (left, right)

    # And the single-row read it replaced really would have stopped early.
    row = f[seed].astype(int)
    strict = 70
    while np.abs(row[strict + 1] - np.array(BAR)).max() <= 6:
        strict += 1
    assert strict == 429, strict
    print("hover highlight          ok (full width, single row would give 429)")


def test_the_walk_does_not_leak_into_the_next_window():
    """A gap-tolerant walk would merge two tiled windows into one.

    The measured gap between neighbours is 14-17px of desktop -- NARROWER than
    the 71-72px hover highlight -- so break width cannot tell them apart. What
    makes taking the furthest row safe is that no row's walk crosses the gap at
    all: desktop sits at luminance ~90 against a bar at ~24.
    """
    f = _bar_frame(left=50, right=500)
    f[10:51, 517:1000] = BAR            # the neighbour, 16px of desktop apart
    left, right, _ = _title_band_extent(f, 70, _lights_y())
    assert (left, right) == (50, 500), (left, right)
    print("neighbouring window      ok (walk stops at the gap)")


def test_a_fully_covered_bar_is_not_silently_widened():
    """When every usable row is covered the width is simply not recoverable.

    This is a real case: one window sat at the top of the screen with only a
    thin slice of bar above its lights, and the highlight spanned all of it.
    The read is short and _off_ring is what catches it -- see below.
    """
    f = _bar_frame()
    ry = _lights_y()
    f[ry - TITLE_SEED_DY - 8:ry - TITLE_SEED_DY + 8, 430:501] = HIGHLIGHT
    left, right, _ = _title_band_extent(f, 70, ry)
    assert right == 429, right
    print("fully covered bar        ok (reads short, does not invent a width)")


def test_a_mis_measured_window_is_refused_not_renumbered():
    """Part-on, part-off the ring means wrong extents, not a new layout.

    A short width scales each anchor outward by a factor that grows with x, so
    the leftmost seats still snap and the rest do not. An uncalibrated layout
    looks different: nothing snaps at all. Only the first may be refused --
    rank indexing is the documented degradation for the second.
    """
    ring = frame_mod.ring_positions(seats_mod.NINE_MAX)

    assert not frame_mod._off_ring(list(ring)), "the ring itself is on the ring"

    # The f521 case: the window came back 1157/951 = 1.23x too narrow.
    squashed = [(x * 1.2310, y) for x, y in ring]
    assert frame_mod._off_ring(squashed), "a 23% short window must be refused"

    # Nothing near the ring: an unfamiliar layout, which rank indexing handles.
    assert not frame_mod._off_ring([(0.5, 0.5), (0.52, 0.5), (0.48, 0.5)])
    print("mis-measured window      ok (refused; unknown layout still ranks)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()


def test_the_banded_bottom_edge_scan_answers_what_the_whole_band_did():
    """The bottom-edge scan reads rows in bands and stops at the first hit.

    Each row's test depends on that row alone, so banding cannot change the
    answer -- but the whole point of the band is that it stops early, so the
    equivalence is worth pinning rather than reasoning about. Checked against
    the straight whole-band computation this replaced, over randomised frames
    with uniform rows sprinkled at varied depths so the hit lands in the first
    band, a later band, and not at all.
    """
    from railbird.windows import (BORDER_MIN_MEAN, BORDER_UNIFORMITY,
                                  EDGE_INSET, _bottom_edge)

    def whole_band(frame, left, right, title_bottom):
        h = frame.shape[0]
        x0 = min(left + EDGE_INSET, right)
        x1 = max(right - EDGE_INSET, x0 + 1)
        start = max(0, title_bottom)
        if start >= h:
            return None
        rows = frame[start:, x0 : x1 + 1].mean(axis=2)
        p10, p90 = np.percentile(rows, (10, 90), axis=1)
        passes = (((p90 - p10) <= BORDER_UNIFORMITY)
                  & (rows.mean(axis=1) >= BORDER_MIN_MEAN))
        hit = np.flatnonzero(passes)
        return int(start + hit[0]) if hit.size else None

    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(120):
        h, w = int(rng.integers(200, 900)), int(rng.integers(400, 700))
        f = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for y in rng.choice(h, size=int(rng.integers(1, 6)), replace=False):
            f[y, :] = int(rng.integers(30, 250))     # a uniform row, maybe bright
        left = int(rng.integers(0, w // 3))
        right = int(rng.integers(left + 150, w))
        title_bottom = int(rng.integers(0, h))
        assert _bottom_edge(f, left, right, title_bottom) == whole_band(
            f, left, right, title_bottom)
        checked += 1
    print(f"banded bottom edge       ok ({checked} randomised frames agree)")


def test_blob_filtering_keeps_the_same_components_the_loop_kept():
    """The traffic-light blob filter runs in numpy, not a Python loop.

    A real frame's colour mask is mostly speckle -- anything reddish anywhere
    on a desktop -- and every one of those is a connected component that the
    old loop visited to reject on area. Pinned against that loop: same
    survivors, same order, including the h == 0 guard.
    """
    import cv2

    from railbird.windows import (ASPECT_MAX, ASPECT_MIN, CAND_AREA_MAX,
                                  CAND_AREA_MIN, CAND_WIDTH_MAX,
                                  CAND_WIDTH_MIN, _blob_candidates)

    def by_loop(mask):
        n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            if not (CAND_AREA_MIN <= area <= CAND_AREA_MAX):
                continue
            if not (CAND_WIDTH_MIN <= w <= CAND_WIDTH_MAX):
                continue
            if h == 0 or not (ASPECT_MIN <= w / h <= ASPECT_MAX):
                continue
            cx, cy = cent[i]
            out.append((int(round(cx)), int(round(cy)), int(w)))
        return out

    rng = np.random.default_rng(3)
    for density in (0.0, 0.002, 0.02):
        mask = (rng.random((400, 600)) < density).astype(np.uint8) * 255
        for _ in range(25):                  # blobs that survive the filter
            cv2.circle(mask, (int(rng.integers(0, 600)), int(rng.integers(0, 400))),
                       int(rng.integers(2, 20)), 255, -1)
        assert _blob_candidates(mask) == by_loop(mask), density
    assert _blob_candidates(np.zeros((40, 40), np.uint8)) == []
    print("blob filter              ok (same survivors as the loop)")


# What the bottom border and the felt above it actually measure. Taken from
# recording ae703399803a5480 at ~128s, where the SAME window's border row read
# 42.0 in one frame and 39.2 in the next, over felt at 18 in both.
FELT = (18, 18, 18)
BORDER_BRIGHT = (42, 42, 42)
BORDER_DIM = (39, 39, 39)


def _table_frame(border, *, left=40, right=560, top=10, bottom=50,
                 edge=300, height=600, width=600):
    """A window: title bar, felt below it, one border row, clutter under that.

    `border` is the colour of that row -- the only thing that differs between
    the two frames this is drawn from. Below the border the desktop is drawn
    MOTTLED, because that is what is really down there: wallpaper, other
    windows, a dock. A flat grey fill would itself read as a border row and
    the fixture would prove nothing.
    """
    f = np.zeros((height, width, 3), np.uint8)
    rng = np.random.default_rng(7)
    f[:, :] = rng.integers(40, 140, size=(height, width, 1), dtype=np.uint8)
    f[top:bottom + 1, left:right + 1] = BAR
    f[bottom + 1:edge, left:right + 1] = FELT
    if border is not None:
        f[edge, left:right + 1] = border
    return f


def _bottom_of(f, left=40, right=560, top=10):
    from railbird.windows import _bottom_edge
    return _bottom_edge(f, left, right, top + TITLE_SEED_DY + 14)


def test_a_border_row_a_shade_under_the_threshold_is_still_the_border():
    """The defect this fixes, and it cost whole tables.

    A window's bottom border is a flat line drawn against the felt, and
    `BORDER_MIN_MEAN` alone decided it at 40. MEASURED on recording
    ae703399803a5480 at ~128s: one window's border read 42.0 in one frame and
    39.2 in the next, with the felt at 18 in both. The dim frame found no
    border, so the window ran to the bottom of the capture and came back 1,031
    rows tall against a true 469 -- every seat anchor in it squashed off the
    calibrated ring, the ring match lost, and the seats then numbered by RANK,
    which renumbers the whole table the moment one plate goes unread.
    """
    bright = _bottom_of(_table_frame(BORDER_BRIGHT))
    dim = _bottom_of(_table_frame(BORDER_DIM))
    assert bright == 300, bright
    assert dim == 300, dim


def test_felt_alone_is_not_a_border_however_flat_it_is():
    """The felt is flatter than the border -- drawn here with no variation at
    all -- so flatness cannot be what picks the row out. Only a row standing
    clear of the felt above it may end the window.
    """
    f = _table_frame(None)          # no border row at all: felt to the clutter
    assert _bottom_of(f) is None, _bottom_of(f)
