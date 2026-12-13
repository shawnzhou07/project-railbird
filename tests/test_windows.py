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
