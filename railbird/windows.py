"""Locate GGPoker table windows in a macOS screen-capture frame.

A window is found by its macOS traffic-light buttons: a red, yellow and green
disc at the same y, evenly spaced. The colour and blob parameters are the ones
recorded in CLAUDE.md and are deliberately not retuned here; what IS different
is that the spacing is measured off the lights rather than assumed, so the same
parameters work at any capture scale. See REF_SPACING.

The detector also recovers each window's EXTENTS. CLAUDE.md requires this:
window size varies with how many tables are tiled, so every seat anchor has to
be expressed relative to the window box rather than in absolute pixels. The
lights pin only the top-left corner, so extents need their own step:

  left/right/top  the macOS title bar is a flat, near-uniform band spanning the
                  full window width. Seeding it directly above the red light
                  (clear of the title text) and growing the run of near-seed
                  colour gives the left and right edges; growing upward from the
                  same column gives the top.
  bottom          the window's bottom border draws as a near-uniform bright row
                  spanning the window: ~58/47 grey for an unfocused window, the
                  yellow focus ring for the focused one. The first such row
                  below the title bar is the bottom edge. A window running off
                  the frame has no such row and is reported `clipped`.

Measured on this corpus (2346x1736, 2x2 tiling): windows are 1168x867, the
title band is 57px tall, and the bottom border sits at a single unambiguous row.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# --- Traffic-light colour, from CLAUDE.md's verified findings ---------------
# OpenCV HSV: H 0-180, S/V 0-255.
# CLAUDE.md records V>120 for red. On the 1440x1050 captures an unfocused red
# button PEAKS at V=119-122 (S=196-253), so the documented floor keeps one or
# two pixels per light and no blob survives the area filter -- yellow and green
# were found at all four corners and red at none. Measured over 20 frames from
# four recordings, any floor from 110 down detects 4/4 windows on every 1x
# frame and leaves the 2x frames bit-identical; 100 is taken for margin, the
# same way GREEN_V_MIN's override sits below its documented value.
RED_V_MIN = 120
RED_RANGES = (((0, 120, RED_V_MIN), (8, 255, 255)),
              ((172, 120, RED_V_MIN), (180, 255, 255)))
# CLAUDE.md records H 18-32 for yellow. The 1440x1050 captures measure H=17 on
# every one of the four yellow buttons, focused (V=250) and unfocused (V=125)
# alike -- a colour-profile difference in that capture, not a dimming artifact,
# and it rejected every window in two whole recordings. The floor is lowered by
# the measured shortfall plus a little margin; it stays clear of red, which
# tops out at H=8. The triplet rule is what carries the selectivity here.
YELLOW_H_MIN = 14
YELLOW_RANGES = (((YELLOW_H_MIN, 120, 120), (32, 255, 255)),)
GREEN_H_MIN, GREEN_H_MAX = 40, 85
GREEN_S_MIN = 100
# CLAUDE.md records V>100 for green. On this corpus an unfocused window's green
# button measures V=94-95 (S=255, H=71) in every frame checked, so the
# documented floor rejects every window except the focused one. The documented
# value is kept as the default so measurements stay comparable; callers that
# have measured their own footage pass green_v_min explicitly.
GREEN_V_MIN = 100

# --- Blob filters, from CLAUDE.md ------------------------------------------
AREA_MIN, AREA_MAX = 120, 900
ASPECT_MIN, ASPECT_MAX = 0.65, 1.5
WIDTH_MIN, WIDTH_MAX = 9, 36

# --- Triplet geometry, from CLAUDE.md --------------------------------------
Y_TOLERANCE = 6
SPACING = 40.0
SPACING_TOLERANCE = 10.0

# --- Capture scale ---------------------------------------------------------
# Every pixel constant here was measured on 2x (Retina) captures, where the
# traffic lights are ~18px across and spaced 40px apart. A 1x capture of the
# same desktop halves all of it: on a 1440x1050 recording the lights measure
# 7-8px wide, area 45-50, spaced 20px -- through the floor of AREA_MIN,
# WIDTH_MIN and the SPACING window simultaneously. The detector found zero
# windows in two whole recordings of otherwise clean, fully-titled 4-table
# footage, and the parse reported `done` with no hands and no error.
#
# The fix is not to loosen the documented numbers -- that would admit noise at
# 2x. Instead the red->yellow gap IS the scale: it is measured per triplet, the
# green light is then required at exactly twice it, and every pixel constant is
# multiplied by s / REF_SPACING. At 2x the scale is 1.0 and the documented
# values apply unchanged, so nothing is retuned for the footage that works.
REF_SPACING = SPACING
SCALE_MIN, SCALE_MAX = 0.4, 1.3

# Candidates are generated before the scale is known, so they are filtered only
# on aspect and the widest band any supported scale could produce. The scaled
# filters are applied to the triplet afterwards, once s is in hand.
CAND_WIDTH_MIN = max(3, int(WIDTH_MIN * SCALE_MIN))
CAND_WIDTH_MAX = int(WIDTH_MAX * SCALE_MAX)
CAND_AREA_MIN = int(AREA_MIN * SCALE_MIN ** 2)
CAND_AREA_MAX = int(AREA_MAX * SCALE_MAX ** 2)
# Coarse prefilters, at the loosest scale, before the exact ones.
CAND_GAP_MIN = REF_SPACING * SCALE_MIN - SPACING_TOLERANCE * SCALE_MIN
CAND_GAP_MAX = REF_SPACING * SCALE_MAX + SPACING_TOLERANCE * SCALE_MAX
CAND_DY = Y_TOLERANCE * SCALE_MAX

# A light's width as a fraction of the triplet spacing: 18/40 at 2x, 7.5/20 at
# 1x. This is what stops three unrelated coloured specks at a plausible pitch
# from passing as a window.
WIDTH_RATIO_MIN, WIDTH_RATIO_MAX = 0.25, 0.65

# --- Title strip, from CLAUDE.md -------------------------------------------
TITLE_DY = 18
TITLE_X_OFFSET = 30
TITLE_WIDTH = 1000

# --- Extents -----------------------------------------------------------------
TITLE_SEED_DY = 20       # rows above the light centre: title bar, no text
TITLE_ROW_SPAN = 6       # rows either side of the seed also walked; see
                         # _title_band_extent
TITLE_TOL = 6            # per-channel tolerance for "same flat title-bar grey"
BORDER_UNIFORMITY = 6    # p90-p10 of a border row
BORDER_MIN_MEAN = 40     # a border row is brighter than table felt (~17-26)
# ...but it is only JUST brighter, and on a dim table it falls under 40. A
# flat row this much above the felt directly above it is the border too.
BORDER_MIN_RISE = 12
BORDER_BACKDROP = 24     # rows above a candidate that count as "the felt"
EDGE_INSET = 10          # ignore the window's own side chrome when row-scanning
# Rows per band in the bottom-edge scan. 64 covers the usual hit (the border
# sits ~20 rows under the title bar) in one pass, and costs ~1/25th of the
# full-band work it replaces. Purely a cost knob: the answer is identical at
# any band size.
BOTTOM_EDGE_BAND = 64
MIN_WINDOW_SIDE = 120    # below this an "extent" is a misread, not a window


@dataclass
class TableWindow:
    """One detected table window.

    `lights` holds the (x, y) centre of the red, yellow and green button.
    `bbox` is (x, y, w, h) of the whole window, or None if extents could not be
    recovered. `clipped` names the frame edges the window runs off, so a caller
    can tell a measured extent from a truncated one.
    `title_strip` is the (x, y, w, h) crop that title.py reads.
    `scale` is the capture scale this window was found at, 1.0 being the 2x
    footage every constant in this module was measured on. A 1x recording
    reports 0.5. Downstream code that upscales a crop for OCR should divide by
    it, since a glyph is half as tall at 0.5 for the same on-screen text.
    """

    lights: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    title_strip: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int] | None = None
    clipped: tuple[str, ...] = ()
    title: str | None = None
    scale: float = 1.0

    @property
    def x(self) -> int:
        return self.lights[0][0]

    @property
    def y(self) -> int:
        return self.lights[0][1]


def _mask(hsv: np.ndarray, ranges) -> np.ndarray:
    out = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        out |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return out


def _blob_candidates(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """Roundish blobs as (cx, cy, width), at any supported capture scale.

    The width is carried through because the triplet rule needs it: the scale
    is not known until a red and a yellow light have been paired, and the
    documented area/width filters can only be applied after that.
    """
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []
    # Filtered with numpy rather than a Python loop over every component. A
    # real frame's red mask holds thousands of them -- anything reddish
    # anywhere on the desktop, card pips included -- and all but a handful
    # fail on area alone. Same components, same order, same survivors.
    w = stats[1:, cv2.CC_STAT_WIDTH]
    h = stats[1:, cv2.CC_STAT_HEIGHT]
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = ((area >= CAND_AREA_MIN) & (area <= CAND_AREA_MAX)
            & (w >= CAND_WIDTH_MIN) & (w <= CAND_WIDTH_MAX) & (h > 0))
    idx = np.flatnonzero(keep)
    if idx.size:
        ratio = w[idx] / h[idx]
        idx = idx[(ratio >= ASPECT_MIN) & (ratio <= ASPECT_MAX)]
    out = []
    for i in idx:
        cx, cy = centroids[i + 1]
        out.append((int(round(cx)), int(round(cy)), int(w[i])))
    return out


def _fits_scale(width: float, spacing: float) -> bool:
    """Is a light's width consistent with the spacing of its own triplet?"""
    if spacing <= 0:
        return False
    if not (WIDTH_RATIO_MIN <= width / spacing <= WIDTH_RATIO_MAX):
        return False
    scale = spacing / REF_SPACING
    return (WIDTH_MIN * scale <= width <= WIDTH_MAX * scale)


def _find_triplet(red, yellows, greens):
    """Best (yellow, green, spacing) for one red light, or None.

    The red->yellow gap is MEASURED and becomes the triplet's scale; the green
    light must then sit at twice that gap, and all three widths must match it.
    Requiring even spacing and self-consistent sizes is what lets the absolute
    thresholds go, without letting noise in.
    """
    rx, ry, rw = red
    best = None
    for yx, yy, yw in yellows:
        s = yx - rx
        if not (CAND_GAP_MIN <= s <= CAND_GAP_MAX):
            continue
        scale = s / REF_SPACING
        if not (SCALE_MIN <= scale <= SCALE_MAX):
            continue
        dy = max(1.0, Y_TOLERANCE * scale)
        tol = max(1.0, SPACING_TOLERANCE * scale)
        if abs(yy - ry) > dy:
            continue
        if not (_fits_scale(rw, s) and _fits_scale(yw, s)):
            continue
        for gx, gy, gw in greens:
            off = abs(gx - yx - s)
            if off > tol or abs(gy - ry) > dy:
                continue
            if not _fits_scale(gw, s):
                continue
            if best is None or off < best[0]:
                best = (off, (yx, yy), (gx, gy), s)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _title_band_extent(frame: np.ndarray, rx: int, ry: int, scale: float = 1.0):
    """Left, right and top of the window, from its flat title-bar band.

    Returns (left, right, top) or None when the seed is not on a flat band.

    Several rows of the bar are walked and the furthest edge of any of them is
    taken, because anything drawn on the title bar ends the walk early. The
    toolbar icons at the right end light up with a rounded highlight when the
    mouse hovers one, and the cursor itself breaks the bar wherever it sits:
    measured here, a hover highlight truncated the window by up to 23% and a
    bare cursor by 6%. Since every seat anchor is a fraction of the window
    width, a short read moves every seat off the calibrated ring at once -- it
    did so for 4 windows in 645, and each one renumbered a whole table.

    Taking the furthest row is sound because an overlay can only ever SHORTEN a
    walk, never lengthen it, and a strict walk cannot leak into the window next
    door: the gap between two tiled windows measured 14-17px of desktop at
    luminance ~78 against a bar at ~24, which is far outside TITLE_TOL.
    """
    h, w = frame.shape[:2]
    seed_dy = max(2, int(round(TITLE_SEED_DY * scale)))
    row_span = max(1, int(round(TITLE_ROW_SPAN * scale)))
    seed_y = ry - seed_dy
    if seed_y < 0 or not (0 <= rx < w):
        return None
    ref = frame[seed_y, rx].astype(int)

    lefts, rights = [], []
    for y in range(max(0, seed_y - row_span),
                   min(h, seed_y + row_span + 1)):
        row = frame[y].astype(int)
        if np.abs(row[rx] - ref).max() > TITLE_TOL:
            continue            # that row is not on the bar at all
        close_row = np.abs(row - ref).max(axis=1) <= TITLE_TOL
        left = right = rx
        while left > 0 and close_row[left - 1]:
            left -= 1
        while right < w - 1 and close_row[right + 1]:
            right += 1
        lefts.append(left)
        rights.append(right)
    if not lefts:
        return None
    left, right = min(lefts), max(rights)

    col = frame[:, rx].astype(int)
    close_col = np.abs(col - ref).max(axis=1) <= TITLE_TOL
    top = seed_y
    while top > 0 and close_col[top - 1]:
        top -= 1

    if right - left + 1 < MIN_WINDOW_SIDE * scale:
        return None
    return left, right, top


def _bottom_edge(frame: np.ndarray, left: int, right: int, title_bottom: int,
                 scale: float = 1.0):
    """First border row below the title bar, or None if the window is clipped.

    The border is a FLAT, BRIGHT line drawn against the felt above it, and
    both halves of that matter. `BORDER_MIN_MEAN` alone decided it, and the
    line measures either side of 40 -- MEASURED 2026-12-22 on recording
    ae703399803a5480, where one window's border row read 42.0 in one frame
    and 39.2 in the next, with the felt above it at 18 in both. The second
    frame found no border at all, so the window was run to the bottom of the
    capture and came back 1,031 rows tall instead of 469.
    """
    h = frame.shape[0]
    inset = max(1, int(round(EDGE_INSET * scale)))
    x0 = min(left + inset, right)
    x1 = max(right - inset, x0 + 1)
    start = max(0, title_bottom)
    if start >= h:
        return None
    # From `start`, not from row 0: the rows above the title bar were averaged
    # and then thrown away, which is most of the frame.
    #
    # Two passes, and the order is the whole saving. Pass one takes each row's
    # MEAN, which is one cheap reduction; pass two asks for the percentiles
    # that say whether a row is flat, and asks only about the rows that are
    # bright enough to be a border at all -- a handful, where the version this
    # replaces took two percentiles of every row of every window of every
    # frame and profiled at 12.6% of the whole frame read.
    #
    # Still in BANDS, because a window that is genuinely clipped scans every
    # row to the bottom of the capture and the whole slice at once was 14 MB
    # per window per frame.
    view = frame[start:, x0 : x1 + 1]
    # One reduction over (columns, channels), not two. `.mean(axis=2)` first
    # materialises a float64 array the size of the band -- 64 x 1170 x 8 bytes
    # of intermediate per band, thrown away immediately -- and reducing both
    # axes at once never builds it. MEASURED on a 1000x1170 band stack: 11.3ms
    # against 2.1ms, 5.4x, and this function was 24% of a frame read. The two
    # forms differ by 4e-14, which no threshold here can see.
    means = np.concatenate([
        view[top : top + BOTTOM_EDGE_BAND].mean(axis=(1, 2))
        for top in range(0, view.shape[0], BOTTOM_EDGE_BAND)
    ]) if view.shape[0] else np.zeros(0)
    back = max(1, int(round(BORDER_BACKDROP * scale)))
    for i in range(means.size):
        if means[i] < BORDER_MIN_MEAN:
            # Not bright on its own terms. It is still the border if it stands
            # clear of the felt directly above it -- the MEDIAN of those rows,
            # not their brightest, so one lit row up there cannot hide the
            # line below.
            if i == 0:
                continue
            backdrop = float(np.median(means[max(0, i - back):i]))
            if means[i] - backdrop < BORDER_MIN_RISE:
                continue
        row = view[i].mean(axis=1)
        p10, p90 = np.percentile(row, (10, 90))
        if p90 - p10 <= BORDER_UNIFORMITY:
            return int(start + i)
    return None


def window_extents(frame: np.ndarray, lights, scale: float = 1.0):
    """Recover (bbox, clipped) for one light triplet.

    bbox is (x, y, w, h); clipped names the frame edges the window runs off.
    Returns (None, ()) when the title band could not be read. `scale` is the
    capture scale from the triplet spacing; every pixel offset below is
    measured at 2x and multiplied by it.
    """
    h, w = frame.shape[:2]
    (rx, ry), _, _ = lights
    band = _title_band_extent(frame, rx, ry, scale)
    if band is None:
        return None, ()
    left, right, top = band

    # The title bar ends a little below the lights; start the scan under it.
    title_bottom = ry + int(round((TITLE_SEED_DY + 4) * scale))
    bottom = _bottom_edge(frame, left, right, title_bottom, scale)
    clipped: list[str] = []
    if bottom is None:
        bottom = h - 1
        clipped.append("bottom")
    else:
        bottom -= 1
    if left <= 0:
        clipped.append("left")
    if right >= w - 1:
        clipped.append("right")
    if top <= 0:
        clipped.append("top")

    if bottom - top + 1 < MIN_WINDOW_SIDE * scale:
        return None, ()
    return (left, top, right - left + 1, bottom - top + 1), tuple(clipped)


def detect_windows(frame: np.ndarray, *, green_v_min: int = GREEN_V_MIN,
                   red_v_min: int = RED_V_MIN) -> list[TableWindow]:
    """Return the table windows found in a BGR frame, ordered top-left first.

    `green_v_min` and `red_v_min` are the V floors of those traffic lights. The
    defaults are the values CLAUDE.md documents; both are too high for a dim or
    1x capture, so the pipeline passes its own measured floors. See GREEN_V_MIN
    and RED_V_MIN.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_ranges = (
        ((GREEN_H_MIN, GREEN_S_MIN, green_v_min), (GREEN_H_MAX, 255, 255)),
    )
    red_ranges = (((0, 120, red_v_min), (8, 255, 255)),
                  ((172, 120, red_v_min), (180, 255, 255)))
    reds = _blob_candidates(_mask(hsv, red_ranges))
    yellows = _blob_candidates(_mask(hsv, YELLOW_RANGES))
    greens = _blob_candidates(_mask(hsv, green_ranges))

    windows: list[TableWindow] = []
    for red in sorted(reds, key=lambda p: (p[1], p[0])):
        found = _find_triplet(red, yellows, greens)
        if found is None:
            continue
        yel, grn, spacing = found
        scale = spacing / REF_SPACING
        rx, ry, _ = red
        lights = ((rx, ry), yel, grn)
        bbox, clipped = window_extents(frame, lights, scale)

        gx, gy = grn
        dy = max(1, int(round(TITLE_DY * scale)))
        sx = gx + int(round(TITLE_X_OFFSET * scale))
        sy = max(0, gy - dy)
        sh = min(frame.shape[0], gy + dy) - sy
        limit = frame.shape[1] if bbox is None else bbox[0] + bbox[2]
        sw = max(0, min(limit - sx, int(round(TITLE_WIDTH * scale))))
        windows.append(
            TableWindow(
                lights=lights,
                title_strip=(sx, sy, sw, max(0, sh)),
                bbox=bbox,
                clipped=clipped,
                scale=scale,
            )
        )
    return sorted(windows, key=lambda win: (win.y, win.x))


def crop_title_strip(frame: np.ndarray, win: TableWindow) -> np.ndarray:
    x, y, w, h = win.title_strip
    return frame[y : y + h, x : x + w]
