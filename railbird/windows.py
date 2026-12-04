"""Locate GGPoker table windows in a macOS screen-capture frame.

A window is found by its macOS traffic-light buttons: a red, yellow and green
disc at the same y, evenly spaced ~40px. The colour and blob parameters are the
ones recorded in CLAUDE.md and are deliberately not retuned here.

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
RED_RANGES = (((0, 120, 120), (8, 255, 255)), ((172, 120, 120), (180, 255, 255)))
YELLOW_RANGES = (((18, 120, 120), (32, 255, 255)),)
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
EDGE_INSET = 10          # ignore the window's own side chrome when row-scanning
MIN_WINDOW_SIDE = 120    # below this an "extent" is a misread, not a window


@dataclass
class TableWindow:
    """One detected table window.

    `lights` holds the (x, y) centre of the red, yellow and green button.
    `bbox` is (x, y, w, h) of the whole window, or None if extents could not be
    recovered. `clipped` names the frame edges the window runs off, so a caller
    can tell a measured extent from a truncated one.
    `title_strip` is the (x, y, w, h) crop that title.py reads.
    """

    lights: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    title_strip: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int] | None = None
    clipped: tuple[str, ...] = ()
    title: str | None = None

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


def _blob_centres(mask: np.ndarray) -> list[tuple[int, int]]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    centres = []
    for i in range(1, n):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if not (AREA_MIN <= area <= AREA_MAX):
            continue
        if not (WIDTH_MIN <= w <= WIDTH_MAX):
            continue
        if h == 0 or not (ASPECT_MIN <= w / h <= ASPECT_MAX):
            continue
        cx, cy = centroids[i]
        centres.append((int(round(cx)), int(round(cy))))
    return centres


def _nearest(points, want_x: float, want_y: int):
    best, best_d = None, None
    for px, py in points:
        if abs(py - want_y) > Y_TOLERANCE:
            continue
        d = abs(px - want_x)
        if best_d is None or d < best_d:
            best, best_d = (px, py), d
    return best


def _title_band_extent(frame: np.ndarray, rx: int, ry: int):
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
    seed_y = ry - TITLE_SEED_DY
    if seed_y < 0 or not (0 <= rx < w):
        return None
    ref = frame[seed_y, rx].astype(int)

    lefts, rights = [], []
    for y in range(max(0, seed_y - TITLE_ROW_SPAN),
                   min(h, seed_y + TITLE_ROW_SPAN + 1)):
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

    if right - left + 1 < MIN_WINDOW_SIDE:
        return None
    return left, right, top


def _bottom_edge(frame: np.ndarray, left: int, right: int, title_bottom: int):
    """First border row below the title bar, or None if the window is clipped."""
    h = frame.shape[0]
    x0 = min(left + EDGE_INSET, right)
    x1 = max(right - EDGE_INSET, x0 + 1)
    band = frame[:, x0 : x1 + 1].mean(axis=2)
    for y in range(title_bottom, h):
        row = band[y]
        p10, p90 = np.percentile(row, 10), np.percentile(row, 90)
        if (p90 - p10) <= BORDER_UNIFORMITY and row.mean() >= BORDER_MIN_MEAN:
            return y
    return None


def window_extents(frame: np.ndarray, lights):
    """Recover (bbox, clipped) for one light triplet.

    bbox is (x, y, w, h); clipped names the frame edges the window runs off.
    Returns (None, ()) when the title band could not be read.
    """
    h, w = frame.shape[:2]
    (rx, ry), _, _ = lights
    band = _title_band_extent(frame, rx, ry)
    if band is None:
        return None, ()
    left, right, top = band

    # The title bar ends a little below the lights; start the scan under it.
    title_bottom = ry + TITLE_SEED_DY + 4
    bottom = _bottom_edge(frame, left, right, title_bottom)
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

    if bottom - top + 1 < MIN_WINDOW_SIDE:
        return None, ()
    return (left, top, right - left + 1, bottom - top + 1), tuple(clipped)


def detect_windows(frame: np.ndarray, *, green_v_min: int = GREEN_V_MIN) -> list[TableWindow]:
    """Return the table windows found in a BGR frame, ordered top-left first.

    `green_v_min` is the V floor of the green traffic light. The default is the
    value CLAUDE.md documents; see GREEN_V_MIN.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_ranges = (
        ((GREEN_H_MIN, GREEN_S_MIN, green_v_min), (GREEN_H_MAX, 255, 255)),
    )
    reds = _blob_centres(_mask(hsv, RED_RANGES))
    yellows = _blob_centres(_mask(hsv, YELLOW_RANGES))
    greens = _blob_centres(_mask(hsv, green_ranges))

    windows: list[TableWindow] = []
    for rx, ry in sorted(reds, key=lambda p: (p[1], p[0])):
        yel = _nearest(yellows, rx + SPACING, ry)
        grn = _nearest(greens, rx + 2 * SPACING, ry)
        if yel is None or grn is None:
            continue
        if abs(yel[0] - rx - SPACING) > SPACING_TOLERANCE:
            continue
        if abs(grn[0] - yel[0] - SPACING) > SPACING_TOLERANCE:
            continue
        lights = ((rx, ry), yel, grn)
        bbox, clipped = window_extents(frame, lights)

        gx, gy = grn
        sx = gx + TITLE_X_OFFSET
        sy = max(0, gy - TITLE_DY)
        sh = min(frame.shape[0], gy + TITLE_DY) - sy
        limit = frame.shape[1] if bbox is None else bbox[0] + bbox[2]
        sw = max(0, min(limit - sx, TITLE_WIDTH))
        windows.append(
            TableWindow(
                lights=lights,
                title_strip=(sx, sy, sw, max(0, sh)),
                bbox=bbox,
                clipped=clipped,
            )
        )
    return sorted(windows, key=lambda win: (win.y, win.x))


def crop_title_strip(frame: np.ndarray, win: TableWindow) -> np.ndarray:
    x, y, w, h = win.title_strip
    return frame[y : y + h, x : x + w]
