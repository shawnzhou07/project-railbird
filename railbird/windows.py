"""Locate GGPoker table windows in a macOS screen-capture frame.

A window is found by its macOS traffic-light buttons: a red, yellow and green
disc at the same y, evenly spaced. Parameters are the verified ones from
CLAUDE.md -- do not retune without re-verifying on real frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# HSV ranges for the three traffic lights (OpenCV H is 0-180).
RED_RANGES = (((0, 120, 120), (8, 255, 255)), ((172, 120, 120), (180, 255, 255)))
YELLOW_RANGES = (((18, 120, 120), (32, 255, 255)),)
GREEN_RANGES = (((40, 100, 100), (85, 255, 255)),)

# Blob filters.
AREA_MIN, AREA_MAX = 120, 900
ASPECT_MIN, ASPECT_MAX = 0.65, 1.5
WIDTH_MIN, WIDTH_MAX = 9, 36

# Triplet geometry.
Y_TOLERANCE = 6
SPACING = 40.0
SPACING_TOLERANCE = 10.0

# Title strip, measured from the green light.
TITLE_DY = 18
TITLE_X_OFFSET = 30
TITLE_WIDTH = 1000


@dataclass
class TableWindow:
    """One detected table window.

    `lights` holds the (x, y) centre of the red, yellow and green button.
    `title_strip` is the (x, y, w, h) crop that title.py reads.

    There is deliberately no full window bbox: nothing in CLAUDE.md establishes
    how to recover the window's extents, and the traffic lights only pin its
    top-left corner. Extents need their own verified step.
    """

    lights: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    title_strip: tuple[int, int, int, int]
    title: str | None = None

    @property
    def y(self) -> int:
        return self.lights[0][1]

    @property
    def x(self) -> int:
        return self.lights[0][0]


def _mask(hsv: np.ndarray, ranges) -> np.ndarray:
    out = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        out |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return out


def _blob_centres(mask: np.ndarray) -> list[tuple[int, int]]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    centres = []
    for i in range(1, n):
        w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if not (AREA_MIN <= area <= AREA_MAX):
            continue
        if not (WIDTH_MIN <= w <= WIDTH_MAX):
            continue
        if h == 0 or not (ASPECT_MIN <= w / h <= ASPECT_MAX):
            continue
        cx, cy = centroids[i]
        centres.append((int(round(cx)), int(round(cy))))
    return centres


def detect_windows(frame: np.ndarray) -> list[TableWindow]:
    """Return the table windows found in a BGR frame, ordered top-left first."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    reds = _blob_centres(_mask(hsv, RED_RANGES))
    yellows = _blob_centres(_mask(hsv, YELLOW_RANGES))
    greens = _blob_centres(_mask(hsv, GREEN_RANGES))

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
        gx, gy = grn
        sx = gx + TITLE_X_OFFSET
        sy = max(0, gy - TITLE_DY)
        h = min(frame.shape[0], gy + TITLE_DY) - sy
        w = min(frame.shape[1] - sx, TITLE_WIDTH)
        windows.append(
            TableWindow(lights=((rx, ry), yel, grn), title_strip=(sx, sy, max(0, w), max(0, h)))
        )
    return sorted(windows, key=lambda win: (win.y, win.x))


def _nearest(points, want_x: float, want_y: int):
    best, best_d = None, None
    for px, py in points:
        if abs(py - want_y) > Y_TOLERANCE:
            continue
        d = abs(px - want_x)
        if best_d is None or d < best_d:
            best, best_d = (px, py), d
    return best


def crop_title_strip(frame: np.ndarray, win: TableWindow) -> np.ndarray:
    x, y, w, h = win.title_strip
    return frame[y : y + h, x : x + w]
