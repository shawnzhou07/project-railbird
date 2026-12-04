"""Find the occupied seats in a table window and read name, stack and state.

Everything here is expressed as a FRACTION of the window box, never in absolute
pixels: window size varies with how many tables are tiled (CLAUDE.md), so
windows.py recovers the extents and this module scales to them.

Anchor: the stack line. CLAUDE.md flagged the seat-stack colour as unverified,
and warned that an earlier probe read it as near-grey. Re-measured here on four
known-good crops, the stack text is genuinely cyan and very tightly so:

    H 98-101 (p10/p90 within 3 units), S 130-155, V 112-197

so a narrow hue window finds every occupied seat. Card backs leak into that
mask, which is why a candidate is only accepted once OCR reads it as a number
followed by BB -- the "BB suffix" anchor CLAUDE.md recommends. That makes the
detector self-validating rather than dependent on a tuned size filter.

The hero is free: GG renders the hero's own name in orange and everyone else's
in white, so hero_seat needs no extra work.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .windows import TableWindow

# --- Stack text colour, measured (see module docstring) ---------------------
CYAN_LO = (95, 90, 70)
CYAN_HI = (105, 255, 255)

# --- Candidate geometry, as a fraction of the window box --------------------
# Deliberately generous: OCR decides what is really a stack, not these.
STACK_W_MIN, STACK_W_MAX = 0.025, 0.170
STACK_H_MIN, STACK_H_MAX = 0.010, 0.040
CLOSE_W = 0.012          # horizontal close, to join glyphs into one line

# --- Name line, relative to the stack line ----------------------------------
NAME_TOP = 1.75          # multiples of stack height, above the stack top
NAME_BOTTOM = 0.10
NAME_HALF_W = 0.090      # fraction of window width, each side of centre

# --- Hero name colour (orange) ----------------------------------------------
# Detection: a tight core-orange range, enough to tell hero from opponent.
HERO_LO = (8, 120, 120)
HERO_HI = (20, 255, 255)
HERO_MIN_FRAC = 0.02     # fraction of name-box pixels that must be orange
# Ink: the same hue but far looser S and V. The hero name measures H 11-12 with
# S down to 9 and V down to 52 at the antialiased glyph edges, so the detection
# range keeps only the core of each stroke and OCR loses characters.
HERO_INK_LO = (6, 60, 45)
HERO_INK_HI = (18, 255, 255)

# --- Name ink -----------------------------------------------------------------
# Opponent names render fully desaturated (measured S p90 = 0-4), while the
# country flag and the seat-number badge beside them are saturated. Masking on
# desaturation therefore trims the plate chrome that a plain crop picks up
# ("| Lady1103 +]" -> "Lady1103"). The hero's name is orange, so the hero gets
# the orange mask instead.
NAME_V_MIN = 90
NAME_S_MAX = 40
GLYPH_H_MIN, GLYPH_H_MAX = 0.35, 1.8   # multiples of stack height

STACK_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*[B8б6][B8б6]\s*$", re.I)


@dataclass
class SeatRead:
    """One occupied seat, as read from a single frame.

    Every field that came from pixels is allowed to be None rather than a
    guess. `anchor` is the stack line's centre as a fraction of the window, and
    is what tracker.py should use to keep a seat identity stable across frames.
    """

    anchor: tuple[float, float]
    stack: float | None
    stack_text: str
    name: str | None
    name_text: str
    is_hero: bool
    stack_box: tuple[int, int, int, int]   # absolute, in frame coordinates
    name_box: tuple[int, int, int, int]

    @property
    def ok(self) -> bool:
        return self.stack is not None


def _ocr(image: np.ndarray, psm: str = "7") -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "crop.png"
        cv2.imwrite(str(path), image)
        proc = subprocess.run(
            ["tesseract", str(path), "stdout", "--psm", psm],
            capture_output=True, text=True, check=False,
        )
    return " ".join(proc.stdout.split())


def _prep(crop: np.ndarray, up: int = 4) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    big = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def parse_stack(text: str) -> float | None:
    """Read "203.6 BB" as 203.6. Tolerates tesseract's B/8/6 confusion."""
    m = STACK_RE.match(text)
    if m is None:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except ValueError:
        return None


def stack_candidates(win: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes of cyan text lines in a window image, in window coordinates."""
    h, w = win.shape[:2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(CYAN_LO, np.uint8), np.array(CYAN_HI, np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(CLOSE_W * w)), 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        bx, by, bw, bh = (int(stats[i, j]) for j in range(4))
        if not (STACK_W_MIN * w <= bw <= STACK_W_MAX * w):
            continue
        if not (STACK_H_MIN * h <= bh <= STACK_H_MAX * h):
            continue
        out.append((bx, by, bw, bh))
    return out


def _name_ink(crop: np.ndarray, stack_h: int, hero: bool) -> np.ndarray | None:
    """Isolate just the name glyphs inside a generous name crop.

    Returns white-on-black ink, or None when the crop holds no name-shaped ink.
    Components are used only to LOCATE the name box; the OCR then runs on the
    unfiltered mask inside that box, so thin glyphs an underscore or a comma
    that the size filter would drop are still read.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if hero:
        mask = cv2.inRange(hsv, np.array(HERO_INK_LO, np.uint8), np.array(HERO_INK_HI, np.uint8))
    else:
        mask = cv2.inRange(hsv, np.array((0, 0, NAME_V_MIN), np.uint8),
                           np.array((180, NAME_S_MAX, 255), np.uint8))
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    located = np.zeros_like(mask)
    for i in range(1, n):
        bh, bw = stats[i, 3], stats[i, 2]
        if GLYPH_H_MIN * stack_h <= bh <= GLYPH_H_MAX * stack_h and bw <= 0.5 * w:
            located[labels == i] = 255
    if not located.any():
        return None

    # Bridge the gaps between letters, then take the run of columns that holds
    # the centre of the plate. The seat badge and flag sit past a wider gap.
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.9 * stack_h)), 1))
    cols = cv2.dilate(located, k).sum(axis=0) > 0
    centre = w // 2
    if not cols[centre]:
        lit = np.flatnonzero(cols)
        if not len(lit):
            return None
        centre = int(lit[np.argmin(np.abs(lit - w // 2))])
    left = right = centre
    while left > 0 and cols[left - 1]:
        left -= 1
    while right < w - 1 and cols[right + 1]:
        right += 1
    rows = np.flatnonzero(located[:, left : right + 1].sum(axis=1) > 0)
    if not len(rows):
        return None
    pad = 2
    return mask[max(0, rows.min() - pad) : rows.max() + 1 + pad,
                max(0, left - pad) : right + 1 + pad]


def read_seats(frame: np.ndarray, window: TableWindow) -> list[SeatRead]:
    """Read every occupied seat in one window. Returns only validated seats."""
    if window.bbox is None:
        return []
    wx, wy, ww, wh = window.bbox
    win = frame[wy : wy + wh, wx : wx + ww]
    seats: list[SeatRead] = []

    for bx, by, bw, bh in stack_candidates(win):
        pad = max(2, int(0.1 * bh))
        sc = win[max(0, by - pad) : by + bh + pad, max(0, bx - pad) : bx + bw + pad]
        if sc.size == 0:
            continue
        stack_text = _ocr(_prep(sc))
        stack = parse_stack(stack_text)
        if stack is None:
            continue   # not a stack line: card back, chip label, UI furniture

        cx = bx + bw / 2
        ny0 = max(0, int(by - NAME_TOP * bh))
        ny1 = max(ny0 + 1, int(by - NAME_BOTTOM * bh))
        nx0 = max(0, int(cx - NAME_HALF_W * ww))
        nx1 = min(ww, int(cx + NAME_HALF_W * ww))
        nc = win[ny0:ny1, nx0:nx1]

        is_hero = False
        if nc.size:
            hsv = cv2.cvtColor(nc, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, np.array(HERO_LO, np.uint8), np.array(HERO_HI, np.uint8))
            is_hero = bool(orange.mean() / 255.0 >= HERO_MIN_FRAC)

        name_text = ""
        if nc.size:
            ink = _name_ink(nc, bh, is_hero)
            if ink is not None and ink.size:
                big = cv2.resize(255 - ink, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                name_text = _ocr(big)
        name = name_text.strip() or None

        seats.append(
            SeatRead(
                anchor=(round(cx / ww, 4), round((by + bh / 2) / wh, 4)),
                stack=stack,
                stack_text=stack_text,
                name=name,
                name_text=name_text,
                is_hero=is_hero,
                stack_box=(wx + bx, wy + by, bw, bh),
                name_box=(wx + nx0, wy + ny0, nx1 - nx0, ny1 - ny0),
            )
        )
    return sorted(seats, key=lambda s: (s.anchor[1], s.anchor[0]))
