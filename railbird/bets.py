"""Read the chip amounts sitting on the felt: committed bets and the pot pile.

Why this exists rather than reading the action label. GG paints a coloured pill
over a seat ("Fold" red, "Raise"/"Bet" cyan, the rest amber) for about a second
after the action. At 1fps sampling that pill is caught in only 22 of 60 frames
across four tables -- it is a transient, and no threshold recovers a label that
was not on screen when the frame was taken.

The chips themselves are not transient. What a player has pushed out stays on
the felt until the street is collected, so the bet SIZE is readable from any
frame in that street, and a seat's committed amount rising between two frames
is itself evidence that they acted.

Measured on a real frame: these labels are pure white (S=0, V>250) against felt
at V~31-41, while seat stack text is cyan (S~167). A bright, unsaturated mask
therefore separates bet labels from stack text with no overlap, and the same
"N BB" grammar that validates a stack line validates these.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import _prep, drive
from .seats import parse_stack

# Measured: label glyphs peak at V 251-253 with S 0; felt sits at V 31-41 and
# stack text at S~167. The gate is wide enough to survive antialiasing and
# still exclude both.
BET_S_MAX = 60
BET_V_MIN = 190

# Glyphs are joined into a line before they are boxed, because "0.5 BB" is six
# separate components. The kernel is a fraction of window width so it survives
# retiling -- window size varies with how many tables are on screen.
JOIN_W = 0.012
LABEL_H_MIN, LABEL_H_MAX = 0.009, 0.034     # fraction of window height
LABEL_W_MIN, LABEL_W_MAX = 0.015, 0.120     # fraction of window width

# The felt only. Outside this the mask would pick up the title bar, the toolbar
# icons and the leaderboard banner, none of which can be a bet.
FELT = (0.03, 0.10, 0.97, 0.97)             # x0, y0, x1, y1 as fractions


@dataclass
class ChipLabel:
    """One "N BB" label read off the felt, with where it sat."""
    anchor: tuple[float, float]     # centre, as a fraction of the window
    amount: float
    text: str


def _mask(win: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array((0, 0, BET_V_MIN), np.uint8),
                       np.array((180, BET_S_MAX, 255), np.uint8))


def label_boxes(win: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Candidate text lines on the felt, before any are read."""
    wh, ww = win.shape[:2]
    mask = _mask(win)
    # Blank everything outside the felt rather than cropping, so the boxes that
    # come back are already in window coordinates.
    keep = np.zeros_like(mask)
    x0, y0, x1, y1 = FELT
    keep[int(y0 * wh):int(y1 * wh), int(x0 * ww):int(x1 * ww)] = 255
    mask &= keep

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(JOIN_W * ww)), 1))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    out = []
    for i in range(1, n):
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not (LABEL_H_MIN * wh <= h <= LABEL_H_MAX * wh):
            continue
        if not (LABEL_W_MIN * ww <= w <= LABEL_W_MAX * ww):
            continue
        out.append((x, y, w, h))
    return out


def read_labels(win: np.ndarray) -> list[ChipLabel]:
    """Every "N BB" chip label on the felt of one window."""
    return drive([plan_labels(win)])[0]


def plan_labels(win: np.ndarray):
    """The chip-label read as an OCR plan -- see ocr.drive. -> list[ChipLabel].

    One stage, so one round: every window's chip labels in a frame go into the
    same tesseract call as each other and as the frame's other one-stage reads.

    Self-validating, like every other reader here: a bright blob is only a chip
    label once OCR reads an amount out of it. Player names, the leaderboard
    banner and the "Total Prize" panel are all bright text too, and all of them
    fail the "N BB" grammar.
    """
    wh, ww = win.shape[:2]
    boxes = label_boxes(win)
    crops = []
    for x, y, w, h in boxes:
        pad = max(2, int(0.25 * h))
        crop = win[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        crops.append(_prep(crop) if crop.size else np.zeros((4, 4), np.uint8))

    out: list[ChipLabel] = []
    for (x, y, w, h), text in zip(boxes, (yield crops, "7")):
        amount = parse_stack(text)
        if amount is None:
            continue
        out.append(ChipLabel(
            anchor=(round((x + w / 2) / ww, 4), round((y + h / 2) / wh, 4)),
            amount=amount,
            text=text,
        ))
    return out
