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

These labels are white against felt at V~31-41, while seat stack text is cyan.
On a 2x capture the stroke is wide enough that colour alone separates the two;
on a 1x capture it is not, and the mask that assumed it did read one label in
965 windows. The mask is therefore loose and the separation is positional --
a box overlapping a cyan stack line is never a bet. The same "N BB" grammar
that validates a stack line validates these.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import _prep, drive
from .seats import parse_stack, stack_candidates

# The mask that finds a chip label: bright and unsaturated.
#
# It was S <= 60 and V >= 190, from one 2x frame where "label glyphs peak at
# V 251-253 with S 0". That is true of the middle of a stroke on a 2x capture
# and of almost nothing else. On a 1x recording the same text is drawn half as
# tall, so nearly every pixel of it is a blend of white and the green felt
# behind it -- dimmer and saturated. Measured over 965 windows of one 1x
# recording, the old gate read ONE chip label in all of them and never once
# read the pot pile; the whole committed-chips channel was dark on that
# footage, which is why `SeatCommitment.chips` could corroborate nothing
# (docs/stats.md 43.3).
#
# Widened to V >= 150, S <= 130 the same 965 windows give up 1,296 labels.
# What that costs, and why the veto below is not optional: at V >= 170 no
# label is ever a seat's own cyan stack line, and at V >= 150 a further 724
# of them are -- the blend at the edge of cyan text clears a saturation gate
# this loose. That is "a bet read as a stack" exactly, and it is cheap to
# refuse: the cyan lines have already been found by the pixels.
BET_S_MAX = 130
BET_V_MIN = 150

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


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def label_boxes(win: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Candidate text lines on the felt, before any are read.

    A seat's stack line is excluded by where it is rather than by its colour.
    Cyan text blends at its edges too, so a mask loose enough to catch a chip
    label on a 1x capture also catches the rim of a stack, and a stack read as
    a bet is money counted twice -- it is the shape `assign_bets` cannot tell
    from a real bet, since it sits on that seat's own ray. `stack_candidates`
    already boxes every cyan line in the window from the pixels, so the two
    channels are separated there and not by a threshold neither can hold.
    """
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
        out.append((int(x), int(y), int(w), int(h)))
    cyan = stack_candidates(win)
    return [b for b in out if not any(_overlap(b, c) for c in cyan)]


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
