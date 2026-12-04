"""Why a region could not be read.

An unreadable field and an absent one mean different things, and so do the
reasons a field was unreadable: a badge painted over a name costs the name but
tells you the action, while a chip animation sweeping across the plate costs
the name and tells you nothing. Recording the cause is what lets a hand be
reclassified later instead of being thrown away now (CLAUDE.md).

The causes here are the ones the evidence crops actually showed, not a guessed
catalogue. Both are warm, saturated pixels over a seat plate, which clean
plates simply do not have:

    clean name plates   gold 0.0-0.1% of the box
    occluded crops      gold 1.0-6.1%

They are told apart the same way the rest of this codebase tells anything
apart -- by asking whether the pixels read as something known. Gold that OCRs
to an action word is GG painting the action over the seat; gold that does not
is the chip animation passing over it.

Not catalogued here, because nothing was measured for them: dialogs, emoji
stickers, and one window raised over another. They fall through as "unknown",
which is an honest answer and still better than silence.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import _ocr
from .seats import _mask_any, parse_action

# Warm and saturated. Both the badge text and the chip animation live here;
# the seat's own white/grey name text does not.
GOLD = (((14, 110, 120), (34, 255, 255)),)
# Measured gap: clean plates top out at 0.1% and the lightest occluded crop
# sits at 1.0%. Halfway between, in fractions.
GOLD_MIN_FRAC = 0.005

BADGE_OVER_NAME = "badge over name"
ANIMATION = "chip animation over plate"
WINDOW_OVERLAP = "window clipped by screen edge"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Cause:
    cause: str
    detail: str = ""
    # What the overlay turned out to say, when it said anything. A badge over
    # the name still yields the action even though it costs the name.
    action: str | None = None


def gold_fraction(crop: np.ndarray) -> float:
    """Fraction of a crop that is warm, saturated overlay colour."""
    if crop is None or crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(_mask_any(hsv, GOLD).mean() / 255.0)


def classify(crop: np.ndarray) -> Cause | None:
    """Why this region could not be read. None means nothing was in the way."""
    frac = gold_fraction(crop)
    if frac < GOLD_MIN_FRAC:
        return None
    text, action = _read_overlay(crop)
    if action:
        return Cause(BADGE_OVER_NAME, f"{frac:.1%} overlay, reads {text!r}", action)
    return Cause(ANIMATION, f"{frac:.1%} overlay")


def _read_overlay(crop: np.ndarray) -> tuple[str, str | None]:
    """OCR only the overlay-coloured pixels, so the seat's own text cannot
    leak in and be mistaken for the badge."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = _mask_any(hsv, GOLD)
    ink = cv2.bitwise_not(mask)
    ink = cv2.resize(ink, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    ink = cv2.copyMakeBorder(ink, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    text = _ocr(ink, psm="7")
    return text, parse_action(text)
