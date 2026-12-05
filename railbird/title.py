"""Read a table window's title bar and parse it into a TableId.

The strip and the preprocessing are the recipe CLAUDE.md records:

    strip  = y +/- 18 from the light centres, x from green_x + 30, width ~1000
    prep   = grayscale -> 3x cubic upscale -> Otsu -> tesseract --psm 7
    format = "NLHA Purple 17 - $0.25 / $0.50 ($0.10) [9]"

The toolbar icons to the right of the title OCR as garbage ("CO, SF", "ss ££"),
so the parse anchors on the "[N]" and ignores everything after it.

table_no stays a string. The UI zero-pads it ("NLHA Purple 08") and int() would
make 08 and 8 different tables.

The ante is optional: a table without one has no "($0.10)" group.

Measured caveat on "[N]": CLAUDE.md reads it as max_seats, but it is not
constant for a table. Purple 27 reads [8] and [7] minutes apart in the same
recording, so it tracks players currently seated. It is parsed and returned, but
keying table identity on it would split one table into several.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .model import TableId
from .ocr import ocr_batch
from .windows import TableWindow, crop_title_strip

UPSCALE = 3
# UPSCALE is measured on 2x footage, so it is a multiple of THAT glyph height,
# not an absolute. A 1x capture draws the same title half as tall, and 3x
# leaves it too small to read reliably: measured over 320 title strips from a
# 1440x1050 recording, 78.1% parsed at 3x against 100% at 2x. The failures
# were a single character -- "[9}" for "[9]" -- but a title that does not
# parse has no TableId, which ends the table session and splits the hand, so
# one bad bracket fragmented Purple 10 into 33 sessions.
#
# Dividing by the window's scale keeps the glyph height tesseract sees
# constant: 3x at 2x footage, unchanged, and 6x at 1x, which reads 320/320.
# Clamped because more is not better -- the same sweep gives 100% at 6x and 8x
# but collapses to 37.8% at 10x, where cubic upscaling smooths the strokes
# away.
UPSCALE_MAX = 8
TESSERACT_PSM = "7"

TITLE_RE = re.compile(
    r"(?P<game>[A-Za-z][A-Za-z0-9]*)\s+"
    r"(?P<pool>[A-Za-z][A-Za-z0-9]*)\s+"
    r"(?P<table_no>\d+)\s*[-–—]\s*"
    r"\$\s*(?P<sb>\d+(?:\.\d+)?)\s*/\s*"
    r"\$\s*(?P<bb>\d+(?:\.\d+)?)"
    r"(?:\s*\(\s*\$\s*(?P<ante>\d+(?:\.\d+)?)\s*\))?"
    # The closing bracket is optional on purpose. It is present in the image
    # but tesseract drops it in 50/240 reads here, because the toolbar icon
    # that follows runs into it. Requiring it costs 20.8% of titles for a
    # character that carries no information: 79.2% parsed strict, 100%
    # with it optional, and the digits agree with the pixels in every case.
    r"\s*\[\s*(?P<seats>\d+)\s*(?:\]|\s|$)"
)


@dataclass
class TitleRead:
    """What the title bar gave up, raw text included so a miss is auditable."""

    text: str
    table_id: TableId | None

    @property
    def ok(self) -> bool:
        return self.table_id is not None


def upscale_for(scale: float) -> int:
    """The cubic upscale that puts a title at the height UPSCALE assumes.

    `scale` is the capture scale of the window the strip came from, 1.0 being
    the 2x footage UPSCALE was measured on. See UPSCALE_MAX.
    """
    if not scale or scale <= 0:
        return UPSCALE
    return max(UPSCALE, min(UPSCALE_MAX, round(UPSCALE / scale)))


def preprocess(strip: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Grayscale -> scale-corrected cubic upscale -> Otsu, per CLAUDE.md."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
    up_by = upscale_for(scale)
    up = cv2.resize(gray, None, fx=up_by, fy=up_by, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr(image: np.ndarray) -> str:
    """Run tesseract --psm 7 over a prepared image and return one line."""
    return ocr_batch([image], TESSERACT_PSM)[0]


def read_titles(frame: np.ndarray, wins) -> list[TitleRead]:
    """Read every window's title bar in ONE tesseract call.

    A frame holds up to four windows and each paid its own spawn, which was 4
    of the frame's 21 and 16% of its time for work that batches perfectly --
    see ocr.ocr_batch.

    Caching the text per strip was tried and dropped. Keyed on a digest of the
    prepared image it is exact and cannot go stale, but it does not hit: the
    strip is not pixel-stable second to second, so 20 of 80 reads hit on
    consecutive frames and 3 of 80 on sparsely sampled ones, worth under 1% of
    frame time once the reads are batched. Not worth the machinery.
    """
    prepared: list[np.ndarray | None] = []
    for win in wins:
        strip = crop_title_strip(frame, win)
        prepared.append(None if strip.size == 0
                        else preprocess(strip, getattr(win, "scale", 1.0)))

    todo = [i for i, p in enumerate(prepared) if p is not None]
    texts: list[str] = [""] * len(prepared)
    for i, text in zip(todo, ocr_batch([prepared[i] for i in todo],
                                       TESSERACT_PSM)):
        texts[i] = text
    return [TitleRead(text=t, table_id=parse_title(t) if t else None)
            for t in texts]


def parse_title(text: str) -> TableId | None:
    """Parse a title string into a TableId, or None if it does not match.

    Anything after the "[N]" is toolbar garbage and is ignored by construction.
    """
    m = TITLE_RE.search(text)
    if m is None:
        return None
    ante = m.group("ante")
    return TableId(
        game=m.group("game"),
        pool=m.group("pool"),
        table_no=m.group("table_no"),
        sb=float(m.group("sb")),
        bb=float(m.group("bb")),
        ante=float(ante) if ante is not None else None,
        bracket_n=int(m.group("seats")),
    )


def read_title(frame: np.ndarray, win: TableWindow) -> TitleRead:
    """Read one window's title bar. Never raises on an unreadable strip."""
    strip = crop_title_strip(frame, win)
    if strip.size == 0:
        return TitleRead(text="", table_id=None)
    text = ocr(preprocess(strip, getattr(win, "scale", 1.0)))
    return TitleRead(text=text, table_id=parse_title(text))
