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
from .windows import TableWindow, crop_title_strip

UPSCALE = 3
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


def preprocess(strip: np.ndarray) -> np.ndarray:
    """Grayscale -> 3x cubic upscale -> Otsu, per CLAUDE.md."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip
    up = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr(image: np.ndarray) -> str:
    """Run tesseract --psm 7 over a prepared image and return one line."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "strip.png"
        cv2.imwrite(str(path), image)
        proc = subprocess.run(
            ["tesseract", str(path), "stdout", "--psm", TESSERACT_PSM],
            capture_output=True,
            text=True,
            check=False,
        )
    return " ".join(proc.stdout.split())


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
    text = ocr(preprocess(strip))
    return TitleRead(text=text, table_id=parse_title(text))
