"""Shared OCR plumbing: prepare a crop, run tesseract, batch the calls.

Separated from seats.py because four modules need it -- seats, bets, frame and
occlusion -- and they were reaching across for private helpers. It is not a
pipeline stage like the modules CLAUDE.md lists; it is the machinery those
stages share.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESSERACT = "tesseract"


def _ocr(image: np.ndarray, psm: str = "7") -> str:
    return ocr_batch([image], psm)[0]


def ocr_batch(images: list[np.ndarray], psm: str = "7") -> list[str]:
    """OCR several crops in ONE tesseract call.

    Spawning tesseract per crop dominated the parse: a frame costs ~160 process
    spawns at about 50ms each, which is 83% of its runtime. Tesseract takes a
    file of image paths and separates each result with a form feed, so the same
    crops cost one spawn. Measured on 20 crops: 1.08s -> 0.09s, 12x, with
    byte-identical output.
    """
    if not images:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        paths = []
        for i, image in enumerate(images):
            path = d / f"c{i:04d}.png"
            cv2.imwrite(str(path), image)
            paths.append(str(path))
        listing = d / "list.txt"
        listing.write_text("\n".join(paths), encoding="utf-8")
        proc = subprocess.run(
            ["tesseract", str(listing), "stdout", "--psm", psm],
            capture_output=True, text=True, check=False,
        )
    pages = proc.stdout.split("\f")
    out = [" ".join(page.split()) for page in pages[:len(images)]]
    out += [""] * (len(images) - len(out))
    return out


def _prep(crop: np.ndarray, up: int = 4) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    big = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
