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


def drive(plans: list) -> list:
    """Run several OCR-staged plans in lockstep: one call per stage per psm.

    A plan is a generator that yields `(crops, psm)` and is sent back the texts
    for exactly those crops, in order. Several plans -- one per table window --
    are advanced TOGETHER, so the crops every window needs at the same stage of
    the read go into the same tesseract call.

    This is what ocr_batch cannot do on its own. Batching already collapsed the
    crops within one window and one stage, but a frame holds four windows and a
    seat read has three dependent stages, so a frame still paid 8 of its 21
    spawns to seats. Driven in lockstep that is 3, with the crops unchanged and
    the same texts handed back.

    Stages within a plan still cost a round each, and must: a later stage's
    crops are chosen from the earlier stage's text -- which cyan lines were
    really stacks decides where to look for names -- so they cannot be known in
    advance.
    """
    live = list(enumerate(plans))
    out: dict[int, object] = {}
    sends: dict[int, list[str] | None] = {i: None for i, _ in live}
    while live:
        asks: dict[int, tuple[list, str]] = {}
        still = []
        for i, plan in live:
            try:
                crops, psm = plan.send(sends[i])
            except StopIteration as stop:
                out[i] = stop.value
                continue
            asks[i] = (list(crops), psm)
            still.append((i, plan))
        live = still
        by_psm: dict[str, list[int]] = {}
        for i in asks:
            by_psm.setdefault(asks[i][1], []).append(i)
        for psm, ids in by_psm.items():
            batch: list[np.ndarray] = []
            spans = {}
            for i in ids:
                crops = asks[i][0]
                spans[i] = (len(batch), len(batch) + len(crops))
                batch.extend(crops)
            texts = ocr_batch(batch, psm)
            for i in ids:
                lo, hi = spans[i]
                sends[i] = texts[lo:hi]
    return [out[i] for i in sorted(out)]


def _prep(crop: np.ndarray, up: int = 4) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    big = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
