"""Shared OCR plumbing: prepare a crop, run tesseract, batch the calls.

Separated from seats.py because four modules need it -- seats, bets, frame and
occlusion -- and they were reaching across for private helpers. It is not a
pipeline stage like the modules CLAUDE.md lists; it is the machinery those
stages share.
"""

from __future__ import annotations

import collections
import hashlib
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESSERACT = "tesseract"

# --- The crop cache -----------------------------------------------------------
# Tesseract is ~90% of what reading a frame costs, and at 8 fps most of the
# screen does not change between frames: a seat's name never changes while they
# sit there, the title strip never changes at all, and a stack only moves when
# chips do. Measured over 40 consecutive frames of one recording, 75% of the
# 2907 crops handed to tesseract were BYTE-IDENTICAL to one already read, and
# 64% still were when the frames were taken a second apart (which is what one
# worker of eight sees).
#
# Same pixels and same psm give the same text -- checked over those 2188
# repeats, every one came back with the text already on file -- so remembering
# the answer is not an approximation of the read, it IS the read.
#
# Keyed on the crop's bytes rather than on where it came from, deliberately: a
# seat plate shifts a pixel when the window is dragged, and a key built from
# window and seat would then be wrong rather than merely cold.
_CACHE: collections.OrderedDict[tuple, str] = collections.OrderedDict()
# At ~500 distinct crops per 20 frames of a two-table recording this holds
# several minutes of footage; the values are short strings, so the whole thing
# is a few megabytes per worker.
_CACHE_MAX = 40000


def _key(image: np.ndarray, psm: str) -> tuple:
    buf = image if image.flags["C_CONTIGUOUS"] else np.ascontiguousarray(image)
    return (psm, image.shape, image.dtype.str,
            hashlib.blake2b(buf.tobytes(), digest_size=16).digest())


def _ocr(image: np.ndarray, psm: str = "7") -> str:
    return ocr_batch([image], psm)[0]


def ocr_batch(images: list[np.ndarray], psm: str = "7") -> list[str]:
    """OCR several crops in ONE tesseract call, skipping ones already read.

    Spawning tesseract per crop dominated the parse: a frame costs ~160 process
    spawns at about 50ms each, which is 83% of its runtime. Tesseract takes a
    file of image paths and separates each result with a form feed, so the same
    crops cost one spawn. Measured on 20 crops: 1.08s -> 0.09s, 12x, with
    byte-identical output.

    A call costs ~75ms before it has read anything and ~4ms per crop after, so
    both halves are worth attacking. The cache above removes crops; driving
    several FRAMES in lockstep (see frame.read_frames) removes calls.
    """
    if not images:
        return []
    keys = [_key(im, psm) for im in images]
    out: list[str | None] = [None] * len(images)
    fresh: dict[tuple, int] = {}
    for i, k in enumerate(keys):
        got = _CACHE.get(k)
        if got is not None:
            _CACHE.move_to_end(k)
            out[i] = got
        elif k not in fresh:
            fresh[k] = i
    if fresh:
        order = list(fresh)
        for k, text in zip(order, _run([images[fresh[k]] for k in order], psm)):
            _CACHE[k] = text
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
        for i, k in enumerate(keys):
            if out[i] is None:
                out[i] = _CACHE[k]
    return [t or "" for t in out]


def _run(images: list[np.ndarray], psm: str) -> list[str]:
    """One tesseract call over crops none of which has been read before."""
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
    for exactly those crops, in order. Several plans -- one per table window,
    and across several frames at once -- are advanced TOGETHER, so the crops
    every window needs at the same stage of the read go into the same tesseract
    call. Nothing about a plan knows which frame it came from, which is why
    frame.read_frames can mix them freely.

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
