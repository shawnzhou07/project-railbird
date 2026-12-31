"""Read card faces from a table window: suit from colour, rank by template.

CLAUDE.md's recipe, unchanged: GG uses a 4-colour deck, so the suit comes from
hue and the rank from a template match on the glyph. No OCR touches a card.

Measured on this corpus, the whole card face is tinted by suit, which makes the
suit read trivial. Background hue of 919 harvested card faces:

    diamonds  H 105, S 255     clubs   H 60, S 255
    hearts    H 170-180 / 0-8  spades  desaturated and dark (S<60, V<70)

The rank is a large white glyph -- about 48px tall in a 1166px-wide window,
four times the size of seat text -- so it binarises cleanly and matches well.

One thing worth knowing before touching this: a TEN renders as '1' and '0' as
two separate glyphs. The '1' is thin enough to fall under the minimum glyph
width, so in practice only the '0' survives detection -- and a lone '0' matched
'Q' before this was understood, because the big template set had no '0' in it.

A ten is therefore identified by its '0': no other rank contains one, so a
matched '0' means the card is a ten. The pair rule is kept as well, for frames
where the '1' is wide enough to be detected.

Corner ranks come at TWO scales. GG draws the hero's own hole cards larger
than the community cards -- measured over 1537 corner glyphs, board corners are
18x22px at ink fraction 0.427 and hero corners 21x25px at 0.370, the same
stroke on a bigger glyph. A template harvested from board cards therefore
under-fits a hero corner by a fixed offset rather than at random: every hero
'K' scored 0.222, just the wrong side of MATCH_ACCEPT, so the rank was rejected
outright. Corner templates are consequently stored per scale, the hero one
under a '<rank>#h' key, and both are scored.

A 1x (non-Retina) capture is the same problem at the other end: every card is
drawn about half as tall as on the 2x footage the board templates came from,
and the same fixed mis-fit follows. Those templates take a '<rank>#s' key.
Measured on 1214 corners from a 1x recording held out of the harvest: 32% of
ranks rejected -> 27%, and the hero's two hole cards both read 61% -> 66%,
half-read hands 25 -> 15. 2x is untouched -- a 2x glyph never fits a
small-capture template better than its own.

See scripts/harvest_corner_scales.py for how both sets are built and why 'Q'
has no off-scale template.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .windows import TableWindow

TEMPLATE_PATH = Path(__file__).parent / "data" / "rank_templates.npz"
CORNER_TEMPLATE_PATH = Path(__file__).parent / "data" / "corner_templates.npz"
GLYPH_W, GLYPH_H = 32, 48
CORNER_W, CORNER_H = 22, 32

# --- Corner rank ------------------------------------------------------------
# Every card also carries a small rank in its top-left corner with the suit pip
# directly beneath it. That corner rank is the only reliable read for the
# hero's own hole cards: those sit immediately above the hero's seat plate, and
# the plate's seat-number badge and country flag cover the bottom of the big
# glyph, so it is clipped and matches nothing. The corner is never covered.
CORNER_MIN_H, CORNER_MAX_H = 0.021, 0.035
CORNER_MIN_W, CORNER_MAX_W = 0.007, 0.023
# Ink / bbox area, a cheap pre-filter before the template match, which is the
# real validator -- a blob is only a rank once a template confirms it. At 0.30
# the filter sat ABOVE the natural fill of the two sparse ranks: measured over
# 1423 corner reads, '7' runs at a median 0.318 and 'J' at 0.343 against every
# other rank's minimum of 0.336, so their bottom tail was clipped. Of the 14
# pip-paired blobs that 0.30 rejected, 13 matched a rank -- 10 'J' and 3 '7' --
# and the one that did not matched no template either, which is the filter the
# gate was standing in for.
CORNER_FILL_MIN = 0.24
PIP_MAX_DX = 0.012             # fraction of window width
PIP_MAX_GAP = 0.020            # fraction of window height
# A suit pip is not a rank glyph and must not be held to a rank's shape. It was
# -- the same candidate list served as both -- so a pip a pixel or two wider
# than the widest rank disqualified the rank above it, and the card vanished.
# That is how the hero's second hole card was lost: a 2h whose heart measured
# 28px against a 26.8px rank limit, in all 67 frames of the hand. Measured
# over 314 pips: width 0.0009-0.0240, height up to 0.0303, so these gates sit
# clear of the observed range on both sides.
PIP_MIN_W, PIP_MAX_W = 0.004, 0.030
PIP_MIN_H, PIP_MAX_H = 0.004, 0.036

# --- Glyph detection, as a fraction of the window box -----------------------
GLYPH_MIN_H, GLYPH_MAX_H = 0.045, 0.080
GLYPH_MIN_W, GLYPH_MAX_W = 0.012, 0.050
GLYPH_FILL_MIN = 0.25          # ink / bbox area, drops hollow UI shapes
# Every rank glyph, corner and face alike, is found in this mask: bright and
# unsaturated. The saturation cap was 60, and that was the single largest
# cause of a seat coming back holding one card of two.
#
# A rank is white text drawn ON the card, and GG's deck is four-coloured, so
# the glyph's edge pixels blend into a saturated blue, green or red body while
# a spade's blend into dark grey. Measured over 955 coloured cards, the bright
# pixels inside a rank's own box run S 29 at the median, 78 at the 90th and
# 125 at the 99th, so a cap of 60 threw away 18% of the glyph's own ink --
# enough to break a thin stroke into pieces that fit no template. A spade lost
# nothing, which is why the fault read as "one card of two": the dark card of
# the pair was read and the coloured one vanished.
#
# 95 keeps 95% of that ink. Swept over three recordings, old capture and new,
# the hero reading BOTH cards went 1 -> 490 of 762 seat-frames, 39 -> 724 of
# 843 and 296 -> 321 of 764, while the count of SPADE hole cards read did not
# move by one on any of them -- 321, 0 and 236 before and after -- which is
# the control: the looser mask adds coloured cards and nothing else. Above
# about 110 it reverses, as neighbouring ink merges into one blob.
WHITE_LO, WHITE_HI = (0, 0, 170), (180, 95, 255)

# A ten's two glyphs sit closer together than two different cards do.
TEN_MAX_GAP = 0.40             # multiples of glyph width
TEN_MAX_DY = 0.35              # multiples of glyph height

# A real card carries its rank TWICE: small in the top-left corner, over the
# suit pip, and large on the face. The corner is pip-checked and so is hard to
# fake; the big glyph is not checked at all, and white text on any dark panel
# reads as a spade, because a spade is identified by the ABSENCE of colour.
# That is how a tournament leaderboard's countdown got in: '06:5:57' over the
# felt produced board cards 'Ts', '9s', '8s'... counting down with the clock.
# Measured over 1458 card reads, every single coloured card -- 706 of 706 --
# has its corner partner detected up and to the left of the big glyph. Only
# spades lacked one, 20 times, and all 20 were the clock; a 21st was a seat
# badge over two face-down cards. So require the pair.
PARTNER_MAX_DX = 0.075         # fraction of window width
PARTNER_MAX_DY = 0.14          # fraction of window height, corner above face

# A card found by its corner must report the same POSITION as one found by its
# big glyph, or downstream distance tests compare two different things: the
# corner sits at the card's top-left, the big glyph near its middle. Mixing
# them sent a board card whose face was covered -- so only its corner read --
# 0.18 from a seat anchor, inside the hole-card radius, and it was recorded as
# an opponent's hole card. Measured over 414 cards where both were detected,
# the offset is tight: dx +0.0319 (sd 0.0038), dy +0.0720 (sd 0.0035).
CORNER_TO_FACE = (0.0319, 0.0720)
# How far a projected face may sit from a face that was actually read before
# the two count as the same card. The offset above is tight (sd 0.0038/0.0035),
# so four standard deviations is generous -- and it has to be well under the
# 0.050 that separates the hero's two cards, or one card's face claims its
# neighbour's corner. It did: see the dedupe in read_cards.
CORNER_FACE_TOL = 0.015

# --- Suit colour ------------------------------------------------------------
SUIT_RANGES = {
    "d": (((95, 120, 60), (115, 255, 255)),),
    "c": (((50, 120, 50), (75, 255, 255)),),
    "h": (((0, 120, 60), (8, 255, 255)), ((168, 120, 60), (180, 255, 255))),
}
SPADE_S_MAX, SPADE_V_MAX = 60, 70
SUIT_MIN_PIXELS = 0.04         # fraction of the sampled ring

MATCH_ACCEPT = 0.22            # mean abs difference; above this the rank is None
# GG FANS the hero's two hole cards: the left one is upright and the right one
# is rotated clockwise, measured at +8 to +10 degrees on three hands. An
# upright template then misses it outright -- the A of a fanned Ad scored 0.322
# as a '4', and 0.078 as an 'A' once straightened. Rotation is tried ONLY after
# an upright match has already failed, so a rank that reads today cannot change
# tomorrow; the search can add a card, never alter one.
ROT_MAX_DEG = 14
ROT_STEP = 2
ROW_BAND = 0.06                # cards within this fraction of height are one row


@dataclass
class Card:
    """One card face read from a frame. None rather than a guess."""

    rank: str | None
    suit: str | None
    confidence: float
    rel: tuple[float, float]               # glyph centre, fraction of window
    box: tuple[int, int, int, int]         # absolute, in frame coordinates

    def __str__(self) -> str:
        return f"{self.rank or '?'}{self.suit or '?'}"


@lru_cache(maxsize=2)
def templates(corner: bool = False) -> dict[str, np.ndarray]:
    data = np.load(CORNER_TEMPLATE_PATH if corner else TEMPLATE_PATH)
    return {k: data[k].astype(np.float32) for k in data.files}


def _rotate(glyph: np.ndarray, deg: float) -> np.ndarray | None:
    """Rotate a glyph about its centre and re-crop to its ink."""
    pad = int(max(glyph.shape) * 0.5)
    p = cv2.copyMakeBorder(glyph, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    m = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), deg, 1.0)
    r = cv2.warpAffine(p, m, (p.shape[1], p.shape[0]), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(r > 127)
    if not len(ys):
        return None
    return r[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _score(glyph: np.ndarray, size, corner: bool):
    g = cv2.resize(glyph, size, interpolation=cv2.INTER_AREA)
    g = (g > 127).astype(np.float32)
    # A key may be '<rank>#h': the same rank harvested at hero-card scale,
    # which GG draws larger than the board. Both are scored, the rank is the
    # key's prefix.
    return sorted((float(np.abs(t - g).mean()), k.split("#")[0])
                  for k, t in templates(corner).items())


def match_rank(glyph: np.ndarray, corner: bool = False) -> tuple[str | None, float]:
    """Best rank for a binary glyph, with a confidence in 0..1.

    Confidence is the margin to the runner-up, so a glyph that matches two
    templates almost equally well reports low confidence rather than a
    coin-flip answer.
    """
    size = (CORNER_W, CORNER_H) if corner else (GLYPH_W, GLYPH_H)
    scored = _score(glyph, size, corner)
    if scored[0][0] > MATCH_ACCEPT:
        # Upright failed. The card may be a fanned hole card -- straighten it
        # and try again, keeping whichever angle fits best.
        for deg in range(-ROT_MAX_DEG, ROT_MAX_DEG + 1, ROT_STEP):
            if deg == 0:
                continue
            turned = _rotate(glyph, deg)
            if turned is None:
                continue
            alt = _score(turned, size, corner)
            if alt[0][0] < scored[0][0]:
                scored = alt
    return _verdict(scored)


def _verdict(scored) -> tuple[str | None, float]:
    best_d, best_r = scored[0]
    if best_d > MATCH_ACCEPT:
        return None, 0.0
    # The runner-up must be a DIFFERENT rank, or the same rank's other scale
    # would sit next to it and report a confidence of nearly zero on what is
    # actually an unambiguous read.
    runner = next((d for d, r in scored[1:] if r != best_r), 1.0)
    margin = (runner - best_d) / max(runner, 1e-6)
    return best_r, round(min(1.0, max(0.0, margin)), 3)


def _suit_at(win_hsv: np.ndarray, box: tuple[int, int, int, int],
             corner: bool = False) -> str | None:
    """Suit from the card face around a rank glyph.

    A big glyph sits in the middle of its card, so a ring around it is all
    card. A CORNER rank does not: it sits at the card's top-left, so the body
    lies down and to the right while the left is whatever is behind -- for the
    hero's fanned pair, the neighbouring card. Sampling symmetrically there
    read the 8 of a black 8s as a heart, borrowed from the red card beside it.
    Measured over 1423 corner reads, biasing into the body changes 6 of them,
    all in the hero's own row.
    """
    x, y, w, h = box
    if corner:
        y0, y1 = y, min(win_hsv.shape[0], y + int(2.2 * h))
        x0, x1 = x, min(win_hsv.shape[1], x + int(2.2 * w))
    else:
        pad_x, pad_y = int(0.6 * w), int(0.35 * h)
        y0, y1 = max(0, y - pad_y), min(win_hsv.shape[0], y + h + pad_y)
        x0, x1 = max(0, x - pad_x), min(win_hsv.shape[1], x + w + pad_x)
    ring = win_hsv[y0:y1, x0:x1]
    if ring.size == 0:
        return None
    total = ring.shape[0] * ring.shape[1]
    best, best_frac = None, 0.0
    for suit, ranges in SUIT_RANGES.items():
        m = np.zeros(ring.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(ring, np.array(lo, np.uint8), np.array(hi, np.uint8))
        frac = float((m > 0).sum()) / total
        if frac > best_frac:
            best, best_frac = suit, frac
    if best is not None and best_frac >= SUIT_MIN_PIXELS:
        return best
    # No coloured face: a spade is drawn dark and desaturated.
    dark = ((ring[:, :, 1] < SPADE_S_MAX) & (ring[:, :, 2] < SPADE_V_MAX)).mean()
    return "s" if dark >= 0.25 else None


def _glyph_boxes(win: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    wh, ww = win.shape[:2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(WHITE_LO, np.uint8), np.array(WHITE_HI, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(stats[i, j]) for j in range(5))
        if not (GLYPH_MIN_H * wh <= h <= GLYPH_MAX_H * wh):
            continue
        if not (GLYPH_MIN_W * ww <= w <= GLYPH_MAX_W * ww):
            continue
        if a < GLYPH_FILL_MIN * w * h:
            continue
        out.append((x, y, w, h, (labels[y : y + h, x : x + w] == i).astype(np.uint8) * 255))
    return sorted(out, key=lambda b: (b[1], b[0]))


def _group_tens(boxes):
    """Merge the '1' and '0' of a ten into one group; everything else is alone."""
    used, groups = set(), []
    for i, (x, y, w, h, g) in enumerate(boxes):
        if i in used:
            continue
        mate = None
        for j in range(i + 1, len(boxes)):
            if j in used:
                continue
            x2, y2, w2, h2, _ = boxes[j]
            if abs(y2 - y) > TEN_MAX_DY * h:
                continue
            gap = x2 - (x + w)
            if 0 <= gap <= TEN_MAX_GAP * w:
                mate = j
                break
        if mate is None:
            groups.append(([i], (x, y, w, h)))
        else:
            x2, y2, w2, h2, _ = boxes[mate]
            used.add(mate)
            groups.append(([i, mate], (x, y, x2 + w2 - x, max(h, h2))))
    return groups


def _corner_boxes(win: np.ndarray):
    """Corner ranks: a small glyph with the suit pip directly beneath it."""
    wh, ww = win.shape[:2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(WHITE_LO, np.uint8), np.array(WHITE_HI, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cand = []
    pips = []
    for i in range(1, n):
        x, y, w, h, a = (int(stats[i, j]) for j in range(5))
        if (PIP_MIN_H * wh <= h <= PIP_MAX_H * wh
                and PIP_MIN_W * ww <= w <= PIP_MAX_W * ww):
            pips.append((i, x + w / 2, y))
        if not (CORNER_MIN_H * wh <= h <= CORNER_MAX_H * wh):
            continue
        if not (CORNER_MIN_W * ww <= w <= CORNER_MAX_W * ww):
            continue
        if a < CORNER_FILL_MIN * w * h:
            continue
        cand.append((i, x, y, w, h))
    out = []
    for i, x, y, w, h in cand:
        # Centres, not left edges: a pip is wider than the rank above it and
        # sits centred under it, so their left edges differ by half the width
        # difference. On a ten the rank glyph is the lone '0' while the pip is
        # centred under '1'+'0', which pushed the edges 14px apart against a
        # 13.9px limit and silently dropped the card.
        cx = x + w / 2
        has_pip = any(
            j != i and abs(x2 - cx) < PIP_MAX_DX * ww and 0 < y2 - (y + h) < PIP_MAX_GAP * wh
            for j, x2, y2 in pips
        )
        if has_pip:
            out.append((x, y, w, h, (labels[y : y + h, x : x + w] == i).astype(np.uint8) * 255))
    return sorted(out, key=lambda b: (b[1], b[0]))


def read_cards(frame: np.ndarray, window: TableWindow,
               stray: list[tuple[float, float]] | None = None) -> list[Card]:
    """Every readable card face in one window, ordered top-left first.

    `stray` collects rank-shaped glyphs that had no card behind them. They are
    not cards and are never returned as such, but they are not nothing either:
    something is painting rank-like text over the felt, which is what an
    overlay or a dialog looks like from here. The caller records it as a cause
    rather than letting it vanish.
    """
    if window.bbox is None:
        return []
    wx, wy, ww, wh = window.bbox
    win = frame[wy : wy + wh, wx : wx + ww]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)

    boxes = _glyph_boxes(win)
    corners = _corner_boxes(win)
    corner_at = [((bx + bw / 2) / ww, (by + bh / 2) / wh)
                 for bx, by, bw, bh, _ in corners]
    cards: list[Card] = []
    claimed: list[tuple[float, float]] = []
    for members, (x, y, w, h) in _group_tens(boxes):
        cx, cy = (x + w / 2) / ww, (y + h / 2) / wh
        if not any(abs(cx - ox) < PARTNER_MAX_DX and 0.0 < cy - oy < PARTNER_MAX_DY
                   for ox, oy in corner_at):
            if stray is not None:        # no corner rank above it: not a card
                stray.append((round(cx, 4), round(cy, 4)))
            continue
        if len(members) == 2:
            rank, conf = "T", 1.0        # only a ten is drawn as two glyphs
        else:
            rank, conf = match_rank(boxes[members[0]][4])
            if rank == "0":
                rank = "T"               # the '0' of a ten whose '1' was too thin
        if rank is None:
            # No template matched. A real card face always shows a rank glyph,
            # so this is far more likely to be other UI -- the BAD BEAT banner
            # has glyphs this size and reads as a heart on colour alone. A card
            # whose rank is genuinely obscured is occlusion.py's job to flag,
            # via the card shape, not something to half-record here.
            continue
        suit = _suit_at(hsv, (x, y, w, h))
        cards.append(
            Card(rank=rank, suit=suit, confidence=conf,
                 rel=(round((x + w / 2) / ww, 4), round((y + h / 2) / wh, 4)),
                 box=(wx + x, wy + y, w, h))
        )
        claimed.append(((x + w / 2) / ww, (y + h / 2) / wh))

    # Fall back to the corner rank for any card the big glyph could not read --
    # in practice the hero's own two cards, clipped by their seat plate.
    for members, (x, y, w, h) in _group_tens(corners):
        cx, cy = (x + w / 2) / ww, (y + h / 2) / wh
        # Where this corner's OWN face would be. The test has to be against
        # that projected point, not against the raw corner: a corner sits
        # 0.0319 left of its face while the hero's two cards are only
        # 0.050-0.058 apart, so asking for any face within 0.045 to the right
        # let the LEFT card's face claim the RIGHT card's corner, and the hand
        # came back holding one card in every frame.
        fx, fy = cx + CORNER_TO_FACE[0], cy + CORNER_TO_FACE[1]
        if any(abs(c[0] - fx) < CORNER_FACE_TOL and abs(c[1] - fy) < CORNER_FACE_TOL
               for c in claimed):
            continue
        if len(members) == 2:
            rank, conf = "T", 1.0
        else:
            rank, conf = match_rank(corners[members[0]][4], corner=True)
            if rank == "0":
                rank = "T"
        if rank is None:
            continue
        suit = _suit_at(hsv, (x, y, w, h), corner=True)
        # Report where the card's FACE is, so this is comparable with a card
        # found the other way; `box` stays on the pixels actually read.
        cards.append(
            Card(rank=rank, suit=suit, confidence=conf,
                 rel=(round(fx, 4), round(fy, 4)),
                 box=(wx + x, wy + y, w, h))
        )
    # Order matters: the board is flop-flop-flop-turn-river, left to right.
    # Sorting on raw y would interleave a row whose glyphs differ by a pixel,
    # so cards are banded by y first and then ordered by x inside the band.
    return sorted(cards, key=lambda c: (round(c.rel[1] / ROW_BAND), c.rel[0]))
