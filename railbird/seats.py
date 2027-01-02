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
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .ocr import _ocr, _prep, drive, ocr_batch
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
# Orange in the name box is NOT enough on its own, the same lesson the dealer
# button and the action badge both taught: GG rings the seat whose turn it is
# with a gold glow that lands in the very same hue range. Measured over four
# frames x four tables, the orange fraction of the WHOLE box cannot separate
# them -- true hero 0.057-0.124, ring-highlighted 0.049-0.067, fully
# overlapping -- but the CENTRE of the box can, because that is where the
# hero's glyphs are and where the ring, which hugs the plate border, is not:
#     true hero          centre 0.155-0.300
#     ring-highlighted   centre 0.000-0.002
# Left as the acting player's seat, this cost that seat its NAME on every
# frame it was highlighted: the orange ink mask was applied to white text and
# returned the ring instead of the glyphs ("G Stepanyan" -> None).
HERO_CENTRE = (0.25, 0.75)
HERO_MIN_FRAC = 0.05     # fraction of CENTRE name-box pixels that must be orange

# Both hero thresholds above are measured on 2x footage, where they are exactly
# right: over 20 windows they find the hero in 20 and never a second one.
# A 1x capture draws the same orange name half as tall, so antialiasing blends
# far more of it into the dark plate: the ink keeps its saturation (S p75=196
# against 223) but loses its value (V p75=90 against 117), and almost nothing
# clears a floor of 120. Over 20 1x windows the documented pair found a hero in
# 7, which left the hero's own seat unread -- it is then OCR'd with the
# grey-text gate meant for opponents, not the orange one -- and flagged
# 67-78% of all hands on the two 1x recordings.
#
# The looser pair is NOT applied at 2x, because a sweep says it would make
# things worse there, not better: V>=100 with frac>=0.03 finds a SECOND hero
# in 2 of 20 2x windows, while the documented pair finds none. Measured:
#
#     thresholds              1x exactly-one     2x exactly-one
#     V>=120 frac>=0.05 (2x)      7/20                20/20
#     V>=100 frac>=0.03 (1x)     16/20                18/20  (2 false)
#
# So the floor is chosen by capture scale rather than relaxed for everyone.
# 16/20 is an improvement, not a fix: 4 windows still find no hero and that
# is not yet diagnosed.
HERO_LO_SMALL = (8, 120, 100)
HERO_MIN_FRAC_SMALL = 0.03
SMALL_CAPTURE_SCALE = 0.75   # below this, a capture is not the 2x the above assume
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
GLYPH_H_MIN, GLYPH_H_MAX = 0.35, 1.8
# How wide one component may be, as a fraction of the name crop, and still be
# taken for name ink rather than plate chrome.
#
# The hero gets a looser cap because the hero mask is looser. An opponent's
# name is gated on desaturation, which keeps the letters separate, so one
# component is one glyph and anything half the plate wide is chrome. The
# hero's orange mask deliberately reaches down to the antialiased stroke edges
# (HERO_INK_LO), and at 1x that bridges adjacent letters into a SINGLE
# component: measured over 50 failures on a 1440x1050 recording, 47 were one
# blob 90px wide in a crop of 129 -- so the chrome filter threw away the name
# itself, _name_ink returned None, and no crop ever reached tesseract.
#
# That one filter was the largest single source of flagged hands: the hero's
# name was unreadable in 62 of 244 hands, against 1-4 for every other seat.
#
#     hero cap   1x hero names read   of which the hero's real name
#     0.50 (2x)        91/157  58%          80
#     0.80            153/157  97%         143
#     0.95            155/157  99%         143, plus an opponent's name
#                                          bled in from the next plate
#
# 0.95 is where the filter stops doing its job, so 0.80 is the edge rather
# than a tuned number. It is NOT conditioned on capture scale, because it does
# not need to be: at 2x the letters never merge, so no component reaches even
# 0.5 and the cap never binds. Verified -- 163 hero seats on 2x frames give an
# identical name histogram at 0.5 and 0.8.
NAME_W_MAX = 0.5
HERO_NAME_W_MAX = 0.8
XPAD = 0   # multiples of stack height

# --- Action badge -------------------------------------------------------------
# GG paints the last action over the top of the seat plate, colour-coded by
# action: red for Fold, cyan for Bet/Raise, amber for the rest. Measured on a
# folded seat, the badge sits 1.3-4.0 stack-heights
# above the stack line and is about as wide. A saturated red blob is NOT enough
# on its own -- a red avatar ring sits in the same band and is the same size --
# so the badge is only accepted once OCR reads a known action word.
BADGE_TOP, BADGE_BOTTOM = 4.2, 1.2      # multiples of stack height, above stack
BADGE_HALF_W = 0.075                    # fraction of window width
BADGE_RED = (((0, 150, 110), (8, 255, 255)), ((172, 150, 110), (180, 255, 255)))
BADGE_AMBER = (((16, 150, 140), (32, 255, 255)),)
# Cyan, for Bet and Raise. Measured by cropping to confirmed pills and taking
# the median hue: Fold came back 176-178 (red), check 23 (amber), and Bet/Raise
# 95-96, which no mask covered -- so every aggressive action was being missed.
BADGE_CYAN = (((88, 110, 110), (104, 255, 255)),)
# Gate on badge SHAPE, not on how much badge-coloured pixel is in the band. A
# fraction test passes on 87% of seat-reads because a country flag and a round
# avatar ring share the band and the colours; requiring a wide, short blob is
# what actually distinguishes a badge, and it saves an OCR call per seat.
# --- Colour as a VALIDATOR, not as the reading ------------------------------
# The hues above decide whether to spend an OCR call. The obvious next step is
# to let them decide the ACTION too, since GG colour-codes it. That was tried
# and MEASURED, and it does not hold up.
#
# On 71 badges it looked perfect. On 1847 it splits in two. Counting every
# badge against what OCR read on it:
#
#     colour   bet  call  check  fold  raise   unreadable  verdict
#     RED        0     0      0   113      0          711  clean
#     CYAN      14     0      0     0     44          443  clean
#     AMBER      1     9     67     8      6          274  15 of 91 wrong
#
# Red and cyan never once contradicted the text. Amber is contaminated about
# one time in six, and the reason is visible once the pills are looked at
# rather than counted: the badge sits between an orange SEAT-NUMBER disc and
# a country flag, and the connected component that finds the pill sometimes
# swallows one, dragging the median hue into the amber band. Canadian flags
# alone produced 37 false badges at hue 105-106, and fold badges wrapped in
# GG's flame glow land at hue 9-15, outside BADGE_RED entirely.
#
# So colour is not a reading of WHICH action -- amber cannot be trusted to
# say "passive". But red and cyan can be trusted to say "not passive", and
# that is a weaker question the contamination does not reach. Hence VETO_
# CLASSES: only the two clean colours may refuse a text match, and amber
# abstains. Asking less of a signal than it can bear is the whole point.
#
# The text, meanwhile, is nearly right far more often than it is accepted.
# Real failures look like 'OY foe', '3] Fob', '(Gel Foe', '(_Foa F', '(Foe',
# '| Fo', '( Foid )P', '(Fos', '(Sq cat |' -- every one a Fold or a Call with
# a letter or two wrong, thrown away because parse_action demanded an exact
# token. Two things do that damage: the pill's rounded border reads as a
# bracket, and the glyphs are small enough to confuse l/o, l/i, t/r and
# ll/rn.
#
# Hence match_action: fuzzy against the vocabulary, with the pill's colour
# vetoing a match it contradicts. MEASURED on 178 badge reads from one video,
# exact matching read 37.6%:
#
#     edit distance   token min   read rate   colour agrees / clashes
#     <= 1            3           42.7%       9 / 0
#     <= 1            4           41.0%       6 / 0
#     <= 2            3           60.7%       40 / 1
#     <= 2            4           44.4%       11 / 1
#
# Distance 2 with a 3-character floor is kept: it is the setting that recovers
# the most, and an independent signal corroborates 40 of its 41 new matches.
# The vocabulary makes this safe in a way a general dictionary would not --
# fold, check, call, bet, raise and allin share almost no letters, so a loose
# threshold cannot turn one into another. The floor exists because short
# garbage can reach here: 'be' is one edit from 'bet', and the Canadian flags
# prove non-badges do arrive.
CLASS_FOLD = "fold"              # red
CLASS_AGGRESSIVE = "aggressive"  # cyan: bet or raise
CLASS_PASSIVE = "passive"        # amber: check, call or a post
# How far a token may sit from a vocabulary word, and how short it may be.
# Both measured above; neither is a free parameter.
FUZZY_MAX_EDITS = 2
FUZZY_MIN_TOKEN = 3
# Which colours may overrule a fuzzy text match. Amber is excluded on the
# measurement above: at 16% contamination it would reject a correct reading
# about as often as it caught a wrong one.
VETO_CLASSES = (CLASS_FOLD, CLASS_AGGRESSIVE)
# Which family each exact action belongs to, so a read word can be checked
# against its colour. `allin` is deliberately absent: GG paints it in the
# aggressive colour, but an all-in CALL exists too, so the word does not
# determine the family and neither contradicts the other.
ACTION_CLASS_OF = {
    "fold": CLASS_FOLD,
    "check": CLASS_PASSIVE, "call": CLASS_PASSIVE,
    "post": CLASS_PASSIVE, "ante": CLASS_PASSIVE,
    "bet": CLASS_AGGRESSIVE, "raise": CLASS_AGGRESSIVE,
}
BADGE_SAT_MIN = 110            # a pixel must be this saturated to vote on hue
BADGE_SAT_MIN_PX = 8           # and this many must vote before hue is trusted

BADGE_MIN_W = 0.040      # fraction of window width
BADGE_MIN_H = 0.013      # fraction of window height
BADGE_MIN_ASPECT = 1.5
BADGE_PAD = 3            # pixels of margin around the pill, for OCR
# --- Folded or live --------------------------------------------------------
# GG dims a seat's whole plate once the player is out of the hand. Measured on
# one frame of Purple 01, over the cyan pixels of the stack line: two live
# seats peaked at V 253-254, six folded ones at V 154-160. Nothing lands in
# between, so the test is the peak rather than the mean, which the dimmed
# antialiasing drags around.
LIT_V = 200
LIT_HUE = (85, 115)      # the cyan of stack text
LIT_S_MIN = 80
ACTIONS = {
    "fold": "fold", "check": "check", "call": "call", "bet": "bet",
    "raise": "raise", "allin": "allin", "all in": "allin", "all-in": "allin",
    "post": "post", "ante": "ante", "straddle": "post",
}

# --- Dealer button -----------------------------------------------------------
# A small yellow disc with a dark "D", parked just inside the seat ring next to
# whoever has the button. Colour and roundness alone are NOT enough: the hero's
# avatar is a yellow cartoon face of the same size and roundness, and it sits in
# every window of every frame. So the disc is only accepted once the dark ink
# inside it matches a "D" harvested from a real frame -- the same
# self-validating pattern as the stack "BB" suffix and the action badge.
#
# Measured over 240 window-frames, 465 candidate blobs: a D scores 0.000-0.084
# and everything else 0.214-0.299, so the threshold sits in a wide empty gap.
DEALER_TEMPLATE_PATH = Path(__file__).parent / "data" / "dealer_template.npz"
DEALER_YELLOW = (((20, 120, 140), (35, 255, 255)),)
DEALER_W_MIN, DEALER_W_MAX = 0.012, 0.035    # fraction of window width
DEALER_ASPECT_MIN, DEALER_ASPECT_MAX = 0.6, 1.6
DEALER_FILL_MIN = 0.5
DEALER_INK_MAX = 90          # grayscale level below which a pixel is "ink"
DEALER_GLYPH = 24            # template is DEALER_GLYPH square
# The gap above was measured on 2x footage, and the D's own score moves with
# the capture while the impostors' does not. A 1x window draws the disc 7-21px
# across, so `_disc_ink` upscales it to the 24px template instead of shrinking
# it, and the fit loosens by a fixed amount -- the same scale mis-fit that made
# every hero card rank score 0.222 against cards.MATCH_ACCEPT.
#
# Re-measured over two 1x recordings, ~3,100 windows, best candidate in each:
# the D scores 0.11-0.18 and nothing else gets under 0.23. Every miss on those
# clips was a real button, visible on screen and boxed by the shape gates,
# scoring 0.16 (299), 0.18 (121) or 0.17 (9) against an accept of 0.15 -- the
# threshold was inside the D's own spread rather than in the gap. 0.20 puts it
# back in the gap, which is now 0.20-0.23.
DEALER_ACCEPT = 0.20

# --- Seat layouts -------------------------------------------------------------
# Calibrated from this corpus: every table observed (Purple 01/08/17/27/31) uses
# the same nine-seat ring, and the anchors are stable to about +/-0.01.
#
# GG also runs 6-max tables, but none appears anywhere in this recording and the
# user does not play 6-max, so no footage is coming. Its anchors are therefore
# NOT listed and should not be added: inventing coordinates for a layout never
# seen would be a guess dressed as a calibration. classify_layout falls back to
# counting distinct anchors, which identifies capacity with no calibration at
# all, and that is sufficient here.
NINE_MAX = (
    (0.40, 0.26), (0.60, 0.26),
    (0.19, 0.32), (0.81, 0.32),
    (0.075, 0.54), (0.925, 0.54),
    (0.21, 0.79), (0.79, 0.79),
    (0.50, 0.91),
)
KNOWN_LAYOUTS = {9: NINE_MAX}
ANCHOR_TOL = 0.03

# Two patterns, deliberately. SHAPE decides "is this a seat at all" and only
# asks for a digit followed by a BB-ish suffix; VALUE decides "what is the
# stack" and is strict. A seat whose stack OCRs as "67./ BB" is still a seat --
# it is recorded with stack=None rather than dropped, because a missing seat and
# an unreadable seat mean different things and only one of them is recoverable
# later. Dropping it also silently shrinks the seat roster, which is what
# tracker.py keys a table session on.
STACK_SHAPE_RE = re.compile(r"^[^A-Za-z]*\d[^A-Za-z]*\s*[B8б6][B8б6]\s*$", re.I)
STACK_VALUE_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*[B8б6][B8б6]\s*$", re.I)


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
    action: str | None                     # 'fold', 'check', 'allin', ... or None
    action_text: str
    # What the badge's COLOUR says, from seats.CLASS_*. Present far more often
    # than `action`, because colour survives the pill border that ruins the
    # text. `action` is the exact word when it could be read; this is the
    # family it belongs to, and actions.py turns a family into an action using
    # context the pixels do not carry.
    action_class: str | None
    stack_box: tuple[int, int, int, int]   # absolute, in frame coordinates
    name_box: tuple[int, int, int, int]
    # Whether the plate is lit, i.e. the seat is still in the hand. None means
    # it could not be judged, which is not the same as folded.
    has_cards: bool | None = None
    # Every candidate pill read in the badge band, in the order they were
    # offered -- biggest first, so the badge before the flag and the seat
    # number. `action_text` is whichever of these the action came from.
    # Carried through to the notes so a later change to `parse_action` or
    # `match_action` can be replayed without the video (railbird/replay.py).
    action_texts: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.stack is not None


def looks_like_stack(text: str) -> bool:
    """Is this cyan line a seat's stack at all? Card backs and chip labels are not."""
    return bool(STACK_SHAPE_RE.match(text))


def parse_stack(text: str) -> float | None:
    """Read "203.6 BB" as 203.6, or None if a character came back unreadable.

    Tolerates tesseract's B/8/6 confusion in the suffix, but never guesses at
    the digits: "67./ BB" is None, not 67.0.
    """
    m = STACK_VALUE_RE.match(text)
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
    w_max = HERO_NAME_W_MAX if hero else NAME_W_MAX
    # Painted through a label lookup, not with one `labels == i` pass per
    # component: that was a full sweep of the crop for every blob in it, and a
    # name box holds dozens, so the cost was quadratic in a place that runs
    # once per seat per window per frame. Same pixels, one pass.
    bh, bw = stats[1:, 3], stats[1:, 2]
    keep = ((bh >= GLYPH_H_MIN * stack_h) & (bh <= GLYPH_H_MAX * stack_h)
            & (bw <= w_max * w))
    lut = np.zeros(max(n, 1), np.uint8)
    lut[1:][keep] = 255
    located = lut[labels]
    if not located.any():
        return None

    # Bridge the gaps between letters, then take the run of columns that holds
    # the centre of the plate. The seat badge and flag sit past a wider gap.
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.9 * stack_h)), 1))
    cols = cv2.dilate(located, k).any(axis=0)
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
    # The dilation above is for BRIDGING the gaps between letters; it also
    # pushes the run about half a kernel (~8px) past the outermost glyph on
    # each side. The OCR reads unfiltered grey, so whatever chrome sits in that
    # gutter gets read as a character -- the rim of the seat plate curves
    # through the top-left corner and came back as a leading '-', '~' or quote
    # on 8.8% of names, splitting 'G Stepanyan' into two players. Tighten the
    # run back to where the located glyphs actually start and end.
    real = np.flatnonzero(located[:, left : right + 1].any(axis=0))
    if not len(real):
        return None
    left, right = left + int(real[0]), left + int(real[-1])
    rows = np.flatnonzero(located[:, left : right + 1].any(axis=1))
    if not len(rows):
        return None
    pad = 2
    y0, y1 = max(0, rows.min() - pad), rows.max() + 1 + pad
    x0, x1 = max(0, left - XPAD), right + 1 + XPAD
    # Mask to LOCATE, then hand back unfiltered GREY -- the same lesson the pot
    # reader learned, which had never been applied here. A binary mask has
    # already thrown the antialiasing away, and these glyphs are a dozen pixels
    # tall, so the edge ramp is most of the letter; tesseract thresholds the
    # grey far better than a colour gate tuned to find the text in the first
    # place. Measured on the hero, whose orange-on-dark name is the hardest
    # case: 70 distinct strings over the slice fell to 14, and the share of
    # reads giving the right name went from 21% to 69%.
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return grey[y0:y1, x0:x1]


def plate_lit(win: np.ndarray, box: tuple[int, int, int, int]) -> bool | None:
    """Whether a seat is still in the hand, from how brightly its plate is lit.

    Returns None when there is nothing to judge -- an empty crop, or no cyan
    stack text found -- so that "not detected" stays distinct from "folded".
    """
    bx, by, bw, bh = box
    crop = win[max(0, by):by + bh, max(0, bx):bx + bw]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sel = hsv[(hsv[:, 1] >= LIT_S_MIN)
              & (hsv[:, 0] >= LIT_HUE[0]) & (hsv[:, 0] <= LIT_HUE[1])]
    if sel.size == 0:
        return None
    return bool(sel[:, 2].max() >= LIT_V)


def _mask_any(hsv: np.ndarray, ranges) -> np.ndarray:
    out = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        out |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return out


def parse_action(text: str) -> str | None:
    """Map badge text onto an action, or None if it is not one.

    Matches on whole tokens, not substrings. The badge crop also contains the
    seat number and the country flag, so OCR noise is normal, and a bare
    substring test lets a short word like "bet" fire on any garbage containing
    those three letters. Two-word actions are checked against the joined text.
    """
    cleaned = "".join(ch if ch.isalnum() or ch in " -" else " " for ch in text.lower())
    joined = " ".join(cleaned.split())
    if not joined:
        return None
    tokens = set(joined.replace("-", " ").split())
    for word, action in ACTIONS.items():
        if " " in word or "-" in word:
            if word in joined:
                return action
        elif word in tokens:
            return action
    return None


def _edits(a: str, b: str) -> int:
    """Levenshtein distance. Two short words, so the simple table is fine."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_action(text: str, kind_class: str | None = None) -> str | None:
    """Map badge text onto an action, allowing for OCR damage.

    parse_action first, so an exact read is never second-guessed. Failing
    that, the nearest vocabulary word within FUZZY_MAX_EDITS of some token --
    which is what recovers 'Fos', 'Foe', 'Foid' and 'cat' as Fold and Call.

    `kind_class` is the pill's colour, and it VETOES rather than decides, and
    only when it is one of the two colours measured clean (VETO_CLASSES). A
    fuzzy match that a red or cyan pill contradicts is dropped, because a
    wrong action is worse than a missing one everywhere downstream: a
    fabricated call puts money in a pot nobody bet. Colour never picks a
    match, only refuses one, and amber refuses nothing.

    WHAT THE VETO IS AND IS NOT WORTH. Measured over 1750 badge reads in 400
    frames at 8 fps, it changes 141 verdicts and every one is a rejection:
    127 `ante`, 9 `call`, 4 `post`, 1 `raise`. It changes ZERO checks.

    That means it cannot improve the action ORDER, and the parse agrees -- 145
    preflop actions to 146, with every order stamp identical. The reason is
    structural rather than a matter of tuning. A fold is already witnessed by
    the plate dimming, which agreed with all 17 fold pills; a bet or raise is
    already witnessed by the seat's own stack falling, legible on 99.9% of
    seat-frames against the chip label's 13.3%. The only action a badge alone
    can ever witness is a CHECK, because a check moves no chips and does not
    dim the plate -- and a check is AMBER, the one colour contaminated enough
    (wrong 15 times in 91) to be barred from vetoing. So the clean colours
    cover exactly the two actions already known from elsewhere, and the action
    that needs help is the colour that may not give it. No sampling rate
    changes that.

    Its real job is PRECISION, and there it earns its place. Most of what it
    kills is `ante`, which has four letters and so tolerates two edits -- half
    the word -- making it a magnet for damaged text. That looseness is
    deliberate and is what recovers 'Fos', 'Foe' and 'Foid' as fold, so the
    answer is not to tighten the threshold and lose those; it is to let the
    colour throw the false ones out afterwards. Loose match plus clean veto is
    the trade, and 141 fewer fabricated actions per 400 frames is what it buys.

    Headroom, for whoever comes next: 1431 of those 1750 reads are still
    unreadable. That is the badge channel's limit, and it is an OCR problem.
    """
    exact = parse_action(text)
    if exact is not None:
        return exact
    cleaned = "".join(c if c.isalnum() or c in " -" else " " for c in text.lower())
    best, best_d = None, 99
    for token in cleaned.split():
        if len(token) < FUZZY_MIN_TOKEN:
            continue
        for word, action in ACTIONS.items():
            if " " in word or "-" in word:
                continue              # two-word actions need the exact form
            # Scaled so a short word cannot absorb its own length in edits:
            # 'bet' tolerates one, 'check' and 'raise' two.
            allowed = min(FUZZY_MAX_EDITS, len(word) // 2)
            d = _edits(token, word)
            if d <= allowed and d < best_d:
                best, best_d = action, d
    if best is None:
        return None
    if (kind_class in VETO_CLASSES
            and ACTION_CLASS_OF.get(best) not in (None, kind_class)):
        return None
    return best


def _badge_crops(win: np.ndarray, cx: float, by: int, bh: int) -> list[np.ndarray]:
    """Every pill-shaped candidate in the action-badge band above a seat.

    Gates on badge SHAPE, not on how much badge-coloured pixel is in the band:
    a fraction test passes on 87% of seat-reads because a country flag and a
    round avatar ring share the band and the colours.

    Returns a LIST, not the best one. A third of the bands that hold any
    qualifying blob hold two (measured: 31 of 84), because the seat-number
    badge and the country flag are pill-shaped and badge-coloured too. Choosing
    the largest threw away the real action a third of the time; OCR'ing all of
    them and keeping whichever parses as an action word is what works, and the
    crops are batched into one tesseract call anyway.
    """
    wh, ww = win.shape[:2]
    y0 = max(0, int(by - BADGE_TOP * bh))
    y1 = max(y0 + 1, int(by - BADGE_BOTTOM * bh))
    x0 = max(0, int(cx - BADGE_HALF_W * ww))
    x1 = min(ww, int(cx + BADGE_HALF_W * ww))
    crop = win[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (_mask_any(hsv, BADGE_RED) | _mask_any(hsv, BADGE_AMBER)
            | _mask_any(hsv, BADGE_CYAN))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if not (w >= BADGE_MIN_W * ww and h >= BADGE_MIN_H * wh
                and w / max(h, 1) >= BADGE_MIN_ASPECT):
            continue
        # Crop to the pill, not to the band. The band also holds the seat number
        # and the country flag, and OCR across all three comes back as noise
        # ("f29[ Fold am", "CO Neue", "at Oo"); the pill alone reads "Fold".
        px, py = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        pill = crop[max(0, py - BADGE_PAD):py + h + BADGE_PAD,
                    max(0, px - BADGE_PAD):px + w + BADGE_PAD]
        if pill.size:
            # Both readings come off the same pill: the prepped grayscale for
            # OCR, and the colour class, which does not need preparing.
            out.append((w * h, _prep(pill), badge_class(pill)))
    out.sort(key=lambda t: -t[0])        # biggest first; it is the likeliest
    return [(c, k) for _, c, k in out]


def badge_class(pill: np.ndarray) -> str | None:
    """Which family of action this pill's colour says it is.

    The median hue of its saturated pixels, which ignores the dark text and
    the antialiased rim. None when too little of the pill is saturated to
    vote, rather than a guess at the likeliest colour.
    """
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    vote = (hsv[:, :, 1] > BADGE_SAT_MIN) & (hsv[:, :, 2] > BADGE_SAT_MIN)
    if int(vote.sum()) < BADGE_SAT_MIN_PX:
        return None
    hue = int(np.median(hsv[:, :, 0][vote]))
    for ranges, kind in ((BADGE_RED, CLASS_FOLD),
                         (BADGE_AMBER, CLASS_PASSIVE),
                         (BADGE_CYAN, CLASS_AGGRESSIVE)):
        for (lo, _, _), (hi, _, _) in ranges:
            if lo <= hue <= hi:
                return kind
    return None


@lru_cache(maxsize=1)
def dealer_template() -> np.ndarray:
    return np.load(DEALER_TEMPLATE_PATH)["D"].astype(np.float32) / 255.0


def _disc_ink(win: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, bw, bh = box
    gray = cv2.cvtColor(win[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY)
    ink = (gray < DEALER_INK_MAX).astype(np.uint8) * 255
    return cv2.resize(ink, (DEALER_GLYPH, DEALER_GLYPH), interpolation=cv2.INTER_AREA)


def find_dealer(win: np.ndarray) -> tuple[tuple[float, float], float] | None:
    """Locate the dealer button. Returns (rel centre, distance) or None.

    None means "could not see it", not "there is no button" -- the dealing
    animation slides a card back over the disc, which is a genuine occlusion and
    is reported as such rather than guessed around.
    """
    wh, ww = win.shape[:2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = _mask_any(hsv, DEALER_YELLOW)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    tpl = dealer_template()
    best: tuple[tuple[float, float], float] | None = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (DEALER_W_MIN * ww <= bw <= DEALER_W_MAX * ww):
            continue
        if not (DEALER_ASPECT_MIN <= bw / max(bh, 1) <= DEALER_ASPECT_MAX):
            continue
        if area < DEALER_FILL_MIN * bw * bh:
            continue
        d = float(np.abs(_disc_ink(win, (x, y, bw, bh)) / 255.0 - tpl).mean())
        if d < DEALER_ACCEPT and (best is None or d < best[1]):
            best = ((float(cents[i][0] / ww), float(cents[i][1] / wh)), d)
    return best


def classify_layout(anchors) -> tuple[int, str]:
    """Infer a table's capacity from the seat anchors seen on it.

    Returns (max_seats, how). `anchors` should be every distinct anchor observed
    across a table session, not one frame: a seat is only visible while someone
    sits in it, so a single frame undercounts.

    Matching a known layout is preferred because it is exact even when seats sit
    empty for the whole session. Otherwise the count of distinct anchors is
    returned, which needs no calibration and works for layouts never seen.
    """
    anchors = list(anchors)
    for seats, layout in KNOWN_LAYOUTS.items():
        if all(
            any(abs(ax - lx) < ANCHOR_TOL and abs(ay - ly) < ANCHOR_TOL
                for lx, ly in layout)
            for ax, ay in anchors
        ):
            return seats, f"matched the {seats}-max ring"
    return len(anchors), "counted distinct anchors (layout not in KNOWN_LAYOUTS)"


# Glyphs that are never part of a GG username but are drawn either side of the
# name plate and get swept into the crop: a vertical rule and the odd bracket.
# Measured over two recordings, 36 reads arrived wrapped in them -- "| Mathew
# Lewis |", "\\ DuzyAleWariat R" (26 of those, enough to become that player's
# resolved display name), "\\D1G1TALHUMAN}", "PipinoPequet}".
#
# Only the ENDS are stripped, and only these glyphs. Usernames really do carry
# punctuation -- "Tony @_@", "Moniu@", "DaLang@888&" all end in a symbol and
# all are correct -- so a blanket strip of non-alphanumerics would corrupt
# genuine names to tidy up a border artefact.
NAME_BORDER = "|\\/{}[]"


def strip_name_border(text: str) -> str:
    """Drop plate-border glyphs from the ends of an OCR'd seat name.

    Alternating, because the border is not one glyph. A single pass stops at
    the first character outside the set, so a space BETWEEN two border glyphs
    sealed the rest in: "| [Lady1103] |" came back as "[Lady1103]", which
    resolves as a player of its own and splits that opponent's hands in two.
    Stripping and trimming to a fixpoint costs nothing and cannot reach a
    character the single pass would have kept, because the set is unchanged --
    the ends are still the only place it looks, and still only these glyphs.
    """
    prev = None
    while prev != text:
        prev = text
        text = text.strip().strip(NAME_BORDER)
    return text


def read_seats(frame: np.ndarray, window: TableWindow) -> list[SeatRead]:
    """Read every occupied seat in one window. Returns only validated seats."""
    return drive([plan_seats(frame, window)])[0]


def plan_seats(frame: np.ndarray, window: TableWindow):
    """The seat read as an OCR plan -- see ocr.drive. Returns list[SeatRead].

    Three phases, each one OCR round: which cyan lines are really stack lines,
    then the names above the ones that are, then the action badges. They are
    rounds rather than one call because each depends on the last. Driven one
    window at a time this is three tesseract calls; driven across a frame's
    windows together it is still three.
    """
    if window.bbox is None:
        return []
    wx, wy, ww, wh = window.bbox
    win = frame[wy : wy + wh, wx : wx + ww]
    # Hero thresholds by capture scale -- see HERO_LO_SMALL.
    small = getattr(window, "scale", 1.0) < SMALL_CAPTURE_SCALE
    hero_lo = HERO_LO_SMALL if small else HERO_LO
    hero_min_frac = HERO_MIN_FRAC_SMALL if small else HERO_MIN_FRAC

    # Phase 1 -- which cyan lines are really stack lines.
    boxes, crops = [], []
    for bx, by, bw, bh in stack_candidates(win):
        pad = max(2, int(0.1 * bh))
        sc = win[max(0, by - pad) : by + bh + pad, max(0, bx - pad) : bx + bw + pad]
        if sc.size == 0:
            continue
        boxes.append((bx, by, bw, bh))
        crops.append(_prep(sc))

    accepted = []
    for box, stack_text in zip(boxes, (yield crops, "7")):
        if looks_like_stack(stack_text):
            accepted.append((box, stack_text))

    # Phase 2 -- hero detection (pixels only) and the name crops.
    pending, name_crops = [], []
    for (bx, by, bw, bh), stack_text in accepted:
        cx = bx + bw / 2
        ny0 = max(0, int(by - NAME_TOP * bh))
        ny1 = max(ny0 + 1, int(by - NAME_BOTTOM * bh))
        nx0 = max(0, int(cx - NAME_HALF_W * ww))
        nx1 = min(ww, int(cx + NAME_HALF_W * ww))
        nc = win[ny0:ny1, nx0:nx1]

        is_hero = False
        if nc.size:
            hsv = cv2.cvtColor(nc, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, np.array(hero_lo, np.uint8), np.array(HERO_HI, np.uint8))
            lo, hi = HERO_CENTRE
            nh_, nw_ = orange.shape
            centre = orange[int(nh_ * lo):int(nh_ * hi), int(nw_ * lo):int(nw_ * hi)]
            is_hero = bool(centre.size
                           and centre.mean() / 255.0 >= hero_min_frac)

        crop = None
        if nc.size:
            ink = _name_ink(nc, bh, is_hero)
            if ink is None and is_hero:
                # The hero test is a pixel vote and it is WRONG sometimes: on a
                # 1x capture 1,744 of 20,219 table reads called two seats hero
                # at once. `tracker._hero_seat` votes across frames so the
                # HAND's hero survives that, but the name does not -- a seat
                # wrongly called hero has its name read with the orange ink
                # mask, which returns the plate ring instead of the white
                # glyphs, and the chrome filter then drops the lot. Measured
                # over 152,999 table reads: a plain seat came back named 93.9%
                # of the time, a true hero 99.3%, a FALSE hero only 70.6%.
                # So when the orange mask finds nothing name-shaped, read the
                # crop again as an ordinary seat. A real hero never reaches
                # this line (the orange mask works on a real hero), so the
                # fallback costs nothing where the vote was right, and it does
                # not touch `is_hero` -- the hero vote is left exactly as it
                # was (docs/stats.md 61).
                ink = _name_ink(nc, bh, False)
            if ink is not None and ink.size:
                crop = cv2.resize(255 - ink, None, fx=4, fy=4,
                                  interpolation=cv2.INTER_CUBIC)
        pending.append(((bx, by, bw, bh), stack_text, is_hero,
                        (nx0, ny0, nx1 - nx0, ny1 - ny0), len(name_crops) if crop is not None else None))
        if crop is not None:
            name_crops.append(crop)

    names = yield name_crops, "7"

    # Phase 3 -- action badges, only for seats where one is actually painted.
    # A seat can contribute several candidate pills; they all go into the one
    # OCR call and the first that reads as an action word wins.
    badge_crops, badge_at, badge_kind = [], {}, {}
    for i, (box, _, _, _, _) in enumerate(pending):
        bx, by, bw, bh = box
        cands = _badge_crops(win, bx + bw / 2, by, bh)
        if cands:
            badge_at[i] = range(len(badge_crops), len(badge_crops) + len(cands))
            badge_crops.extend(c for c, _ in cands)
            # The biggest pill's colour is the seat's class. Taken from the
            # first candidate because _badge_crops sorts biggest first, and
            # the biggest pill is the badge rather than a flag or avatar ring.
            badge_kind[i] = cands[0][1]
    badges = yield badge_crops, "8"

    seats: list[SeatRead] = []
    for i, (box, stack_text, is_hero, nbox, name_i) in enumerate(pending):
        bx, by, bw, bh = box
        name_text = names[name_i] if name_i is not None else ""
        action, action_text = None, ""
        action_class = badge_kind.get(i)
        # Exact reads across every candidate pill first, so a damaged reading
        # of one cannot beat a clean reading of another.
        for j in badge_at.get(i, ()):
            text = badges[j]
            if not action_text:
                action_text = text
            if parse_action(text):
                action, action_text = parse_action(text), text
                break
        if action is None:
            # Then fuzzy, with the pill's colour allowed to VETO a match it
            # contradicts. See the note on match_action: distance 2 with a
            # 3-character floor took badge reads from 37.6% to 60.7% on 178
            # reads, with the colour corroborating 40 of 41 new matches.
            for j in badge_at.get(i, ()):
                hit = match_action(badges[j], action_class)
                if hit:
                    action, action_text = hit, badges[j]
                    break
        seats.append(
            SeatRead(
                anchor=(round((bx + bw / 2) / ww, 4), round((by + bh / 2) / wh, 4)),
                stack=parse_stack(stack_text),  # may be None: seat kept, value not guessed
                stack_text=stack_text,
                name=strip_name_border(name_text) or None,
                name_text=name_text,
                is_hero=is_hero,
                action=action,
                action_text=action_text,
                action_texts=[badges[j] for j in badge_at.get(i, ())],
                action_class=action_class,
                has_cards=plate_lit(win, (bx, by, bw, bh)),
                stack_box=(wx + bx, wy + by, bw, bh),
                name_box=(wx + nbox[0], wy + nbox[1], nbox[2], nbox[3]),
            )
        )
    return sorted(seats, key=lambda s: (s.anchor[1], s.anchor[0]))
