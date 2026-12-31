"""One frame -> FrameState: the four readers composed into a single state.

This module does no pixel work of its own except the pot pill. Its job is to
run windows -> title -> seats -> cards over a frame and resolve the three
things that only make sense once all four have run:

  * which ring position each detected seat occupies,
  * which cards are the board and which are somebody's hole cards,
  * which seat has the dealer button.

None of those belong to a single reader, and all three are what tracker.py
needs in order to find hand boundaries.

Nothing here invents data. A field that could not be read is None and the
reason is appended to `notes`; an unreadable region is not the same as an
absent one, and CLAUDE.md requires the difference survive into the record.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import bets as bets_mod
from . import cards as cards_mod
from . import ocr as ocr_mod
from . import occlusion as occlusion_mod
from . import seats as seats_mod
from . import title as title_mod
from . import windows as windows_mod
from .model import TableId

# --- Pot pill ----------------------------------------------------------------
# "Total Pot : 13.5 BB", centred, in a band that does not move. Measured across
# all four windows: H 20-23, S 102-255, V 137-239, and the band holds nothing
# else -- the board cards sit below it.
#
# An earlier attempt read this band with the grayscale+Otsu recipe used for
# titles and got nothing. That was a crop bug, not a hidden pill: the wider crop
# also caught the bright tops of the board cards, so Otsu chose a threshold for
# the cards and erased the dimmer amber text. Masking on the pill's own colour
# instead of thresholding brightness removes the dependency on what else is in
# the crop.
POT_BAND = (0.370, 0.420)        # fraction of window height
POT_X = (0.30, 0.70)             # fraction of window width
POT_AMBER = (((18, 90, 120), (26, 255, 255)),)
POT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[B8]{2}\s*$", re.I)

# --- Board vs hole cards ------------------------------------------------------
# Measured on frames with known cards, including a showdown with two opponents'
# hands exposed: a hole card sits 0.145-0.164 from its seat anchor, a board card
# 0.231-0.289 from the nearest seat. The threshold sits in that empty gap.
# Distance is used rather than a board band because it needs no layout table.
#
# Re-measured once cards.CORNER_TO_FACE put both detection paths on the same
# frame of reference -- before that a corner-only read sat a card's width high,
# which stretched the hole range until it touched the board range. Over 1437
# assigned cards the gap is now wide and clean: hole 0.065-0.119, board from
# 0.181 up. 0.20 was left over from the old spread and reached well past any
# real hole card; at 0.15 every one of the 512 hole cards is still kept while
# the board cards wrongly pulled into a seat halve, 18 to 9.
#
# 0.15 then turned out to reach the SHOWDOWN. When a hand ends GG slides the
# board upward, and the two chairs at the top of the ring are what it slides
# toward: over four recordings, 70 readings of a board card drifting up landed
# 0.146-0.149 from chair 4 or chair 5 and were recorded as those players' hole
# cards, which is how one card came to be in two places at once (docs/stats.md
# 57.5). The drift is visible as a trajectory -- the same card read at the same
# x, y falling 0.51 -> 0.40 over eighty frames -- but nothing has to track it:
# 0.13 separates the two populations outright. Of 17,168 hole-card readings
# only 73 sit above it and 70 of those are the drift, while the real spread
# tops out at 0.119 and 0.1237 at the 99.5th percentile.
HOLE_RADIUS = 0.13
MAX_HOLE_CARDS = 2
# Measured: the two cards of a hand sit 0.050-0.058 apart as a fraction of
# window width, board cards 0.084-0.087. The threshold goes in that gap.
PAIR_GAP = 0.070
PAIR_BAND = 0.06
BOARD_MAX = 5

# --- Seat ring ----------------------------------------------------------------
# Seat index is the ring position, counted clockwise from the bottom-centre
# chair, which in the GG client is always the hero's. It is derived from the
# angle about a fixed table centre, so it needs no per-layout coordinates and
# works for any ring size -- important, since only the 9-max ring is calibrated.
#
# It is a WITHIN-session anchor only (CLAUDE.md): it says where someone sat in
# this window, not who they are, and it is discarded once identities resolve.
RING_CENTRE = (0.50, 0.55)
# How far a detected anchor may sit from its calibrated chair and still snap to
# it. seats.py measures the ring stable to about +/-0.01; this is three times
# that, and still a third of the ~0.09 gap between neighbouring chairs.
SNAP_TOL = 0.03

# A chip label nearer the middle than this is the collected pile, not a bet.
# Measured: the pile sits at (0.50, 0.60) and the innermost seat bet at radius
# 0.19, so the gap is wide.
PILE_RADIUS = 0.09
# How far off a seat's ray a bet may sit. Chairs are ~0.70 rad apart on a
# 9-ring, so half that still cannot reach the neighbour.
BET_ANGLE_TOL = 0.35


@dataclass
class SeatState:
    seat: int
    anchor: tuple[float, float]
    # Where in the SOURCE frame this seat's text came from. Kept so evidence
    # crops can be cut later, after the tracker has decided which hands are
    # flagged -- by then the frame itself is long gone.
    stack_box: tuple[int, int, int, int] | None = None
    name_box: tuple[int, int, int, int] | None = None
    name: str | None = None
    name_text: str = ""
    stack: float | None = None
    stack_text: str = ""
    is_hero: bool = False
    is_dealer: bool = False
    action: str | None = None
    # Every candidate pill OCR'd in the badge band above this seat, in the
    # order seats.py offered them, whether or not any read as an action.
    #
    # Kept because the badge is the weakest channel in the parse -- 37.6% of
    # reads matched an action word exactly, 60.7% after fuzzy matching with
    # the pill colour as a veto -- and it is the one most likely to be
    # improved next. Without the raw strings, every such improvement means
    # decoding 42 GB of footage again: the notes hold post-CV state, so
    # `parse_action` and `match_action` were applied before anything was
    # written down and their inputs were gone. With them, the same change is
    # a `railbird rebuild`, which is a gunzip.
    action_texts: list[str] = field(default_factory=list)
    # The text of the pill that `action` was actually read from, or the first
    # candidate when none matched. A subset of action_texts, named because
    # that is the one a human is looking at when they ask why.
    action_text: str = ""
    # What the badge's COLOUR said, from seats.CLASS_*. Carried separately from
    # `action` because it is available far more often -- GG's pill colour
    # survives the rounded border that ruins the text -- and because it is a
    # FAMILY rather than an action. actions.py narrows it using context.
    action_class: str | None = None
    # Chips this seat has pushed out on the current street. Unlike the action
    # label this persists until the street is collected, so it is readable from
    # any frame in the street rather than only the one the label flashed on.
    committed: float | None = None
    # Still in the hand. None = could not be judged, which is not "folded".
    has_cards: bool | None = None
    hole_cards: list[str] = field(default_factory=list)
    hole_confidence: float | None = None
    # The card reads behind `hole_cards`, one per card: rank, suit, the
    # template score each was decided on, and where it sat. `hole_cards`
    # keeps only the strings and `hole_confidence` only their minimum, so a
    # change to how a rank or a suit is DECIDED -- a new template, a
    # different score floor, a suit hue boundary -- could not be applied to
    # an already-parsed recording. These are its inputs, written down.
    hole_reads: list[cards_mod.Card] = field(default_factory=list)


@dataclass
class TableState:
    slot: int                           # which window in the frame
    bbox: tuple[int, int, int, int] | None
    clipped: tuple[str, ...]
    title_text: str
    table: TableId | None
    max_seats: int
    layout: str                         # how max_seats was decided
    seats: list[SeatState] = field(default_factory=list)
    board: list[str] = field(default_factory=list)
    board_confidence: float | None = None
    # The card reads behind `board`, for the same reason as `hole_reads`.
    board_reads: list[cards_mod.Card] = field(default_factory=list)
    pot: float | None = None
    pot_text: str = ""
    # Chips already collected into the middle, read off the felt. Distinct
    # from `pot`, which is GG's own "Total Pot" caption.
    #
    # This said the caption includes the live bets and the pile does not. The
    # first half is WRONG, and measurably so: over 939 recorded commitments
    # across three videos, the money committed up to and including each one is
    # covered by the caption standing on its own frame only 76.9% of the time,
    # by any caption within three frames after it 79.4%, and by the hand
    # maximum 98.5%. Three frames is well past any animation, so this is not
    # lag -- GG Total Pot leaves out chips still sitting in front of players
    # until the street ends and they are swept in, same as the pile.
    #
    # The practical consequence, and the reason this matters beyond tidiness:
    # the caption is an exact statement of the money in only just AFTER a
    # street closes. actions.py asks it there and nowhere else, and anything
    # reconciling money against it must do the same.
    centre_pile: float | None = None
    dealer_seat: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def hero_seat(self) -> int | None:
        return next((s.seat for s in self.seats if s.is_hero), None)

    @property
    def unread(self) -> bool:
        """True when this frame witnessed nothing about the table.

        Two paths through `read_table` give up before reading anything -- no
        window extents, and seat anchors that sit off the calibrated ring --
        and both return a state whose board, pot and seats are all empty.
        That is not a reading of an empty table, it is the absence of a
        reading, and the difference matters because the boundary detectors in
        `tracker` take an empty board and a zero lit-seat count as positive
        evidence that a hand ended. Measured on recording A: three such
        frames mid-hand split one hand in two, the next frame resuming the
        same board, pot and button; the signature appeared three times in one
        table session alone.

        Deliberately a statement about the EVIDENCE rather than the cause. A
        table with no plates, no board and no pot tells a boundary detector
        nothing whether the reader failed or everyone stood up, so there is no
        need to tell those apart here, and no note text to match on.
        """
        return not self.seats and self.pot is None and not self.board


@dataclass
class FrameState:
    frame_index: int
    width: int
    height: int
    tables: list[TableState] = field(default_factory=list)
    # Position in the SOURCE video. A sampled index means nothing once the
    # sampling rate changes between parses; milliseconds survive that.
    t_ms: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "FrameState":
        """Rebuild from dataclasses.asdict output, for the frame-state cache."""
        d = dict(d)
        tables = []
        for t in d.pop("tables", []):
            t = dict(t)
            t["table"] = TableId(**t["table"]) if t.get("table") else None
            t["bbox"] = tuple(t["bbox"]) if t.get("bbox") else None
            t["clipped"] = tuple(t.get("clipped") or ())
            t["board_reads"] = _cards(t.get("board_reads"))
            t["seats"] = [
                SeatState(**{**s, "anchor": tuple(s["anchor"]),
                             "stack_box": tuple(s["stack_box"]) if s.get("stack_box") else None,
                             "name_box": tuple(s["name_box"]) if s.get("name_box") else None,
                             "hole_reads": _cards(s.get("hole_reads"))})
                for s in t.get("seats", [])
            ]
            tables.append(TableState(**t))
        return cls(tables=tables, **d)


def _cards(raw) -> list[cards_mod.Card]:
    """Card records from a notes line back into Cards.

    Written out by `dataclasses.asdict`, so a card arrives as a dict with
    its `rel` and `box` as lists. A Card that is already a Card is passed
    through: `from_dict` also serves the in-memory frame-state cache, where
    nothing was ever serialised.
    """
    out = []
    for c in raw or []:
        if isinstance(c, cards_mod.Card):
            out.append(c)
            continue
        c = dict(c)
        out.append(cards_mod.Card(**{**c, "rel": tuple(c["rel"]),
                                     "box": tuple(c["box"])}))
    return out


def ring_angle(rel: tuple[float, float]) -> float:
    """Angle about the table centre, 0 at the bottom-centre chair, clockwise."""
    cx, cy = RING_CENTRE
    return math.atan2(cx - rel[0], rel[1] - cy) % (2 * math.pi)


def ring_positions(layout: tuple[tuple[float, float], ...]) -> list[tuple[float, float]]:
    """A calibrated layout's chairs, clockwise from the bottom-centre one."""
    chairs = list(layout)
    angles = [ring_angle(c) for c in chairs]
    origin = min(range(len(chairs)),
                 key=lambda i: min(angles[i], 2 * math.pi - angles[i]))
    return sorted(chairs, key=lambda c: (ring_angle(c) - angles[origin]) % (2 * math.pi))


def assign_seat_indices(anchors: list[tuple[float, float]],
                        layout: tuple[tuple[float, float], ...] | None = None) -> list[int]:
    """Ring positions for the anchors given, in the order they were passed.

    Indexed from the bottom-centre chair, clockwise -- in the GG client that
    chair is always the hero's, so the hero is seat 0.

    With a calibrated layout, each anchor is SNAPPED to its chair, so the index
    names a chair and not a rank. That distinction matters: ranking the detected
    seats makes every index after a missed seat shift by one, which silently
    renames everybody at the table for that frame. Measured over 240 window
    reads, rank-based indexing put the hero somewhere other than seat 0 in 7% of
    one table's frames purely because a seat went unread.

    Without a calibrated layout, rank is the only option and is used, so an
    uncalibrated table degrades rather than failing.
    """
    if not anchors:
        return []
    if layout is not None:
        chairs = ring_positions(layout)
        snapped = []
        for a in anchors:
            best = min(range(len(chairs)), key=lambda i: math.dist(a, chairs[i]))
            snapped.append(best if math.dist(a, chairs[best]) <= SNAP_TOL else None)
        if all(i is not None for i in snapped) and len(set(snapped)) == len(snapped):
            return snapped  # type: ignore[return-value]
    angles = [ring_angle(a) for a in anchors]
    # The chair nearest bottom-centre: smallest angle to 0 measured either way.
    # It is found first and the others measured relative to IT, rather than
    # sorting on the raw angle: the bottom-centre chair sits exactly on the
    # 0/2*pi branch cut, so an anchor a thousandth to the right of centre wraps
    # to 359.9 deg and sorts last instead of first.
    origin = min(range(len(anchors)),
                 key=lambda i: min(angles[i], 2 * math.pi - angles[i]))
    rel = [(angles[i] - angles[origin]) % (2 * math.pi) for i in range(len(anchors))]
    order = sorted(range(len(anchors)), key=lambda i: rel[i])
    idx = [0] * len(anchors)
    for rank, i in enumerate(order):
        idx[i] = rank
    return idx


def read_pot(win: np.ndarray) -> tuple[float | None, str]:
    """Read the Total Pot pill. Returns (value in BB, raw text)."""
    return ocr_mod.drive([plan_pot(win)])[0]


def _together(plans: list):
    """Run independent plans of one window in shared rounds, in plan order.

    ocr.drive aligns the stages of DIFFERENT windows; this aligns independent
    reads WITHIN one, which drive cannot see inside. Used for the title and the
    first seat stage, and for the pot and the chip labels: each pair would
    otherwise cost the frame a round of its own.

    Plans need not have the same number of rounds -- one that finishes early
    simply stops contributing crops.
    """
    done: dict[int, object] = {}
    sends: list[list[str] | None] = [None] * len(plans)
    while len(done) < len(plans):
        asks, live = {}, []
        for i, plan in enumerate(plans):
            if plan is None or i in done:
                continue
            try:
                crops, psm = plan.send(sends[i])
            except StopIteration as stop:
                done[i] = stop.value
                continue
            asks[i] = (list(crops), psm)
            live.append(i)
        if not live:
            break
        # Same psm throughout, by construction: every read this serves is a
        # psm-7 single line. A mismatch would need two calls per round and is
        # not worth the machinery.
        psms = {asks[i][1] for i in live}
        assert len(psms) == 1, f"_together needs one psm, got {psms}"
        batch, spans = [], {}
        for i in live:
            spans[i] = (len(batch), len(batch) + len(asks[i][0]))
            batch.extend(asks[i][0])
        texts = yield batch, psms.pop()
        for i in live:
            lo, hi = spans[i]
            sends[i] = texts[lo:hi]
    return [done.get(i) for i in range(len(plans))]


def plan_pot(win: np.ndarray):
    """The pot read as an OCR plan -- see ocr.drive. -> (value in BB, text)."""
    wh, ww = win.shape[:2]
    y0, y1 = int(POT_BAND[0] * wh), int(POT_BAND[1] * wh)
    x0, x1 = int(POT_X[0] * ww), int(POT_X[1] * ww)
    band = win[y0:y1, x0:x1]
    if band.size == 0:
        return None, ""
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    mask = seats_mod._mask_any(hsv, POT_AMBER)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None, ""
    # The mask LOCATES the text; the OCR then runs on the unfiltered grayscale
    # inside that box. Reading the mask itself loses the antialiasing Tesseract
    # relies on and misreads digits with confidence -- measured on 14 pills, it
    # turned every "10.6" into "10.5" or "16.5". Same split as seats.py uses for
    # names: mask to find the box, OCR what is really there.
    pad = max(2, int(0.004 * ww))
    x0b, x1b = max(0, xs.min() - pad), min(band.shape[1], xs.max() + pad + 1)
    y0b, y1b = max(0, ys.min() - pad), min(band.shape[0], ys.max() + pad + 1)
    crop = cv2.cvtColor(band[y0b:y1b, x0b:x1b], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.copyMakeBorder(ink, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    text = (yield [ink], "7")[0]
    m = POT_RE.search(text)
    if not m:
        return None, text
    try:
        return float(m.group(1).replace(",", ".")), text
    except ValueError:
        return None, text


def _runs(card_list):
    """Group cards into runs of mutually adjacent cards, left to right."""
    ordered = sorted(card_list, key=lambda c: (round(c.rel[1] / PAIR_BAND), c.rel[0]))
    runs: list[list] = []
    for c in ordered:
        if (runs and abs(c.rel[1] - runs[-1][-1].rel[1]) <= PAIR_BAND
                and c.rel[0] - runs[-1][-1].rel[0] <= PAIR_GAP):
            runs[-1].append(c)
        else:
            runs.append([c])
    return runs


def split_cards(card_list, chairs: list[tuple[int, tuple[float, float]]]):
    """Split cards into (board, {seat index: cards}).

    Hole cards are assigned as a PAIR, by the pair's centroid, not card by card.
    A seat anchor is the stack line, which sits BELOW the cards, so the left
    card of a pair can be nearer the next chair round the ring than its own --
    measured on a real all-in, MaxExploit's Ac landed 0.138 from the seat to
    their left and 0.149 from their own, and the hand was split across two
    players. The pair's centroid is unambiguous: 0.144 vs 0.154.

    Grouping is by spacing, which separates cleanly: hole cards sit 0.050-0.058
    apart and board cards 0.084-0.087, both as a fraction of window width.

    `chairs` is every chair the table HAS, not only the seats that read. A seat
    whose stack failed OCR is absent from the detected set, and splitting on
    that set alone sends its exposed hole cards into the board.
    """
    board = []
    hole: dict[int, list] = {}
    for run in _runs(card_list):
        # More than two adjacent cards cannot be a holdem hand.
        if len(run) > MAX_HOLE_CARDS:
            board.extend(run)
            continue
        cx = sum(c.rel[0] for c in run) / len(run)
        cy = sum(c.rel[1] for c in run) / len(run)
        best, best_d = None, HOLE_RADIUS
        for idx, anchor in chairs:
            d = math.dist((cx, cy), anchor)
            if d < best_d:
                best, best_d = idx, d
        if best is None:
            board.extend(run)
        else:
            hole.setdefault(best, []).extend(run)
    return board, hole


def assign_bets(state: TableState, labels) -> None:
    """Attach each chip label on the felt to the seat that pushed it out.

    A bet is laid on the ray from the middle of the table toward its seat, so
    matching on RING ANGLE is what identifies the owner -- not nearest
    neighbour, which hands a bet to whichever plate happens to be closest when
    two seats sit side by side. A label close to the middle is the collected
    pile and belongs to no seat.
    """
    cx, cy = RING_CENTRE
    for label in labels:
        radius = math.dist(label.anchor, (cx, cy))
        if radius < PILE_RADIUS:
            # Keep the largest: the collected pile is a single label, and the
            # rake/jackpot captions that share the middle read smaller.
            if state.centre_pile is None or label.amount > state.centre_pile:
                state.centre_pile = label.amount
            continue
        if not state.seats:
            continue
        angle = ring_angle(label.anchor)
        seat = min(state.seats,
                   key=lambda st: _angle_gap(angle, ring_angle(st.anchor)))
        if _angle_gap(angle, ring_angle(seat.anchor)) > BET_ANGLE_TOL:
            state.notes.append(
                f"bet {label.amount:g} BB: on the felt but not aligned to a seat")
            continue
        # Two labels on one ray means one of them was misread; keep neither
        # rather than guessing which.
        if seat.committed is not None and seat.committed != label.amount:
            state.notes.append(f"seat {seat.seat}: two different bet amounts read")
            seat.committed = None
            continue
        seat.committed = label.amount


def _angle_gap(a: float, b: float) -> float:
    d = abs(a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def _off_ring(anchors: list[tuple[float, float]]) -> bool:
    """True when the anchors sit part-on, part-off every calibrated ring.

    This is the signature of a window whose EXTENTS were recovered short, not
    of an unfamiliar table. Every seat anchor is a fraction of the window
    width, so a short width slides each anchor outward by an amount that grows
    with x: the seats nearest the window's left edge still land on the ring
    while the rest do not. A layout that simply is not calibrated looks
    different -- no anchor lands on the ring at all.

    The distinction decides whether rank indexing is safe. Ranking the detected
    seats is the documented degradation for an uncalibrated table, but on a
    MIS-MEASURED 9-max table it renumbers people who were read perfectly well,
    and those seat numbers then reach the registry, where two reads of one
    opponent at two seat numbers in one session are taken for two people.

    Measured over this corpus: 651 of 652 windows matched the nine-seat ring
    outright, no window failed to snap entirely, and the single window that did
    neither was distorted -- 1 anchor of 5 still on the ring.
    """
    for layout in seats_mod.KNOWN_LAYOUTS.values():
        chairs = ring_positions(layout)
        on = sum(1 for a in anchors
                 if min(math.dist(a, c) for c in chairs) <= SNAP_TOL)
        if 0 < on < len(anchors):
            return True
    return False


def read_table(frame: np.ndarray, window: windows_mod.TableWindow, slot: int,
               title: title_mod.TitleRead | None = None) -> TableState:
    """Read one window. `title` lets read_frame hand in a title it already
    batched across the frame's windows; omitted, it is read here.
    """
    return ocr_mod.drive([plan_table(frame, window, slot, title)])[0]


def plan_table(frame: np.ndarray, window: windows_mod.TableWindow, slot: int,
               title: title_mod.TitleRead | None = None):
    """One window's read as an OCR plan -- see ocr.drive. -> TableState.

    Four rounds: the title and the first seat stage share one, the seat read's
    other two stages take one each, and the pot and the chip labels share the
    last. A frame's four windows therefore cost four tesseract calls between
    them rather than four each.

    The title is read here rather than before the drive so that it rides in an
    existing round instead of adding one of its own. `title` lets a caller
    hand in one it already has, which skips that read entirely.
    """
    # The title and the first seat stage are independent, so they go into the
    # same round -- see _together. The order of the notes below is unchanged
    # by that: nothing is appended until both have come back.
    plans = [seats_mod.plan_seats(frame, window)]
    if title is None:
        plans.insert(0, title_mod.plan_title(frame, window))
    got = yield from _together(plans)
    if title is None:
        title, seat_reads = got
    else:
        (seat_reads,) = got

    state = TableState(
        slot=slot,
        bbox=window.bbox,
        clipped=window.clipped,
        title_text=title.text,
        table=title.table_id,
        max_seats=0,
        layout="",
    )
    if window.clipped:
        state.notes.append("window: clipped at " + ", ".join(window.clipped))
    if title.table_id is None:
        state.notes.append("title: unreadable")
    if window.bbox is None:
        state.notes.append("window: no extents recovered; seats and cards not attempted")
        return state

    anchors = [s.anchor for s in seat_reads]
    state.max_seats, state.layout = seats_mod.classify_layout(anchors)
    layout = seats_mod.KNOWN_LAYOUTS.get(state.max_seats)
    if layout is None and _off_ring(anchors):
        # The window was measured short, so every position in it -- seats and
        # cards alike -- is scaled wrong. Read nothing from this frame rather
        # than renumber the table; a hand spans many frames and loses little,
        # whereas a renumbered frame corrupts identity for the whole session.
        state.max_seats, state.layout = 0, "window extents unreliable"
        state.notes.append(
            "geometry: seat anchors sit part-on, part-off the calibrated ring, "
            "so the window extents are wrong; nothing read from this frame")
        return state
    indices = assign_seat_indices(anchors, layout)
    tmp = []
    for i, sr in zip(indices, seat_reads):
        tmp.append(SeatState(
            seat=i, anchor=sr.anchor, name=sr.name, name_text=sr.name_text,
            stack=sr.stack, stack_text=sr.stack_text, is_hero=sr.is_hero,
            is_dealer=False, action=sr.action, action_text=sr.action_text,
            action_texts=list(sr.action_texts),
            action_class=sr.action_class, has_cards=sr.has_cards,
            stack_box=sr.stack_box, name_box=sr.name_box,
        ))
    state.seats = sorted(tmp, key=lambda s: s.seat)

    x, y, w, h = window.bbox
    win = frame[y:y + h, x:x + w]

    # Every chair the layout has, so that cards at an unread seat are still
    # attributed to that seat rather than leaking into the board.
    chairs = [(st.seat, st.anchor) for st in state.seats]
    layout = seats_mod.KNOWN_LAYOUTS.get(state.max_seats)
    if layout is not None:
        taken = {st.seat for st in state.seats}
        for i, anchor in enumerate(ring_positions(layout)):
            if i not in taken:
                chairs.append((i, anchor))

    stray: list[tuple[float, float]] = []
    board_cards, hole = split_cards(
        cards_mod.read_cards(frame, window, stray), chairs)
    # Rank-shaped text with no card under it. Measured on a tournament
    # leaderboard panel whose countdown read as 'Ts', '9s', '8s'... as the
    # clock ticked. The cards are already refused; this records WHY the felt
    # was unreadable, so a hand missing a board card can say what covered it.
    #
    # Only glyphs over OPEN felt count. Most strays sit ON a seat -- a badge or
    # a seat number over two face-down cards -- and mean nothing beyond that
    # seat. Over 552 window reads, 196 strays were found but only 34 were clear
    # of every chair, and restricting the note to those takes it from 98
    # windows to 20, which is the stretch the overlay was actually up for.
    anchors = [a for _, a in chairs]
    open_felt = [p for p in stray
                 if anchors and min(math.dist(p, a) for a in anchors) > HOLE_RADIUS]
    if open_felt:
        state.notes.append(
            f"felt: rank-shaped text over open felt with no card behind it "
            f"({len(open_felt)} glyphs); something is painted over the table")
    board_cards.sort(key=lambda c: c.rel[0])
    if len(board_cards) > BOARD_MAX:
        state.notes.append(f"{len(board_cards)} board cards read; kept {BOARD_MAX}")
    board_cards = board_cards[:BOARD_MAX]
    state.board = [str(c) for c in board_cards]
    state.board_reads = list(board_cards)
    if board_cards:
        state.board_confidence = min(c.confidence for c in board_cards)

    # Cards at a chair with no readable seat: record the seat as present but
    # unread rather than discarding the only thing that WAS legible about it.
    known = {st.seat for st in state.seats}
    for idx in sorted(set(hole) - known):
        anchor = next(a for i, a in chairs if i == idx)
        state.seats.append(SeatState(
            seat=idx, anchor=anchor, name=None, name_text="", stack=None,
            stack_text="", is_hero=False, is_dealer=False, action=None,
        ))
        state.notes.append(f"seat {idx}: cards visible but seat unreadable")
    state.seats.sort(key=lambda st: st.seat)

    for st in state.seats:
        got = sorted(hole.get(st.seat, []), key=lambda c: c.rel[0])
        if len(got) > MAX_HOLE_CARDS:
            state.notes.append(f"seat {st.seat}: {len(got)} hole cards read")
            got = got[:MAX_HOLE_CARDS]
        st.hole_confidence = min((c.confidence for c in got), default=None)
        st.hole_cards = [str(c) for c in got]
        st.hole_reads = list(got)

    # Why an unreadable field was unreadable. Only runs where something failed,
    # so it costs nothing on a clean table.
    for st in state.seats:
        for box, field in ((st.name_box, "name"), (st.stack_box, "stack")):
            value = st.name if field == "name" else st.stack
            if value is not None or not box:
                continue
            bx, by, bw, bh = box
            found = occlusion_mod.classify(frame[by:by + bh, bx:bx + bw])
            if found is None:
                continue
            state.notes.append(f"seat {st.seat}: {field} blocked by {found.cause}")
            # A badge over the name costs the name but still tells us the
            # action it was painted there to announce.
            if found.action and st.action is None:
                st.action = found.action

    # Pot and chip labels are each one round, so they are driven side by side
    # and share it. Both read the felt of a window that has already been
    # segmented, so neither depends on the other.
    (state.pot, state.pot_text), labels = yield from _together(
        [plan_pot(win), bets_mod.plan_labels(win)])
    if state.pot is None:
        state.notes.append("pot: unreadable")

    assign_bets(state, labels)

    found = seats_mod.find_dealer(win)
    if found is None:
        # The dealing animation slides a card back over the disc. That is an
        # occlusion, not an absent button, and it is recorded as one.
        state.notes.append("dealer button: not visible")
    elif not state.seats:
        state.notes.append("dealer button: found but no seats to attach it to")
    else:
        rel, _ = found
        near = min(state.seats, key=lambda s: math.dist(rel, s.anchor))
        near.is_dealer = True
        state.dealer_seat = near.seat
    return state


def read_frame(frame: np.ndarray, frame_index: int, *,
               green_v_min: int = 80, red_v_min: int = 100) -> FrameState:
    """Read every table window visible in one frame.

    The two V floors are below the values CLAUDE.md documents, because those
    were measured on bright 2x footage and reject every unfocused window on a
    dim or 1x capture. See GREEN_V_MIN and RED_V_MIN in windows.py.
    """
    return read_frames([(frame, frame_index)], green_v_min=green_v_min,
                       red_v_min=red_v_min)[0]


def read_frames(frames: list[tuple[np.ndarray, int]], *,
                green_v_min: int = 80, red_v_min: int = 100) -> list[FrameState]:
    """Read SEVERAL frames, with all of their windows driven in lockstep.

    A tesseract call costs about 75ms before it has read a pixel and about 4ms
    per crop after, and a frame's read has four dependent rounds -- so one
    frame at a time pays 300ms of pure startup for roughly 290ms of reading.
    The rounds of two frames are not dependent on each other at all, so the
    whole batch's windows go into one set of four calls: eight frames pay the
    same 300ms between them, not 2.4s.

    This is only worth anything alongside ocr's crop cache. Batching makes the
    calls bigger, and the cache is what keeps them from getting bigger in
    proportion -- most of what a later frame in the batch asks for has already
    been read for an earlier one.

    Frames come back in the order they were given, each with its windows in
    the same slot order as a one-at-a-time read would have found them.
    """
    states: list[FrameState] = []
    plans, owner = [], []
    for frame, frame_index in frames:
        h, w = frame.shape[:2]
        state = FrameState(frame_index=frame_index, width=w, height=h)
        found = windows_mod.detect_windows(frame, green_v_min=green_v_min,
                                           red_v_min=red_v_min)
        # Reading order, top row then bottom. Banded on y because two windows in
        # the same row sit a few pixels apart vertically and a raw y sort
        # interleaves them, which would make the slot number jump between
        # frames.
        band = max(1, int(0.05 * h))
        found.sort(key=lambda win: (win.lights[0][1] // band, win.lights[0][0]))
        states.append(state)
        for slot, win in enumerate(found):
            plans.append(plan_table(frame, win, slot))
            owner.append(len(states) - 1)
    # Titles first, for the whole frame at once: see title.read_titles. Every
    # window's strip goes through one tesseract call, and an unchanged strip
    # goes through none.
    # Every window's read is driven in lockstep, so each stage of it costs the
    # batch one tesseract call rather than one per window per frame. See
    # ocr.drive.
    for i, table in zip(owner, ocr_mod.drive(plans)):
        states[i].tables.append(table)
    return states
