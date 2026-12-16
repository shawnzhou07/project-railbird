"""Hand record data model.

This is the shape of one line of the canonical JSONL artifact. It is the
source of truth; the SQLite database is derived from it and is disposable.

Every extracted field carries a confidence, because every field came from a
pixel region and some of them are wrong. Fields that could not be read are
None -- never a plausible-looking guess.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

SCHEMA_VERSION = 2

Validity = Literal["ok", "partial", "invalid"]
Street = Literal["preflop", "flop", "turn", "river"]
ActionKind = Literal["fold", "check", "call", "bet", "raise", "allin", "post", "ante"]


@dataclass
class TableId:
    """Identity of a table, parsed from its title bar.

    table_no stays a string: the UI zero-pads it ("Purple 08"), and int()
    would make 08 and 8 different tables.
    """

    game: str
    pool: str
    table_no: str
    sb: float
    bb: float
    ante: float | None
    bracket_n: int | None = None

    def key(self) -> str:
        """The identity string. Deliberately excludes bracket_n.

        CLAUDE.md reads the "[9]" in the title as max_seats and puts it in this
        key. Measured over 60 frames it is not constant while a table stays
        open -- Purple 01 showed [9] 48 times and [10] 12 times, and the [10]
        really is rendered, it is not OCR noise. Keying identity on a value
        that moves would split one table into several table sessions, which
        breaks the deterministic hand IDs that hang off the session.

        Capacity is therefore taken from the seat-ring geometry instead (see
        seats.classify_layout) and lives on the hand, not on the identity.
        bracket_n is kept as an observation.
        """
        ante = "" if self.ante is None else f"{self.ante:g}"
        return f"{self.game}|{self.pool}|{self.table_no}|{self.sb:g}|{self.bb:g}|{ante}"


@dataclass
class Occlusion:
    """A region that could not be read, and what it cost."""

    frame_start: int
    frame_end: int
    region: str              # e.g. "seat:4", "board", "pot"
    cause: str | None = None # e.g. "dialog", "window-overlap", "cursor"
    cost: str | None = None  # what became unknowable, in words
    # Which USE of the record this breaks, from the closed set in tracker.BREAKS.
    # `cost` says what was lost; this says who should care. A hand is only
    # demoted below `ok` by a fault that breaks the record itself or its
    # actions -- a missing hole card does not make the betting untrustworthy,
    # and excluding the hand for one biases the very denominators the
    # occlusion rule exists to protect.
    breaks: str | None = None


@dataclass
class Evidence:
    """A cropped source image, kept because the video gets deleted."""

    path: str                # relative to out/evidence/
    frame: int
    region: str
    field: str               # which record field it backs


@dataclass
class Seat:
    seat: int
    name_raw: str | None = None       # OCR as read; NEVER cleaned in place
    name_confidence: float | None = None
    player_id: str | None = None      # resolved later; None until then
    stack: float | None = None
    stack_confidence: float | None = None
    hole_cards: list[str] | None = None   # ["As", "Kd"]; None if unknown
    is_hero: bool = False
    # Three states, not two. A player who sits down mid-orbit is seated but is
    # NOT dealt in until the blinds reach them, and counting that as a fold
    # would put a hand in their VPIP/PFR denominator that they were never
    # offered. So:
    #   dealt_in False -> seated, waiting for the blinds; not in the hand
    #   dealt_in True, has_cards False -> dealt in and folded
    #   dealt_in True, has_cards True  -> dealt in and still holding cards
    #   dealt_in True, has_cards None  -> dealt in; the plate was never judged
    # dealt_in is None when it cannot be told: if the hand's start was not
    # observed, a player who folded before the first frame looks exactly like
    # one who was never dealt in.
    dealt_in: bool | None = None
    # THREE states, like dealt_in and the saw_* flags, and for the same
    # reason. This defaulted to True, so a seat whose plate was never judged
    # was recorded as still holding cards -- absence of evidence written down
    # as presence. Measured on the corpus that produced 36 clean hands in
    # which all NINE players were still in at the end, which no hand of poker
    # ends like, and it defeated every rules-based completeness check: "folds
    # plus survivors equals players dealt" cannot be tested when a survivor
    # is the default.
    #
    # seats.SeatRead.has_cards has always been bool | None; the unknown was
    # being discarded one layer up.
    has_cards: bool | None = None
    is_dealer: bool = False
    # Gate B (docs/stats.md): did this seat still hold cards when each street
    # came down. Three states like dealt_in -- None means the street could not
    # be observed for this seat, and must never be read as "no". Coercing an
    # unobserved street to 0 is the bias CLAUDE.md warns about: it would count
    # a street nobody watched as one the player folded before.
    #
    # Presence needs no action ORDER, which is why these are available now
    # while most of the battery is not: a frame showing three board cards says
    # who was still in on the flop without saying who bet first.
    saw_flop: bool | None = None
    saw_turn: bool | None = None
    saw_river: bool | None = None
    saw_showdown: bool | None = None


@dataclass
class Action:
    street: Street
    seq: int
    seat: int
    kind: ActionKind
    amount: float | None = None
    frame: int | None = None
    t_ms: int | None = None
    # At 1fps this is +/-500ms, which is useless for snap-vs-tank. It is
    # stored explicitly so that fact is visible rather than implied.
    t_uncertainty_ms: int | None = None
    confidence: float | None = None
    # How this action's place in the betting was arrived at, from the closed
    # set in actions.ORDER_*. `seq` always holds SOME order; this says whether
    # to believe it.
    #
    #   witnessed  alone in its sampled frame, so nothing could be confused
    #              with it
    #   inferred   shared the frame with others and the clockwise walk from
    #              the button put them in the one order the rules allow
    #   ambiguous  shared the frame with a bet or raise, so a lap boundary may
    #              fall inside it and this seat might have been responding
    #              rather than acting first
    #   deduced    never observed at all. The street closed with this seat
    #              still holding cards, so the rules say it checked or called;
    #              the walk only says where in the round it goes
    #   None       no trustworthy button, so no cycle and no order at all
    #
    # A stat that turns on who the aggressor was -- CBet, donk, float, 3bet --
    # must filter on this rather than reading `seq` and hoping. Collapsing
    # these to "ordered" would bury a coin flip inside a denominator.
    #
    # MEASURED, and the stamps are not interchangeable. One video decoded once
    # at 8 fps, with the 2 fps view taken as every fourth state of it, so
    # nothing but the sampling rate differs: actions that share a frame at
    # 2 fps mostly fall in separate frames at 8 fps, where each is witnessed.
    # Agreement on the ordered PAIRS the two parses share, 35 matched hands:
    #
    #     witnessed   364/367 = 99.2%   95% CI 98-100%
    #     inferred     21/24  = 87.5%   95% CI 69-96%
    #     deduced      10/10  =  100%   95% CI 72-100%
    #     ambiguous     6/6   =  100%   95% CI 61-100%
    #     None         56/63  = 88.9%   95% CI 79-95%
    #
    # So the clockwise walk is wrong about one ordered pair in eight when it
    # has to order a shared frame, against one in a hundred when the order was
    # actually seen. Two honest caveats: the 8 fps parse is a better-sampled
    # parse of the same pixels and not ground truth -- it disagrees with the
    # 2 fps one on three pairs BOTH call witnessed, so some of the misses are
    # its own -- and the inferred bucket is 24 pairs on one video, which is
    # what the interval is saying.
    #
    # Raising the sampling rate removes the doubt rather than reducing it: at
    # 8 fps every preflop action on that video is witnessed or unordered, with
    # no inferred and no ambiguous at all (142 and 14 of 156), against 120
    # witnessed, 14 inferred, 9 ambiguous at 2 fps. It buys no extra hands
    # though -- hands clearing all of Gate A went 5 at 2 fps to 6 at 8 fps,
    # inside the noise of 18-21 clean hands -- because what gates them is
    # completeness and the button, not the rate.
    order: str | None = None


# Preflop money, read from stack sizes instead of action badges. The channel,
# its measured accuracy and what it cannot see are documented in
# commitments.py; these are just the record it writes.
#
# Kept apart from `actions` on purpose. Both describe the same betting and
# they are independent witnesses to it -- the badge channel witnesses intent
# and misses most of it, this one witnesses money and cannot tell a call from
# a raise. A stat has to say which one it rests on, so neither overwrites the
# other and `Hand.commitments` sits beside `Hand.actions` rather than inside
# it.
@dataclass
class Step:
    """One rise in a seat's commitment, and the frame it was first seen at.

    `amount` is the seat's CUMULATIVE commitment after the step, in big
    blinds, measured the same way `SeatCommitment.amount` is -- as a fall
    from the stack this seat opened the street with, so the blinds a seat
    posted before the span opened are not in it.

    This is the whole betting path rather than its endpoint, and it is what
    names a raiser. A commitment level is created by whoever arrives at it
    FIRST: a caller cannot reach a level before the raise that set it exists.
    Keeping only the final total loses every level somebody later moved up
    off -- open to 3, get 3bet to 10, call, and the 3 is gone along with the
    only evidence of who opened (docs/stats.md 11.1).
    """

    frame: int
    amount: float


@dataclass
class SeatCommitment:
    """What one seat put in preflop, and when it finished putting it in."""

    seat: int
    amount: float                 # BB
    rung: int = 0                 # 0 = at or below one big blind
    settled_frame: int | None = None
    frames_read: int = 0
    # True when the raw series contained a rise a stack cannot make, so this
    # seat's amount rests on the filter having picked the right value. Kept
    # per seat because it is the honest per-field confidence the architecture
    # asks for, not a hand-level average.
    repaired: bool = False
    # The levels this seat passed through, earliest first. The last one is
    # `amount` by construction; a seat that put its money in with one call
    # has a single step. Empty on a record parsed before the trajectory was
    # kept, which is why every reader of it falls back to the totals.
    steps: list[Step] = field(default_factory=list)
    # --- diagnostics, recorded and not acted on (see commitments.reconstruct)
    # The largest chip amount read on the felt in FRONT of this seat during
    # the span, and how many frames gave one. An independent reading of the
    # same quantity `amount` estimates: bets.py reads the white "N BB" label
    # beside the seat, which shares no pixels with the stack text. Unlike
    # `amount` it includes any blind this seat posted before the span opened.
    # None means the label was never read, which is not "the seat bet
    # nothing".
    chips: float | None = None
    chips_reads: int = 0
    # Reads at or below BLANK -- an empty plate, not a short stack -- and
    # the commitment measured over the reads BEFORE the first of them. A
    # seat that stands up has its plate collapse to nothing and the fall is
    # read as a shove; what it actually put in is what it put in while it
    # still had chips in front of it. Distinct from `amount_live`, which
    # cuts at the plate going dark and was measured to cost more hands than
    # it wins when applied to every seat: this one applies only to a seat
    # whose stack was read EMPTY, which is a thing a stack cannot be while
    # the seat is still playing.
    blank_reads: int = 0
    amount_before_blank: float | None = None
    # The first RISE a later read corroborates, and the commitment measured
    # over the reads before it. A stack cannot grow while a hand is being
    # played, so a rise that two reads agree on is not noise -- it is a pot
    # being awarded, which means the record spans a hand boundary and the
    # falls after it belong to the hand that followed. `repaired` already
    # says a rise was seen somewhere, but it fires on a single misread frame
    # too, which is why it sits on 40% of hands that reconcile; this one
    # asks for the rise to be held. MEASURED: a rise somewhere sits on 77%
    # of overshooting hands against 40% reconciling and 23% short -- the
    # strongest discriminator found, hence the sharper question.
    rise_frame: int | None = None
    rise_reads: int = 0
    amount_before_rise: float | None = None
    # The shape of the raw series `amount` came out of: the first read, the
    # last one, and how many reads agree with the FLOOR -- the lowest value
    # the monotone walk settled on, which is `opening_read - amount`.
    # `monotone` keeps a running minimum and discards everything above it,
    # so one read low enough to survive the spike filter sets the floor and
    # throws away every genuine value after it. A floor one or two reads
    # support, with later reads far above it, is that; a floor dozens of
    # reads support is a stack that really fell.
    opening_read: float | None = None
    last_read: float | None = None
    floor_support: int = 0
    # `amount` recomputed over the reads up to the last frame this seat was
    # SEEN holding cards. A seat that stands up or sits out mid-hand has its
    # plate collapse to zero, which the stack channel reads as a shove, and
    # the collapse happens after the cards are gone. None when the plate was
    # never judged, so there is nothing to cut at.
    amount_live: float | None = None
    live_reads: int = 0


@dataclass
class SeatCheck:
    """One seat positively SEEN taking no action on a betting round.

    The money channel measures a FALL, so a seat that puts nothing in leaves
    no trace in `Commitments.seats` at all -- and neither does a seat whose
    stack was never read. On a round where somebody bet those two are told
    apart by the pot caption: a missed fall makes the sum miss the caption and
    the round is refused. On a round where NOBODY bet the caption difference
    is zero, every seat reads zero, and the arithmetic has nothing to bite on.
    That is the one check a replayed round cannot witness, and it is the whole
    of what still blocks the aggression frequencies (docs/stats.md 22, 26.5).

    This is the independent witness for it, and it is three observations of
    one thing rather than an inference from the money:

      ``badge``  GG painted an AMBER action pill over this seat during the
                 round. Amber is the passive family -- check, call or post
                 (seats.CLASS_PASSIVE) -- and the colour survives the rounded
                 border that ruins the word, so it is present on far more
                 seat-frames than the text. On a round where nothing was bet
                 there is nothing to call and nothing to post, so amber can
                 only be a check.
      ``money``  the seat's stack was READ on at least CHECK_MIN_READS frames
                 of the round and never fell, and it still had chips. That is
                 the difference between a flat stack and a missing one, and it
                 is the observation whose absence the whole problem is.
      ``both``   both of the above.

    A seat is only listed if its plate was also SEEN holding cards, so a seat
    that was never dealt in or had already folded is never witnessed checking.
    """

    seat: int
    basis: str
    frames_read: int = 0


@dataclass
class RungRaiser:
    """Who put one rung of the preflop ladder up.

    rung_index 0 is the open, 1 the 3bet, 2 the 4bet, and so on -- counted
    over VOLUNTARY rungs only, so a limped pot contributes none. `seat` is
    None when the rung was shared and the sampled frames cannot say who got
    there first, which is the one case this inference cannot resolve.
    """

    rung_index: int
    amount: float
    seat: int | None = None
    basis: str | None = None


@dataclass
class Commitments:
    """Every seat's preflop commitment, and whether the pot agrees.

    `trusted` is the only thing a caller should gate on. It is not a
    confidence score: the summed commitments either agree with an
    independently-read pot caption or they do not, and when they do not, one
    seat's number is wrong and there is no way to tell which.
    """

    seats: list[SeatCommitment] = field(default_factory=list)
    dead: float = 0.0             # BB: blinds plus every seat's ante
    # What the caption held at the deal, where the deal was visible in one.
    # The record opens on the PREVIOUS hand's sweep, so this is also where
    # this hand's frames start; `pre_deal_frames` is how many were dropped.
    # None means no caption stood at the dead money and `dead` was used
    # instead -- the whole span is then kept, as it was before.
    pot_base: float | None = None
    deal_frame: int | None = None
    pre_deal_frames: int = 0
    pot_target: float | None = None
    pot_source: str | None = None
    # 10 or 100 where the caption had lost a decimal point and `pot_target`
    # is the repaired reading. See commitments._decimal_slip.
    pot_slip: int | None = None
    # The seat whose uncorroborated first stack read was dropped because the
    # pot agreed with the reading without it. See commitments._repair.
    opening_repaired: int | None = None
    # The seats that were in for more than the pot ever held and were put
    # back to a level they were seen at. See commitments._cap. `capped_seat`
    # is the first of them, kept because one is the common case.
    capped_seat: int | None = None
    capped_seats: list[int] = field(default_factory=list)
    # Dealt seats the money channel could not measure at all: fewer than two
    # stack reads inside the span, so no fall could be seen whatever they
    # did. Distinct from a seat read repeatedly and seen to put nothing in,
    # which is a fact about the hand rather than a hole in the reading, and
    # distinct again from a seat with no SeatCommitment -- most seats fold
    # preflop having committed nothing, and that is not a miss.
    unread: list[int] = field(default_factory=list)
    # How much every dealt seat's stack fell BEFORE the located deal, summed.
    # That money is attributed to the hand before, which is the whole point
    # of locating the deal -- but a deal located one frame late takes this
    # hand's first action with it, and the hand then comes up short by
    # exactly that. Recorded so the two cases can be told apart.
    pre_deal_fall: float = 0.0
    # The captions standing in this record BEFORE the located deal, largest
    # first. Those frames belong to the hand before -- which is the point:
    # a record runs sweep to sweep, so the pot being AWARDED to the previous
    # hand is captioned here and nowhere in that hand's own record. A hand
    # that ended preflop and never saw its own award caption is checked
    # against the dead money alone, and then every seat that paid anything
    # looks impossible. Recorded so that case can be told apart from a
    # genuine overshoot, and so the award can be looked for where it is.
    pre_deal_pots: list[float] = field(default_factory=list)
    # Seats read still holding cards on the first frame that shows a board.
    # Not a reading of the money: it is a constraint ON it. A seat that sees
    # the flop has matched the last preflop level by the rules of the game,
    # whatever its stack was read to do, so a seat in here with no
    # commitment is money the channel missed rather than money nobody put
    # in. Empty on a hand that never reached a flop.
    at_flop: list[int] = field(default_factory=list)
    # Dealt seats whose FIRST stack read lands well after the span opens.
    # The fall is measured from a seat's first read, so a seat first read
    # once its chips are already out shows no fall at all: it is counted as
    # having put nothing in, its series is clean, and `unread` does not name
    # it because it was read plenty -- just late. The hand is then short by
    # that seat's whole commitment, and nothing else about it looks wrong.
    late_open: list[int] = field(default_factory=list)
    # Seats in for more than the pot ever held, recorded whether or not
    # `_cap` managed to put them back. `capped_seats` names only the ones a
    # repair succeeded on, so without this there is no way to ask why the
    # overshooting hands were refused.
    over_seats: list[int] = field(default_factory=list)
    # How many frames of this record show a three-card board, and the most
    # board cards it ever showed. A hand checked against "the caption on the
    # first frame showing a flop" is checked against a street this record
    # may have joined LATE: if the flop's betting was already swept when the
    # first flop frame was read, that caption holds flop money as well as
    # preflop money, the target is too high by a whole street, and the hand
    # comes up short by about the size of the pot it is being checked
    # against. A record that holds only a frame or two of flop is the shape
    # that says so.
    flop_frames: int = 0
    board_max: int = 0
    gap: float | None = None      # pot_target - (pot_base or dead) - total
    trusted: bool = False
    raises: int = 0               # voluntary rungs above one big blind
    aggressor_seat: int | None = None
    aggressor_basis: str | None = None
    raisers: list[RungRaiser] = field(default_factory=list)
    # Which betting round this is. "preflop" for the one that hangs off
    # `Hand.commitments`; the later streets live in `Hand.street_commitments`
    # and carry their own name, because what reconciles them is a DIFFERENCE
    # of pot captions rather than the caption itself.
    street: str = "preflop"
    # Seats seen taking no action on this round -- the witness that separates
    # a check from a stack nobody read. See SeatCheck, and `db/post._checks`
    # for what it unblocks. Empty on an artifact written before it was kept,
    # which is why every reader treats an absent witness as "not witnessed"
    # rather than as "did not check".
    checks: list[SeatCheck] = field(default_factory=list)
    note: str = ""

    def checked(self, seat: int) -> SeatCheck | None:
        for c in self.checks:
            if c.seat == seat:
                return c
        return None

    @property
    def total(self) -> float:
        return sum(s.amount for s in self.seats)

    def amount(self, seat: int) -> float | None:
        for s in self.seats:
            if s.seat == seat:
                return s.amount
        return None

@dataclass
class SeatNet:
    """One seat's chips in minus chips out over a hand, in big blinds.

    The change in its opening stack between this hand and the next one at the
    same table. This is PT3's `amount won` -- net, blinds included -- not the
    pot and not a share of it. `confidence` is the weaker of the two stack
    reads it is a difference of.
    """

    seat: int
    net: float
    confidence: float | None = None


@dataclass
class PotResult:
    """Who the money says won this hand. See railbird/pots.py.

    `trusted` is the only thing a caller should gate on, and it means the
    same as `Commitments.trusted` does: the nets conserve against an
    independently-read pot caption. When they do not, one stack read is wrong
    and nothing says which, so the hand names no winner at all rather than a
    probable one.

    `margin_bb` is how large a rise had to be for its sign to be beyond the
    blind-phase ambiguity -- a hand whose whole pot is smaller than that
    cannot be attributed and is refused, which is why a walked blind never
    appears here.
    """

    nets: list[SeatNet] = field(default_factory=list)
    winner_seats: list[int] = field(default_factory=list)
    margin_bb: float = 0.0
    unreadable_seats: list[int] = field(default_factory=list)
    trusted: bool = False
    basis: str = ""

    def net(self, seat: int) -> float | None:
        for n in self.nets:
            if n.seat == seat:
                return n.net
        return None


@dataclass
class Hand:
    hand_id: str
    video_id: str
    table_session_id: str
    table: TableId
    frame_start: int
    frame_end: int
    # Where the hand sits in the SOURCE video, in milliseconds. CLAUDE.md's
    # schema sketch asks for "start/end frame + time" and only the frame was
    # there. The frame index counts SAMPLED frames, so it is not comparable
    # between two parses at different --fps and cannot answer "when did this
    # happen" at all; t_ms can, and it is what a session list is ordered by.
    t_start_ms: int | None = None
    t_end_ms: int | None = None
    # Where this hand sits in its table session, counting from 1. The ORDER
    # was always implicit -- hands come out of the tracker in the order they
    # were played, and `pots.attribute` reads that adjacency as contiguity at
    # the table -- but nothing recorded it, so every later reader had to
    # re-derive it from `t_start_ms` and hope the artifact had not been
    # re-sorted on the way. It is written down because two things depend on
    # it being right: the money a hand paid out is read from the NEXT hand's
    # opening stacks, and the button advances by one seat per hand, which is
    # how `_audit_buttons` checks a button at all.
    hand_no: int | None = None
    validity: Validity = "ok"
    confidence: float | None = None
    max_seats: int | None = None     # from seat-ring geometry, not from "[N]"
    hero_seat: int | None = None
    button_seat: int | None = None
    seats: list[Seat] = field(default_factory=list)
    board: list[str] = field(default_factory=list)   # up to 5, in order
    pot: float | None = None
    actions: list[Action] = field(default_factory=list)
    occlusions: list[Occlusion] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    # None when the channel could not run at all (too few preflop frames, no
    # dealt ring). Present but `trusted` False when it ran and the pot
    # refused the answer, which is a different thing and worth keeping: it
    # says the hand was looked at and the money did not add up.
    commitments: Commitments | None = None
    # Who won, from the next hand's stacks (railbird/pots.py). None on the
    # last hand of a table session, which has no successor to be paid in, and
    # present but `trusted` False where the stacks did not conserve -- the
    # same distinction `commitments` draws between "could not run" and "ran
    # and the money refused the answer".
    pot_result: PotResult | None = None
    # The same money channel on the streets after preflop, one entry per
    # street reached, in order. Empty where the hand ended preflop or the
    # record was parsed before the channel ran postflop. These need no button
    # and no position: a postflop street opens with nobody owing anything, so
    # a seat's stack fall IS its commitment.
    street_commitments: list[Commitments] = field(default_factory=list)
    parser_version: str | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Hand":
        d = dict(d)
        d["table"] = _fit(TableId, d["table"])
        d["seats"] = [_fit(Seat, s) for s in d.get("seats", [])]
        d["actions"] = [_fit(Action, a) for a in d.get("actions", [])]
        d["occlusions"] = [_fit(Occlusion, o) for o in d.get("occlusions", [])]
        d["evidence"] = [_fit(Evidence, e) for e in d.get("evidence", [])]
        d["street_commitments"] = [_commitments(x)
                                   for x in d.get("street_commitments", [])]
        if d.get("commitments"):
            cm = dict(d["commitments"])
            cm["seats"] = [_seat_commitment(x) for x in cm.get("seats", [])]
            cm["raisers"] = [_fit(RungRaiser, x) for x in cm.get("raisers", [])]
            cm["checks"] = [_fit(SeatCheck, x) for x in cm.get("checks", [])]
            d["commitments"] = _fit(Commitments, cm)
        else:
            d["commitments"] = None
        if d.get("pot_result"):
            pr = dict(d["pot_result"])
            pr["nets"] = [_fit(SeatNet, x) for x in pr.get("nets", [])]
            d["pot_result"] = _fit(PotResult, pr)
        else:
            d["pot_result"] = None
        return _fit(cls, d)


def _fit(cls, d: dict[str, Any]):
    """Build a record from a dict, ignoring fields this class no longer has.

    Layer 1 is canonical and layer 2 is rebuilt from it, which means artifacts
    are routinely replayed by code that has moved on since they were written
    -- that is the whole point of keeping the JSONL. A field the model has
    since dropped must therefore not refuse the record: measured on the real
    corpus, every one of the ten artifacts in the data directory failed to
    load at all because `Commitments` once carried a `basis` the model no
    longer declares, along with `build_version` and `ingest_version`, none of
    which any flag reads. A re-parse would have fixed it, at the cost of
    re-running the CV over sixty gigabytes of video to recover nothing.

    Unknown fields are dropped rather than kept: they are provenance from an
    older writer, and a reader that cannot name a field cannot use it either.
    A field that IS declared and missing from the dict still takes the
    dataclass default, and a REQUIRED field still missing still raises --
    this loosens the writer's vocabulary, not the record's shape.
    """
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def _commitments(d: dict[str, Any]) -> Commitments:
    """One street's commitments, tolerantly, like the preflop ones above."""
    d = dict(d)
    d["seats"] = [_seat_commitment(x) for x in d.get("seats", [])]
    d["raisers"] = [_fit(RungRaiser, x) for x in d.get("raisers", [])]
    d["checks"] = [_fit(SeatCheck, x) for x in d.get("checks", [])]
    return _fit(Commitments, d)


def _seat_commitment(d: dict[str, Any]) -> SeatCommitment:
    d = dict(d)
    d["steps"] = [_fit(Step, x) for x in d.get("steps", [])]
    return _fit(SeatCommitment, d)


def table_session_id(video_id: str, table: TableId, frame_start: int) -> str:
    """Identity of one contiguous span of a table being visible.

    Rejoining the same table later in a recording is a NEW session: stacks,
    seating and opponents have all moved on. Hence frame_start in the key.
    """
    return _digest(video_id, table.key(), str(frame_start))


def hand_id(video_id: str, table_session: str, frame_start: int) -> str:
    """Deterministic: the same parse of the same video yields the same id,
    so re-parses diff cleanly instead of looking like all-new hands."""
    return _digest(video_id, table_session, str(frame_start))


def _digest(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]
