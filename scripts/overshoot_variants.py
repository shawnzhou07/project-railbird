"""Score the two candidate repairs for the pot overshoot, on stored notes.

The overshoot is the biggest single block on every preflop statistic: seats'
commitments sum to far MORE than the pot caption, `commitments.trusted` is
False, and the hand scores nobody. The cause is known and shawn named it --
a seat standing up or sitting out mid-hand has its plate collapse to zero,
and the stack channel reads that fall as a ~200 BB shove.

`commitments._cap` already puts back a seat that is in for more than the
whole pot. It cannot see a seat that leaves with a 30 BB stack in a hand
whose pot reached 40, and it only ever fires when the pot then agrees
uniquely. Two witnesses in the same frames can speak without the pot:

  chips   the white "N BB" label bets.py reads on the felt in FRONT of the
          seat (SeatCommitment.chips). An independent reading of the money
          this seat pushed out, sharing no pixels with the stack text, and a
          CEILING on the fall -- it includes any blind posted before the span.
  live    the commitment measured only up to the last frame the plate was
          seen holding cards (SeatCommitment.amount_live). A seat cannot put
          chips in after its cards are gone, and the collapse comes after.

Which of them is worth shipping is an empirical question: both are free when
they fire and both cost real money when the underlying read is missing. This
scores them, read-only, over the per-frame notes -- no video, no re-parse, no
artifact or database written:

    python scripts/overshoot_variants.py ~/railbird-data/out/*.notes.jsonl.gz

Both populations -- the flag-free hands and all of them -- come out of
one walk, because replaying the notes is the whole cost of the run.

"newly reconciles" is a LOWER bound: the variants are applied to the
commitments as recorded, and `_cap`, `_repair` and the decimal-slip check are
not re-run over the result, so a hand a variant brings within reach of one of
those is not counted here.
"""
import argparse
import collections
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.commitments import (POT_SLACK, RUNG_TOL,
                                  TARGET_FINAL as AWARD_CAPTION,
                                  TARGET_FLOP as FLOP_CAPTION)
from railbird.replay import Report, iter_states
from railbird.tracker import track


def variants(seat, over=()):
    """This seat's amount under each repair."""
    base = seat.amount
    chips = base
    if seat.chips is not None and base > seat.chips + POT_SLACK:
        chips = seat.chips
    live = base if seat.amount_live is None else seat.amount_live
    both = min(chips, live)
    blank = base if seat.amount_before_blank is None else \
        seat.amount_before_blank
    net = base
    if seat.opening_read is not None and seat.last_read is not None:
        net = max(0.0, seat.opening_read - seat.last_read)
    settled = base if seat.floor_support >= 2 else net
    cut = base if seat.amount_before_rise is None else seat.amount_before_rise
    return {"as read": base, "chips": chips, "live": live, "both": both,
            "blank": blank,
            "blank-over": blank if seat.seat in over else base,
            "net": net, "settled": settled, "cut": cut,
            "cut-over": cut if seat.seat in over else base}


REASONS = (
    ("no level it was seen at reconciles", "one impossible seat, no level fits"),
    ("which is a hand this channel misread", "three or more impossible seats"),
    ("commitments miss the pot", "no seat is impossible; the sum is just high"),
    ("fewer than two preflop frames", "too few frames"),
    ("no pot caption", "no caption"),
)


def _whose(shape, floor, seat, seats) -> None:
    """What ELSE in this hand reads like the floor this seat fell to.

    The stack text is cyan and validated by its "N BB" suffix, so the floor
    is a real stack line somebody's plate was painted with -- the question
    is whose. A seat read as its NEIGHBOUR's stack would hold a wrong value
    steadily for as long as the mix-up lasted and jump back when it ended,
    which is the shape the series actually have: the floor is backed by
    four or more reads on 55% of them and something above it comes later on
    44%.
    """
    near = lambda a, b: a and b and abs(a - b) <= max(0.25, 0.01 * b)
    others = [o for o in seats if o.seat != seat.seat]
    shape["the floor is another seat's opening stack"] += any(
        near(floor, o.opening_read) for o in others)
    shape["the floor is another seat's last read"] += any(
        near(floor, o.last_read) for o in others)
    shape["the floor is what this seat's chips were read at"] += bool(
        near(floor, seat.chips))
    shape["the floor is a level another seat stands on"] += any(
        near(floor, o.amount) for o in others)
    # And the sharper version of the same question. "Some other seat" is
    # weak evidence with eight others to choose from, so ask whether it is
    # the seat NEXT to this one, which is what a misregistered window would
    # produce: every plate read one chair along.
    order = sorted(o.seat for o in seats)
    i = order.index(seat.seat)
    by_seat = {o.seat: o for o in seats}
    for shift, name in ((1, "the next seat"), (-1, "the previous seat")):
        o = by_seat[order[(i + shift) % len(order)]]
        shape[f"the floor is {name}'s opening stack"] += bool(
            near(floor, o.opening_read))


def _rotated(c, near) -> int:
    """Whether EVERY impossible seat in this hand fell to its neighbour's
    stack, in the same direction.

    A seat plate is found by geometry relative to the window, so a window
    whose extents are misread for part of the span maps every plate one
    chair along: every seat is then read as its neighbour, every seat shows
    a large fall, and the pot calls all of them impossible at once. That is
    the shape of the 34.7% of overshooting hands carrying three or more
    impossible seats, which `MAX_CAPPED` refuses outright -- and it is a
    claim about the FRAME rather than about any one stack, so it predicts
    the whole ring moves together. One seat matching its neighbour is a
    coincidence; all of them matching the same way is a mechanism.
    """
    impossible = [x for x in c.seats
                  if x.seat in c.over_seats and x.opening_read]
    if len(impossible) < 2:
        return 0
    order = sorted(x.seat for x in c.seats)
    by_seat = {x.seat: x for x in c.seats}
    for shift in (1, -1):
        if all(near(x.opening_read - x.amount,
                    by_seat[order[(order.index(x.seat) + shift)
                                  % len(order)]].opening_read)
               for x in impossible):
            return shift
    return 0


def _why(note: str) -> str:
    for needle, label in REASONS:
        if needle in note:
            return label
    return note.split(";")[0][:60] or "(no note)"




# MEASURED AND DROPPED, 70 recordings: charging every seat that SAW THE FLOP
# and was charged nothing the top rung won 33 hands and cost 203 (17 and 141
# charging it one big blind less, for the blind posted before the span). The
# count says why -- a silent flop survivor sits on 18% of RECONCILING hands
# against 24% of short ones, so it is not what separates them. Charging a
# seat first read once its chips were out won 25 and cost 201, and sits on
# 19% of short hands against 20% of reconciling ones. Do not rebuild either.
#
# "blank" charges a seat only what it put in before its plate was read EMPTY
# -- the documented phantom stack, a seat standing up mid-hand. "blank-over"
# does the same but only to a seat the POT already says is impossible, which
# cannot touch a hand that reconciles. MEASURED AND USELESS: "blank" moved 16
# seats in the whole corpus and won nothing, so the phantom stack is NOT read
# as zero -- a plate that empties stops being READ at all, and the series
# simply skips those frames. Kept as a row because its being zero is the
# finding.
#
# "net" drops the monotone walk and takes first minus last, so a floor set by
# one low read cannot throw away every value after it. "settled" keeps the
# floor only where two or more reads AGREE with it and falls back to the last
# read where they do not.
# "cut" charges a seat only what it had committed before its stack was seen
# to GROW and hold the higher value. A stack cannot grow while a hand is
# being played, so a held rise says the record contains the end of a hand and
# the falls after it are the next hand's money. "cut-over" applies it only to
# a seat the pot already calls impossible, which cannot touch a hand that
# reconciles.
VARIANTS = ("as read", "chips", "live", "both", "blank", "blank-over",
            "net", "settled", "cut", "cut-over")
LANDED = ("reconciling", "short", "over")


def _deciles(values, fmt="{:.2f}"):
    g = sorted(values)
    if len(g) < 10:
        return None
    return " ".join(fmt.format(g[len(g) * i // 10]) for i in range(1, 10))


class Census:
    """Everything one population of hands has to say, tallied in one pass.

    Two populations are wanted from every run -- the flag-free hands, which
    are the ones any statistic will ever use, and all of them, which is the
    larger sample a mechanism shows up in first. Replaying the notes is the
    whole cost of the run, so both are filled from the same walk rather than
    by running the script twice.
    """

    def __init__(self, label):
        self.label = label
        self.recordings = 0
        self.hands = 0
        self.seats = 0
        self.with_chips = 0
        self.with_live = 0
        self.ok = collections.Counter()      # variant -> hands reconciling
        self.broke = collections.Counter()   # variant -> hands it costs
        self.fixed = collections.Counter()   # variant -> hands it wins
        self.moved = collections.Counter()   # variant -> seats it changed
        self.gaps = []
        self.left = []
        # Dealt seats the money channel never spoke for, against the hands
        # that came up SHORT: a seat whose stack was never read leaves
        # exactly that shape.
        self.silent = collections.Counter()
        self.under_gaps = collections.defaultdict(list)
        self.explained = collections.Counter()
        # The dead money is the one part of the sum that is COMPUTED rather
        # than read, so a shortfall that is a fixed fraction of it is an
        # accounting error and not a missed read. And the same against the
        # pot: a steady FRACTION is a scale error, a steady NUMBER of big
        # blinds is a missed read.
        self.dead = []
        self.share = []
        # The deal locator trims the frames before this hand's deal, and a
        # deal located one frame late takes this hand's first action with it.
        self.trimmed = collections.Counter()
        self.residue = []
        # Which caption the hand was checked against, by how it landed. A
        # hand that saw a flop is checked against the caption the flop street
        # opened on; one that ended preflop against its largest corroborated
        # caption, the pot being AWARDED.
        self.source = collections.defaultdict(collections.Counter)
        self.source_gap = collections.defaultdict(list)
        self.source_share = collections.defaultdict(list)
        self.marks = collections.defaultdict(collections.Counter)
        self.overs = collections.Counter()
        self.why = collections.Counter()
        self.shape = collections.Counter()
        self.support = collections.Counter()
        self.ratio = []
        # How much room the target leaves for voluntary money at all, and
        # the two ways it can leave none.
        self.rooms = collections.defaultdict(list)
        self.room_by_over = collections.defaultdict(list)
        self.airless = collections.defaultdict(collections.Counter)
        # Whether the award this hand never saw is standing in the NEXT
        # record's opening frames, where a record that runs sweep to sweep
        # puts it.
        self.award = collections.Counter()
        self.counted = collections.defaultdict(collections.Counter)
        self.mutes = collections.defaultdict(collections.Counter)
        self.tardies = collections.defaultdict(collections.Counter)
        self.flop_seen = collections.defaultdict(list)
        # How the hands of each recording landed. The overshoot was measured
        # once at very different rates in two of four recordings, and
        # `docs/capture.md` says recording quality is driven by table
        # windows being CLIPPED at the capture edge -- so if what is left
        # concentrates in a few recordings it is a capture fault and no
        # amount of code will reach it.
        self.by_recording = collections.defaultdict(collections.Counter)
        # How many seats in the hand were seen to GROW and hold it, and
        # whether they did so at the same moment. One seat growing is a pot
        # being awarded to it. SEVERAL growing together is the whole table
        # being re-dealt inside one record, which would charge this hand
        # every seat's next-hand money at once -- the shape of the 35% of
        # overshooting hands with three or more impossible seats.
        self.rose = collections.defaultdict(collections.Counter)
        # How WIDE the record is against how often the table was actually
        # read inside it. A frame index counts SAMPLED frames at the table,
        # so a window that goes unread for long stretches gives a record
        # spanning minutes of play out of a handful of readings. The money
        # is a seat's FIRST read minus its last, so a record covering
        # several hands charges this one every seat's whole decline across
        # all of them -- which is the shape of these hands: many seats
        # paying, each charged most of its stack, against a pot caption
        # worth a few big blinds. Overshooting hands hold LESS flop than
        # reconciling ones (70 frames against 105), so if they also span
        # MORE video, they are thinly-read long records and not short ones.
        self.width = collections.defaultdict(list)
        self.density = collections.defaultdict(list)
        # Frames this hand's SESSION read the table twice, as a share of the
        # session. A frame index is one sampled frame of the video, so one
        # table cannot be read twice in it -- unless two WINDOWS were filed
        # under the same table. `table_sessions` groups observations by
        # `TableId.key()` over the whole video, so two windows whose titles
        # are misread to the same identity interleave into one session, and
        # the seats then alternate between two tables' stacks. That would
        # charge several seats most of a stack inside a short record against
        # a small pot, which is this population exactly -- and it predicts
        # the DENSE reading the span block measured (4.2 frames per read on
        # overshooting hands against 6.8 on reconciling ones), which nothing
        # else here explains.
        self.twice = collections.defaultdict(list)

    # ---- saving and merging ----------------------------------------
    #
    # Replaying 70-odd recordings costs more than a background command is
    # allowed to run, and a run that is stopped at the limit prints nothing
    # at all -- an hour of CPU for no measurement. So a run over PART of the
    # corpus can be saved and the parts merged afterwards, which also means
    # a stopped batch costs only itself:
    #
    #     for f in out/*.notes.jsonl.gz; do
    #         overshoot_variants.py "$f" --save "tallies/$(basename $f).json"
    #     done
    #     overshoot_variants.py --merge tallies/*.json
    #
    # Every tally is a counter, a list of numbers or a dict of those, so the
    # state is plain JSON. JSON keys are strings, and several counters are
    # keyed by a count, so a key of digits is read back as the int it was.

    def state(self):
        return {k: (dict(v) if isinstance(v, (dict, collections.Counter))
                    else v)
                for k, v in vars(self).items() if k != "label"}

    @staticmethod
    def _key(k):
        return int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k

    def merge(self, state):
        """Add a saved run's tallies to this one."""
        for k, v in state.items():
            mine = getattr(self, k)
            if isinstance(mine, (int, float)) and not isinstance(v, dict):
                setattr(self, k, mine + v)
            elif isinstance(mine, list):
                mine.extend(v)
            elif isinstance(mine, collections.Counter):
                for name, n in v.items():
                    mine[self._key(name)] += n
            else:                       # defaultdict of counters or lists
                for name, inner in v.items():
                    target = mine[self._key(name)]
                    if isinstance(target, list):
                        target.extend(inner)
                    else:
                        for key, n in inner.items():
                            target[self._key(key)] += n
        return self

    def add(self, c, nxt=None, recording="?", hand=None, doubled=None):
        """Tally one hand's commitments. `nxt` is the next record's, if any."""
        self.hands += 1
        base = c.dead if c.pot_base is None else c.pot_base
        room = c.pot_target - base
        sums = {n: 0.0 for n in VARIANTS}
        for s in c.seats:
            self.seats += 1
            self.with_chips += s.chips_reads > 0
            self.with_live += s.amount_live is not None
            v = variants(s, c.over_seats)
            for n in VARIANTS:
                sums[n] += v[n]
                if n != "as read" and abs(v[n] - v["as read"]) > 1e-9:
                    self.moved[n] += 1
        spoke = {x.seat for x in c.seats}
        mute = [x for x in c.at_flop if x not in spoke]
        tardy = [x for x in c.late_open if x not in spoke]
        good = {n: abs(room - sums[n]) <= POT_SLACK for n in VARIANTS}
        for n in VARIANTS:
            self.ok[n] += good[n]
            if n == "as read":
                continue
            self.fixed[n] += good[n] and not good["as read"]
            self.broke[n] += good["as read"] and not good[n]
        landed = ("reconciling" if good["as read"] else
                  ("short" if room > sums["as read"] else "over"))
        source = c.pot_source or "none"
        self.source[landed][source] += 1
        self.mutes[landed][min(len(mute), 3)] += 1
        self.tardies[landed][min(len(tardy), 3)] += 1
        self.marks[landed]["hands"] += 1
        self.rooms[landed].append(room)
        self.by_recording[recording][landed] += 1
        if doubled is not None:
            self.twice[landed].append(doubled)
        if hand is not None:
            width = hand.frame_end - hand.frame_start
            reads = max((x.frames_read for x in c.seats), default=0)
            self.width[landed].append(width)
            if reads:
                self.density[landed].append(width / reads)
        risen = [x for x in c.seats if x.rise_frame is not None]
        self.rose[landed][min(len(risen), 3)] += 1
        if len(risen) > 1:
            span = max(x.rise_frame for x in risen) - \
                min(x.rise_frame for x in risen)
            self.rose[landed]["within 3 frames of each other"] += span <= 3
        self._airless(landed, c, room, base, sums["as read"], nxt)
        if landed == "over":
            self._over(c, room, sums["as read"])
        if c.pot_source == FLOP_CAPTION:
            self.flop_seen[landed].append(c.flop_frames)
        self.marks[landed]["a seat's series had a rise"] += any(
            x.repaired for x in c.seats)
        self.marks[landed]["a seat was capped"] += bool(c.capped_seats)
        self.marks[landed]["an opening read was dropped"] += (
            c.opening_repaired is not None)
        self.marks[landed]["the caption lost a decimal point"] += (
            c.pot_slip is not None)
        self.counted[landed][min(len(c.seats), 5)] += 1
        short = room - sums["as read"]
        self.gaps.append(short)
        if short > POT_SLACK:
            self._short(c, room, short)
        if not good["both"]:
            self.left.append(room - sums["both"])

    def _airless(self, landed, c, room, base, money, nxt):
        """Whether the target leaves room for the money at all, and why not.

        A hand that ended preflop is checked against the largest caption a
        second frame agreed with. Where no caption above the dead money was
        ever read -- the award swept in a frame or two, or in frames this
        record does not hold -- `_final_target` falls back to the plateau,
        the target IS the dead money, and every seat that paid anything is
        impossible. That is a TARGET fault wearing the overshoot's clothes.

        A record runs sweep to sweep, so the award this hand never saw may
        be standing in the NEXT record's pre-deal frames. If it is, and it
        is the size that reconciles this hand, the pot is recoverable and
        this is a bug rather than a limit.
        """
        row = self.airless[landed]
        row["hands"] += 1
        row["the target is the dead money"] += (
            abs(c.pot_target - c.dead) <= POT_SLACK)
        row["no room for voluntary money"] += room <= POT_SLACK
        if room > POT_SLACK or c.pot_source != AWARD_CAPTION:
            return
        row["airless and ended preflop"] += 1
        if nxt is None or not nxt.pre_deal_pots:
            return
        row["the next record holds a pre-deal caption"] += 1
        row["that caption is bigger than this target"] += any(
            p > c.pot_target + POT_SLACK for p in nxt.pre_deal_pots)
        hit = any(abs(p - base - money) <= POT_SLACK
                  for p in nxt.pre_deal_pots)
        row["that caption RECONCILES this hand"] += hit
        self.award["recoverable" if hit else "not recoverable"] += 1

    def _over(self, c, room, money):
        self.overs[min(len(c.over_seats), 3)] += 1
        self.why[_why(c.note)] += 1
        self.room_by_over[min(len(c.over_seats), 3)].append(room)
        gap = money - room
        near = lambda a, b: a and b and abs(a - b) <= max(0.25, 0.01 * b)
        rot = _rotated(c, near)
        self.shape["every impossible seat fell to its neighbour's stack"] += \
            bool(rot)
        stacks = [x.opening_read for x in c.seats if x.opening_read]
        self.shape["the overshoot IS one seat's whole opening stack"] += \
            any(abs(gap - v) <= 0.02 * v for v in stacks)
        self.shape["the overshoot is one impossible seat's amount"] += any(
            abs(gap - x.amount) <= 0.25 for x in c.seats
            if x.seat in c.over_seats)
        for x in c.seats:
            if x.seat not in c.over_seats or not x.opening_read:
                continue
            floor = x.opening_read - x.amount
            _whose(self.shape, floor, x, c.seats)
            self.shape["impossible seats"] += 1
            self.ratio.append(floor / x.opening_read)
            self.support[min(x.floor_support, 4)] += 1
            self.shape["a read above the floor came later"] += (
                x.last_read is not None and x.last_read > floor + RUNG_TOL)
            for k in (10, 100):
                self.shape[f"the floor is the opening over {k}"] += (
                    abs(floor * k - x.opening_read) <= 0.02 * x.opening_read)

    def _short(self, c, room, short):
        # Seats the channel could not measure, NOT seats that committed
        # nothing: most of a 9-max ring folds preflop having put nothing in,
        # and counting those says nothing.
        quiet = min(len(c.unread), 4)
        self.silent[quiet] += 1
        self.under_gaps[quiet].append(short)
        levels = {round(x.amount, 2) for x in c.seats}
        self.explained["a level another seat stands on"] += any(
            abs(short - lv) <= POT_SLACK for lv in levels)
        self.explained["one big blind"] += abs(short - 1.0) <= POT_SLACK
        if c.dead:
            self.dead.append(short / c.dead)
        if room > 0:
            self.share.append(short / room)
            self.source_share[c.pot_source or "none"].append(short / room)
        self.source_gap[c.pot_source or "none"].append(short)
        self.trimmed["the deal was located" if c.deal_frame is not None
                     else "no deal caption; whole span kept"] += 1
        if c.deal_frame is not None:
            self.trimmed["trimmed money would cover the shortfall"] += (
                c.pre_deal_fall >= short - POT_SLACK)
            self.trimmed["trimmed money IS the shortfall"] += (
                abs(c.pre_deal_fall - short) <= POT_SLACK)
            self.residue.append(short - c.pre_deal_fall)

    # ---- reporting -------------------------------------------------

    def report(self):
        print()
        print(f"=== {self.label}: {self.hands} hands with a pot target, "
              f"{self.seats} seat-commitments, {self.recordings} recordings")
        if not self.hands:
            return
        seats = self.seats or 1
        print(f"chips read on {self.with_chips}/{self.seats} seats "
              f"({100 * self.with_chips / seats:.1f}%), plate judged on "
              f"{self.with_live}/{self.seats} "
              f"({100 * self.with_live / seats:.1f}%)")
        print()
        print(f"{'repair':10} {'reconciles':>12} {'wins':>7} {'costs':>7} "
              f"{'seats moved':>12}")
        for n in VARIANTS:
            print(f"{n:10} {self.ok[n]:7} {100 * self.ok[n] / self.hands:5.1f}%"
                  f" {self.fixed[n]:7} {self.broke[n]:7} {self.moved[n]:12}")
        over = [g for g in self.gaps if g < -POT_SLACK]
        under = [g for g in self.gaps if g > POT_SLACK]
        print()
        print(f"as read: {len(over)} over"
              + (f" (median {-statistics.median(over):.2f} BB)" if over else "")
              + f", {len(under)} under"
              + (f" (median {statistics.median(under):.2f} BB)" if under
                 else ""))
        self._report_target()
        self._report_short()
        self._report_over()
        self._report_marks()
        if self.left:
            lo = [g for g in self.left if g < -POT_SLACK]
            lu = [g for g in self.left if g > POT_SLACK]
            print(f"after both: {len(lo)} over"
                  + (f" (median {-statistics.median(lo):.2f} BB)" if lo else "")
                  + f", {len(lu)} under"
                  + (f" (median {statistics.median(lu):.2f} BB)" if lu else ""))

    def _report_target(self):
        print("  the caption each hand was checked against, by how it landed:")
        for k in LANDED:
            row = self.source[k]
            n = sum(row.values())
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{name}: {100 * v / n:.0f}%" for name, v in
                    row.most_common()))
        print("  room the target leaves for voluntary money, by outcome:")
        for k in LANDED:
            d = _deciles(self.rooms[k], "{:.1f}")
            g = sorted(self.rooms[k])
            if d:
                print(f"    {k:12} {len(g):5} hands  median "
                      f"{g[len(g) // 2]:7.2f} BB  deciles {d}")
        print("  a target with no room in it, by outcome:")
        for k in LANDED:
            row = self.airless[k]
            n = row.get("hands", 0)
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{name} {v} ({100 * v / n:.1f}%)"
                    for name, v in row.items() if name != "hands"))
        self._report_recordings()
        if self.award:
            print("  airless preflop hands against the next record's "
                  f"captions: {dict(self.award)}")

    def _report_recordings(self):
        rows = []
        for name, row in self.by_recording.items():
            n = sum(row.values())
            if n >= 20:
                rows.append((row["over"] / n, n, name, row))
        if not rows:
            return
        rows.sort(reverse=True)
        print(f"  how each of the {len(rows)} recordings with 20+ hands "
              "landed, worst overshoot first:")
        for frac, n, name, row in rows:
            print(f"    {str(name)[:16]:16} {n:5} hands  over {100 * frac:5.1f}%"
                  f"  reconciling {100 * row['reconciling'] / n:5.1f}%")

    def _report_short(self):
        total = sum(self.silent.values())
        if not total:
            return
        print()
        print(f"  the {total} hands SHORT of the pot, by how many dealt seats "
              "the channel could not measure (under two stack reads):")
        for n in sorted(self.silent):
            g = self.under_gaps[n]
            print(f"    {n}{'+' if n == 4 else ' '} unread  {self.silent[n]:5}"
                  f" hands  median short {statistics.median(g):6.2f} BB")
        for k, v in self.explained.items():
            print(f"    short by {k}: {v} ({100 * v / total:.1f}%)")
        d = _deciles([g for gs in self.under_gaps.values() for g in gs])
        if d:
            print(f"    shortfall deciles: {d}")
        for k, v in self.trimmed.items():
            print(f"    {k}: {v} ({100 * v / total:.1f}%)")
        d = _deciles(self.residue, "{:+.2f}")
        if d:
            print(f"    shortfall minus what the deal locator trimmed: {d}")
        print("    short hands by the caption they were checked against:")
        for k in sorted(self.source_gap):
            g = self.source_gap[k]
            sh = self.source_share[k]
            print(f"      {k:14} {len(g):5} hands  median short "
                  f"{statistics.median(g):6.2f} BB"
                  + (f"  median share of the pot {statistics.median(sh):.3f}"
                     if sh else ""))
        d = _deciles(self.share, "{:.3f}")
        if d:
            print(f"    shortfall / pot deciles: {d}")
        d = _deciles(self.dead)
        if d:
            print(f"    shortfall / dead money deciles: {d}")

    def _report_over(self):
        n = sum(self.overs.values())
        if not n:
            return
        print()
        print("  OVERSHOOTING hands, seats in for more than the whole pot:")
        for k in sorted(self.overs):
            d = _deciles(self.room_by_over[k], "{:.1f}")
            print(f"    {k}{'+' if k == 3 else ' '} impossible  "
                  f"{self.overs[k]:5}  ({100 * self.overs[k] / n:4.1f}%)"
                  + (f"  room deciles {d}" if d else ""))
        print("  why the cap did not put them back:")
        for k, v in self.why.most_common():
            print(f"    {k}: {v} ({100 * v / n:.1f}%)")
        if not self.ratio:
            return
        m = self.shape["impossible seats"]
        print(f"  the {m} impossible seats, by the shape of the series "
              "(the two overshoot lines are per HAND):")
        print(f"    floor / opening read, deciles: "
              f"{_deciles(self.ratio, '{:.3f}')}")
        print("    reads agreeing with the floor: " + "  ".join(
            f"{k}{'+' if k == 4 else ''}:{100 * self.support[k] / m:4.1f}%"
            for k in sorted(self.support)))
        for k, v in self.shape.items():
            if k != "impossible seats":
                print(f"    {k}: {v} ({100 * v / m:.1f}%)")

    def _report_marks(self):
        print()
        print("  what the channel did to the hand, by how it landed:")
        for k in LANDED:
            row = dict(self.marks[k])
            n = row.pop("hands", 0)
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{name} {100 * v / n:.0f}%" for name, v in row.items()))
        print("  frames the record SPANS, and frames per stack read inside "
              "it, by outcome:")
        for k in LANDED:
            w = _deciles(self.width[k], "{:.0f}")
            d = _deciles(self.density[k], "{:.1f}")
            g = sorted(self.width[k])
            if w:
                print(f"    {k:12} {len(g):5} hands  median span "
                      f"{g[len(g) // 2]:5}  deciles {w}")
                print(f"    {'':12} {'':5}        per read   deciles {d}")
        print("  share of the session's frames that read the table TWICE "
              "(two windows filed as one table), by outcome:")
        for k in LANDED:
            g = sorted(self.twice[k])
            if len(g) >= 10:
                print(f"    {k:12} {len(g):5} hands  median "
                      f"{g[len(g) // 2]:.3f}  any at all "
                      f"{100 * sum(1 for v in g if v > 0) / len(g):5.1f}%"
                      f"  deciles " + " ".join(
                          f"{g[len(g) * i // 10]:.2f}" for i in range(1, 10)))
        print("  seats seen to GROW and hold it, by how the hand landed:")
        for k in LANDED:
            row = self.rose[k]
            n = sum(v for key, v in row.items() if isinstance(key, int))
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{i}{'+' if i == 3 else ''}:{100 * row[i] / n:4.0f}%"
                    for i in sorted(x for x in row if isinstance(x, int)))
                    + "   together "
                    f"{100 * row['within 3 frames of each other'] / n:4.1f}%")
        for title, table, top in (
                ("seats that put money in", self.counted, 5),
                ("seats that SAW THE FLOP and were charged nothing",
                 self.mutes, 3),
                ("seats FIRST READ LATE and charged nothing",
                 self.tardies, 3)):
            print(f"  {title}, by how the hand landed:")
            for k in LANDED:
                row = table[k]
                n = sum(row.values())
                if n:
                    print(f"    {k:12} " + "  ".join(
                        f"{i}{'+' if i == top else ''}:{100 * row[i] / n:4.0f}%"
                        for i in sorted(row)))
        print("  frames of flop in the record, hands checked against a flop "
              "caption:")
        for k in LANDED:
            g = sorted(self.flop_seen[k])
            d = _deciles(g, "{:.0f}")
            if d:
                print(f"    {k:12} {len(g):5} hands  median "
                      f"{g[len(g) // 2]:4}  deciles {d}")


def walk(paths, fps):
    """Replay the notes and tally both populations in one pass."""
    clean = Census("flag-free hands")
    every = Census("every hand")
    for n, path in enumerate(paths, start=1):
        report = Report(path=path)
        states = list(iter_states(path, report))
        if not states:
            print(f"{path}: no frames", file=sys.stderr)
            continue
        video_id = os.path.basename(path).split(".")[0]
        sessions, built = track(states, video_id, fps=fps)
        # Per session: what share of its frames it read the table in more
        # than once. See Census.twice.
        doubled = {}
        for ts in sessions:
            seen = collections.Counter(o.frame for o in ts.observations)
            doubled[ts.table_session_id] = (
                sum(1 for n in seen.values() if n > 1) / len(seen)
                if seen else 0.0)
        for i, hand in enumerate(built):
            c = hand.commitments
            if c is None or c.pot_target is None or not c.seats:
                continue
            nxt = built[i + 1].commitments if i + 1 < len(built) else None
            twice = doubled.get(hand.table_session_id)
            every.add(c, nxt, video_id, hand, twice)
            if hand.validity == "ok":
                clean.add(c, nxt, video_id, hand, twice)
        clean.recordings += 1
        every.recordings += 1
        # To stderr and flushed, so a run stopped at a time limit still says
        # how far it got and which recording is the slow one.
        print(f"[{n}/{len(paths)}] {os.path.basename(path)}: "
              f"{clean.hands} clean hands, {every.hands} in all",
              file=sys.stderr, flush=True)
    return clean, every


def main(paths, fps, save, merge):
    if merge:
        clean = Census("flag-free hands")
        every = Census("every hand")
        for path in paths:
            with open(path) as fh:
                saved = json.load(fh)
            clean.merge(saved["clean"])
            every.merge(saved["every"])
    else:
        clean, every = walk(paths, fps)
    if save:
        with open(save, "w") as fh:
            json.dump({"clean": clean.state(), "every": every.state()}, fh)
        print(f"saved {clean.hands} clean hands and {every.hands} in all "
              f"to {save}")
        return
    clean.report()
    every.report()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--save", metavar="FILE",
                    help="write this run's tallies as JSON instead of "
                         "reporting, so partial runs can be merged")
    ap.add_argument("--merge", action="store_true",
                    help="treat the paths as --save files, merge them and "
                         "report")
    a = ap.parse_args()
    main(a.paths, a.fps, a.save, a.merge)
