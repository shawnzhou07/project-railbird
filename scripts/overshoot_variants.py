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

"newly reconciles" is a LOWER bound: the variants are applied to the
commitments as recorded, and `_cap`, `_repair` and the decimal-slip check are
not re-run over the result, so a hand a variant brings within reach of one of
those is not counted here.
"""
import argparse
import collections
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.commitments import (POT_SLACK, RUNG_TOL,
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
    return {"as read": base, "chips": chips, "live": live, "both": both,
            "blank": blank,
            "blank-over": blank if seat.seat in over else base,
            "net": net, "settled": settled}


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


def _why(note: str) -> str:
    for needle, label in REASONS:
        if needle in note:
            return label
    return note.split(";")[0][:60] or "(no note)"


def main(paths, fps, clean_only):
    # MEASURED AND DROPPED, 70 recordings: charging every seat that SAW THE
    # FLOP and was charged nothing the top rung won 33 hands and cost 203
    # (17 and 141 charging it one big blind less, for the blind posted
    # before the span). The count says why -- a silent flop survivor sits
    # on 18% of RECONCILING hands against 24% of short ones, so it is not
    # what separates them. Do not rebuild it.
    per_seat = ("as read", "chips", "live", "both")
    # "blank" charges a seat only what it put in before its plate was read
    # EMPTY -- the documented phantom stack, a seat standing up mid-hand.
    # "blank-over" does the same but only to a seat the POT already says is
    # impossible, which cannot touch a hand that reconciles.
    # MEASURED AND USELESS: "blank" moved 16 seats in the whole corpus and
    # won nothing, so the phantom stack is NOT read as zero -- a plate that
    # empties stops being READ at all, and the series simply skips those
    # frames. Kept as a row because its being zero is the finding.
    #
    # "net" drops the monotone walk and takes first minus last, so a floor
    # set by one low read cannot throw away every value after it. "settled"
    # keeps the floor only where two or more reads AGREE with it and falls
    # back to the last read where they do not.
    per_seat = per_seat + ("blank", "blank-over", "net", "settled")
    # MEASURED AND DROPPED too: charging a seat first read once its chips
    # were out the top rung won 25 hands and cost 201 (12 and 179 one big
    # blind less). The count says why, as it did for the flop survivors --
    # such a seat sits on 19% of short hands against 20% of reconciling
    # ones and 20% of overshooting ones. It is not what separates them.
    names = per_seat
    scored = names
    ok = collections.Counter()          # variant -> hands reconciling
    broke = collections.Counter()       # variant -> hands it costs
    fixed = collections.Counter()       # variant -> hands it wins
    moved = collections.Counter()       # variant -> seats it changed
    hands = 0
    seats = 0
    with_chips = 0
    with_live = 0
    gaps = []
    left = []
    # The undershoot, which the first run says is what the repairs land in:
    # 1157 clean hands over by a median 221 BB became 791, while the ones
    # under rose from 579 to 1060 at a median of 5.00 BB. A seat whose stack
    # was never read, or whose fall the filters discarded, leaves exactly that
    # shape -- the hand is short by one commitment -- so this counts the
    # DEALT seats the money channel never spoke for, and asks whether the
    # shortfall is the size of a level some other seat stands on.
    silent = collections.Counter()      # unreadable dealt seats -> hands under
    under_gaps = collections.defaultdict(list)
    explained = collections.Counter()
    # The dead money is the one part of the sum that is COMPUTED rather than
    # read -- blinds and an ante per dealt seat -- so a shortfall that is a
    # fixed fraction of it is an accounting error and not a missed read.
    dead = []
    # And the same against the POT itself. A shortfall that is a steady
    # FRACTION of the money is a scale error -- something read or converted
    # wrong -- while one that is a steady NUMBER of big blinds is a missed
    # read. The deciles of the shortfall alone run 1.20 to 20.70 BB, which
    # is neither on its own.
    share = []
    # The lead the shortfall's shape points at: the deal locator. It trims
    # the frames before this hand's deal, and a deal located one frame late
    # takes this hand's first action with it -- which is roughly half the
    # money and leaves every seat looking read. `pre_deal_fall` is what was
    # trimmed, so if that is the fault the shortfall equals it.
    trimmed = collections.Counter()
    residue = []
    # Which caption the hand was checked against. A hand that saw a flop is
    # checked against the flop street's plateau; one that ended preflop is
    # checked against its largest corroborated caption, the pot being
    # AWARDED -- and the record is not trimmed at its back end, so that one
    # can in principle be read off the hand that follows. If the shortfall
    # is a target read too high rather than money missed, it lives on one
    # side of this split and not the other.
    source = collections.Counter()
    source_gap = collections.defaultdict(list)
    source_share = collections.defaultdict(list)
    # What the channel itself says it had to do to the hand, by how the hand
    # landed. A seat whose raw series contained a rise a stack cannot make
    # (`repaired`) rests on the filter having picked the right value, so if
    # the short hands are full of them the fall was simply mis-measured.
    marks = collections.defaultdict(collections.Counter)
    # The overshooting hands are now the whole of the problem. How many
    # seats the pot calls impossible, and what `_cap` said when it could
    # not put them back.
    overs = collections.Counter()
    why = collections.Counter()
    # What an impossible seat's raw series looks like. The fall is measured
    # to a FLOOR the monotone walk settles on, so how many reads support
    # that floor, and what came after it, says whether the stack really
    # fell or one low read threw the rest away.
    shape = collections.Counter()
    support = collections.Counter()
    ratio = []
    rooms = collections.defaultdict(list)
    # How many seats put money in, short hands against reconciling ones. If
    # the shortfall really is one player's whole contribution going
    # uncounted, the short hands are a seat light.
    counted = collections.defaultdict(collections.Counter)
    # Seats that saw the flop and were charged nothing, by how the hand
    # landed. If the shortfall is one player's contribution going uncounted,
    # this is where it shows.
    mutes = collections.defaultdict(collections.Counter)
    # Seats first read once their chips were already out, and charged
    # nothing for it, by how the hand landed.
    tardies = collections.defaultdict(collections.Counter)
    # How much flop this record actually holds, for the hands checked
    # against a flop caption. A record that joined the street late shows
    # only a frame or two of it, and its caption may already hold the
    # flop's betting as well as preflop's.
    flop_seen = collections.defaultdict(list)
    for path in paths:
        report = Report(path=path)
        states = list(iter_states(path, report))
        if not states:
            print(f"{path}: no frames", file=sys.stderr)
            continue
        video_id = os.path.basename(path).split(".")[0]
        _, built = track(states, video_id, fps=fps)
        for hand in built:
            c = hand.commitments
            if c is None or c.pot_target is None or not c.seats:
                continue
            if clean_only and hand.validity != "ok":
                continue
            hands += 1
            base = c.dead if c.pot_base is None else c.pot_base
            room = c.pot_target - base
            sums = {n: 0.0 for n in per_seat}
            for s in c.seats:
                seats += 1
                with_chips += s.chips_reads > 0
                with_live += s.amount_live is not None
                v = variants(s, c.over_seats)
                for n in per_seat:
                    sums[n] += v[n]
                    if n != "as read" and abs(v[n] - v["as read"]) > 1e-9:
                        moved[n] += 1
            spoke = {x.seat for x in c.seats}
            mute = [x for x in c.at_flop if x not in spoke]
            tardy = [x for x in c.late_open if x not in spoke]
            good = {n: abs(room - sums[n]) <= POT_SLACK for n in names}
            for n in scored:
                ok[n] += good[n]
                if n == "as read":
                    continue
                fixed[n] += good[n] and not good["as read"]
                broke[n] += good["as read"] and not good[n]
            landed = ("reconciling" if good["as read"] else
                      ("short" if room > sums["as read"] else "over"))
            mutes[landed][min(len(mute), 3)] += 1
            tardies[landed][min(len(tardy), 3)] += 1
            marks[landed]["hands"] += 1
            # How much room the target leaves for voluntary money at all. A
            # hand whose award caption was never read is checked against the
            # dead money alone, and then every paying seat is "impossible"
            # and the hand overshoots by whatever was really bet. That is a
            # TARGET fault wearing the overshoot's clothes, and it would
            # explain the 31% of them carrying three or more impossible
            # seats. Reported by outcome so the two can be told apart.
            rooms[landed].append(room)
            if landed == "over":
                overs[min(len(c.over_seats), 3)] += 1
                why[_why(c.note)] += 1
                gap = sums["as read"] - room
                stacks = [x.opening_read for x in c.seats if x.opening_read]
                shape["the overshoot IS one seat's whole opening stack"] += \
                    any(abs(gap - v) <= 0.02 * v for v in stacks)
                shape["the overshoot is one impossible seat's amount"] += any(
                    abs(gap - x.amount) <= 0.25 for x in c.seats
                    if x.seat in c.over_seats)
                for x in c.seats:
                    if x.seat not in c.over_seats or not x.opening_read:
                        continue
                    floor = x.opening_read - x.amount
                    _whose(shape, floor, x, c.seats)
                    shape["impossible seats"] += 1
                    ratio.append(floor / x.opening_read)
                    support[min(x.floor_support, 4)] += 1
                    shape["a read above the floor came later"] += (
                        x.last_read is not None
                        and x.last_read > floor + RUNG_TOL)
                    for k in (10, 100):
                        shape[f"the floor is the opening over {k}"] += (
                            abs(floor * k - x.opening_read)
                            <= 0.02 * x.opening_read)
            if c.pot_source == FLOP_CAPTION:
                flop_seen[landed].append(c.flop_frames)
            marks[landed]["a seat's series had a rise"] += any(
                x.repaired for x in c.seats)
            marks[landed]["a seat was capped"] += bool(c.capped_seats)
            marks[landed]["an opening read was dropped"] += (
                c.opening_repaired is not None)
            marks[landed]["the caption lost a decimal point"] += (
                c.pot_slip is not None)
            counted["reconciling" if good["as read"] else
                    ("short" if room > sums["as read"] else "over")
                    ][min(len(c.seats), 5)] += 1
            short = room - sums["as read"]
            gaps.append(short)
            if short > POT_SLACK:
                # Seats the channel could not measure, NOT seats that
                # committed nothing: most of a 9-max ring folds preflop
                # having put nothing in, and counting those says nothing.
                quiet = min(len(c.unread), 4)
                silent[quiet] += 1
                under_gaps[quiet].append(short)
                levels = {round(x.amount, 2) for x in c.seats}
                explained["a level another seat stands on"] += any(
                    abs(short - lv) <= POT_SLACK for lv in levels)
                explained["one big blind"] += abs(short - 1.0) <= POT_SLACK
                if c.dead:
                    dead.append(short / c.dead)
                if room > 0:
                    share.append(short / room)
                source[c.pot_source or "none"] += 1
                source_gap[c.pot_source or "none"].append(short)
                if room > 0:
                    source_share[c.pot_source or "none"].append(short / room)
                trimmed["the deal was located" if c.deal_frame is not None
                        else "no deal caption; whole span kept"] += 1
                if c.deal_frame is not None:
                    trimmed["trimmed money would cover the shortfall"] += (
                        c.pre_deal_fall >= short - POT_SLACK)
                    trimmed["trimmed money IS the shortfall"] += (
                        abs(c.pre_deal_fall - short) <= POT_SLACK)
                    residue.append(short - c.pre_deal_fall)
            if not good["both"]:
                left.append(room - sums["both"])

    print(f"{len(paths)} recordings, {hands} hands with a pot target"
          f"{' (clean only)' if clean_only else ''}, {seats} seat-commitments")
    if not hands:
        return
    print(f"chips read on {with_chips}/{seats} seats "
          f"({100 * with_chips / seats:.1f}%), "
          f"plate judged on {with_live}/{seats} ({100 * with_live / seats:.1f}%)")
    print()
    print(f"{'repair':10} {'reconciles':>12} {'wins':>7} {'costs':>7} "
          f"{'seats moved':>12}")
    for n in scored:
        print(f"{n:10} {ok[n]:7} {100 * ok[n] / hands:5.1f}% "
              f"{fixed[n]:7} {broke[n]:7} {moved[n]:12}")
    over = [g for g in gaps if g < -POT_SLACK]
    under = [g for g in gaps if g > POT_SLACK]
    print()
    print(f"as read: {len(over)} over (median {-statistics.median(over):.2f} BB), "
          f"{len(under)} under (median {statistics.median(under):.2f} BB)"
          if over and under else f"as read: {len(over)} over, {len(under)} under")
    if silent:
        total_under = sum(silent.values())
        print()
        print(f"the {total_under} hands SHORT of the pot, by how many dealt "
              f"seats the channel could not measure (under two stack reads):")
        for n in sorted(silent):
            g = under_gaps[n]
            print(f"  {n}{'+' if n == 4 else ' '} unread  {silent[n]:5} hands"
                  f"  median short {statistics.median(g):6.2f} BB")
        for k, v in explained.items():
            print(f"  short by {k}: {v} ({100 * v / total_under:.1f}%)")
        every = sorted(g for gs in under_gaps.values() for g in gs)
        if len(every) >= 10:
            cut = [every[len(every) * i // 10] for i in range(1, 10)]
            print("  shortfall deciles: "
                  + " ".join(f"{x:.2f}" for x in cut))
        for k, v in trimmed.items():
            print(f"  {k}: {v} ({100 * v / total_under:.1f}%)")
        if len(residue) >= 10:
            r = sorted(residue)
            print("  shortfall minus what the deal locator trimmed, deciles: "
                  + " ".join(f"{r[len(r) * i // 10]:+.2f}" for i in range(1, 10)))
        print("  short hands by the caption they were checked against:")
        for k in sorted(source):
            g = source_gap[k]
            sh = source_share[k]
            print(f"    {k:14} {source[k]:5} hands  median short "
                  f"{statistics.median(g):6.2f} BB  median share of the pot "
                  f"{statistics.median(sh):.3f}")
        print("  frames of flop in the record, hands checked against a flop "
              "caption:")
        for k in ("reconciling", "short", "over"):
            g = sorted(flop_seen[k])
            if len(g) >= 10:
                print(f"    {k:12} {len(g):5} hands  median {g[len(g) // 2]:4}"
                      f"  deciles " + " ".join(
                          str(g[len(g) * i // 10]) for i in range(1, 10)))
        print("  seats FIRST READ LATE and charged nothing:")
        for k in ("reconciling", "short", "over"):
            row = tardies[k]
            n = sum(row.values())
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{i}{'+' if i == 3 else ''}:{100 * row[i] / n:4.0f}%"
                    for i in sorted(row)))
        print("  seats that SAW THE FLOP and were charged nothing:")
        for k in ("reconciling", "short", "over"):
            row = mutes[k]
            n = sum(row.values())
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{i}{'+' if i == 3 else ''}:{100 * row[i] / n:4.0f}%"
                    for i in sorted(row)))
        print("  OVERSHOOTING hands, seats in for more than the whole pot:")
        n = sum(overs.values())
        for k in sorted(overs):
            print(f"    {k}{'+' if k == 3 else ' '} impossible  {overs[k]:5}"
                  f"  ({100 * overs[k] / n:4.1f}%)")
        print("  why the cap did not put them back:")
        for k, v in why.most_common():
            print(f"    {k}: {v} ({100 * v / n:.1f}%)")
        print("  room the target leaves for voluntary money, by outcome:")
        for k in ("reconciling", "short", "over"):
            g = sorted(rooms[k])
            if len(g) >= 10:
                print(f"    {k:12} {len(g):5} hands  median "
                      f"{g[len(g) // 2]:7.2f} BB  deciles " + " ".join(
                          f"{g[len(g) * i // 10]:.1f}" for i in range(1, 10)))
        if ratio:
            n = shape["impossible seats"]
            print(f"  the {n} impossible seats, by the shape of the series "
                  f"(the two overshoot lines are per HAND):")
            r = sorted(ratio)
            print("    floor / opening read, deciles: " + " ".join(
                f"{r[len(r) * i // 10]:.3f}" for i in range(1, 10)))
            print("    reads agreeing with the floor: " + "  ".join(
                f"{k}{'+' if k == 4 else ''}:{100 * support[k] / n:4.1f}%"
                for k in sorted(support)))
            for k, v in shape.items():
                if k != "impossible seats":
                    print(f"    {k}: {v} ({100 * v / n:.1f}%)")
        print("  what the channel did to the hand, by how it landed:")
        for k in ("reconciling", "short", "over"):
            row = marks[k]
            n = row.pop("hands", 0)
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{name} {100 * v / n:.0f}%" for name, v in row.items()))
        print("  seats that put money in, by how the hand landed:")
        for k in ("reconciling", "short", "over"):
            row = counted[k]
            n = sum(row.values())
            if n:
                print(f"    {k:12} " + "  ".join(
                    f"{i}{'+' if i == 5 else ''}:{100 * row[i] / n:4.0f}%"
                    for i in sorted(row)))
        if share:
            r = sorted(share)
            print("  shortfall / pot deciles: "
                  + " ".join(f"{r[len(r) * i // 10]:.3f}" for i in range(1, 10)))
        if dead:
            r = sorted(dead)
            print("  shortfall / dead money deciles: "
                  + " ".join(f"{r[len(r) * i // 10]:.2f}" for i in range(1, 10)))
    if left:
        lo = [g for g in left if g < -POT_SLACK]
        lu = [g for g in left if g > POT_SLACK]
        print(f"after both: {len(lo)} over"
              + (f" (median {-statistics.median(lo):.2f} BB)" if lo else "")
              + f", {len(lu)} under"
              + (f" (median {statistics.median(lu):.2f} BB)" if lu else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--all", action="store_true",
                    help="every hand, not only the flag-free ones")
    a = ap.parse_args()
    main(a.paths, a.fps, not a.all)
