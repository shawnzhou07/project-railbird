"""How much sample the four new preflop flags land on, and what the PFR repair cost.

Three questions, over `hand_player_stats` joined to clean hands only:

1. For `limp`, `fold_pf`, `fold_pf_raise` and `saw_showdown`, how many seat-rows
   carry an opportunity at all. A flag nobody has the chance to set is a column
   of NULLs, and the rate is only meaningful beside its denominator.
2. Why the NULLs happen for the two ladder flags, attributed to one reason each
   in the order the code tests them: not dealt, commitments not trusted, no
   corroborated button, wrong kind of seat. The split says which half of the
   pipeline to go at if the sample is too thin.
3. What `db/stats._pfr` gained and lost on 2026-12-10, when the rung stopped
   being read off the stack FALL and started being read off the TOTAL
   commitment (fall + the blind the seat posted; see `db/stats._ladder`). Both
   rules are computed over the same hands here. The expected shape is that the
   old rule credited blinds that merely called an open -- a big blind calling
   an open to 3 falls 2, alone on a rung of its own -- and that the new rule
   pays for that with coverage, because a total needs the blinds located and
   so needs a button the neighbouring hands corroborate.

Usage:
    python scripts/eval_preflop_flags.py --db out/railbird.db --out out/

The artifacts are read with a tolerant loader. A parse artifact carries the
fields of the parser that wrote it, and the corpus on this machine was written
by one whose `Commitments` had a `basis` field that the model has since
dropped; `model.Hand.from_dict` refuses an unknown key outright. Nothing
dropped this way is read by anything below -- the script prints what it
dropped, so a field that starts mattering is visible rather than silent.
"""
import argparse
import dataclasses
import glob
import json
import os
import sqlite3
import sys
from collections import Counter

sys.path.insert(0, ".")
from railbird import commitments as cm  # noqa: E402
from railbird import model as m  # noqa: E402
from railbird.db import stats  # noqa: E402

DROPPED = Counter()


def _fields(cls):
    return {f.name for f in dataclasses.fields(cls)}


def _strip(d, cls):
    for k in list(d):
        if k not in _fields(cls):
            DROPPED[f"{cls.__name__}.{k}"] += 1
            d.pop(k)
    return d


def read_hands(path):
    """Every hand in one artifact, with fields this model no longer has removed."""
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            _strip(d, m.Hand)
            _strip(d["table"], m.TableId)
            for s in d.get("seats", []):
                _strip(s, m.Seat)
            for a in d.get("actions", []):
                _strip(a, m.Action)
            for o in d.get("occlusions", []):
                _strip(o, m.Occlusion)
            for e in d.get("evidence", []):
                _strip(e, m.Evidence)
            c = d.get("commitments")
            if c:
                for x in c.get("seats", []):
                    _strip(x, m.SeatCommitment)
                for x in c.get("raisers", []):
                    _strip(x, m.RungRaiser)
                _strip(c, m.Commitments)
            yield m.Hand.from_dict(d)


def pct(n, d):
    return "n/a" if not d else f"{100 * n / d:5.1f}%"


# ---------------------------------------------------------------- 1. coverage

FLAGS = (("limp", "limp_opp"),
         ("fold_pf", "fold_pf_opp"),
         ("fold_pf_raise", "fold_pf_raise_opp"),
         # saw_showdown has no opportunity column of its own: a seat either was
         # at a showdown or was not, and the denominator PT3 would use is the
         # hands it was dealt, which is what vpip_opp is.
         ("saw_showdown", "vpip_opp"))


def coverage(conn):
    rows = conn.execute(
        "select count(*) from hand_player_stats s join hands h"
        " on h.hand_id = s.hand_id where h.validity = 'ok'").fetchone()[0]
    print(f"\n=== 1. what the flags land on ==="
          f"  ({rows} seat-rows on clean hands)\n")
    print(f"{'flag':21} {'denom':>6} {'% of rows':>10} "
          f"{'set':>7} {'rate':>7}")
    for flag, opp in FLAGS:
        d, n = conn.execute(
            f"select count({opp}), sum(case when {flag} = 1 then 1 else 0 end)"
            f" from hand_player_stats s join hands h on h.hand_id = s.hand_id"
            f" where h.validity = 'ok' and {opp} is not null").fetchone()
        label = flag if opp.startswith(flag) else f"{flag} /{opp}"
        print(f"{label:21} {d:>6} {pct(d, rows):>10} {n or 0:>7} "
              f"{pct(n or 0, d):>7}")
    three_bet_void(conn)


def three_bet_void(conn):
    """3Bet% beside the hole in it: `p_3bet_void` says how many 3bets the
    ladder SAW and could not pin on a seat. The rate is a lower bound and this
    is the only measure of by how much, so it decides whether 3Bet% is
    showable at all."""
    opp, hits, void = conn.execute(
        "select count(p_3bet_opp), sum(case when p_3bet = 1 then 1 else 0 end),"
        " sum(case when p_3bet_void = 1 then 1 else 0 end)"
        " from hand_player_stats s join hands h on h.hand_id = s.hand_id"
        " where h.validity = 'ok'").fetchone()
    hands, voided, with3 = conn.execute(
        "select count(*), sum(hv), sum(case when h3 > 0 then 1 else 0 end) from ("
        " select max(p_3bet_void) hv, sum(case when p_3bet = 1 then 1 else 0 end) h3"
        " from hand_player_stats s join hands h on h.hand_id = s.hand_id"
        " where h.validity = 'ok' group by s.hand_id)").fetchone()
    print(f"\n  3bet: {hits or 0} attributed over {opp} opportunity rows"
          f" = {pct(hits or 0, opp)}")
    print(f"        {void or 0} seat-rows voided, on {voided or 0} hand(s), against"
          f" {with3 or 0} hand(s) with an attributed 3bet")


# ------------------------------------------------------------- 2. null reasons

def null_reasons(hands):
    """Why each seat-row has no opportunity, one reason per row.

    Attributed in the order `rows()` reaches them, so the counts partition the
    seat-rows rather than overlapping: a hand with untrusted commitments is
    counted there and not again under its missing button.
    """
    out = {"limp": Counter(), "fold_pf_raise": Counter()}
    for h in hands:
        pos = stats.positions(h)
        c = h.commitments
        trusted = c is not None and c.trusted
        lad = stats._ladder(h, pos)
        for s in h.seats:
            if s.dealt_in is not True:
                for k in out:
                    out[k]["seat not dealt in"] += 1
                continue
            if not trusted:
                for k in out:
                    out[k]["hand's commitments not trusted"] += 1
                continue
            if lad is None:
                for k in out:
                    out[k]["no corroborated button (position NULL)"] += 1
                continue
            blind = pos.get(s.seat) in stats.BLINDS
            out["limp"]["seat IS a blind" if blind else "HAS the opportunity"] += 1
            if not blind:
                out["fold_pf_raise"]["seat is NOT a blind"] += 1
            elif not lad["raised"]:
                out["fold_pf_raise"]["pot was never raised"] += 1
            elif stats._fold_pf_raise(lad, s.seat, pos.get(s.seat))[1] is None:
                out["fold_pf_raise"]["this blind made the only raise"] += 1
            else:
                out["fold_pf_raise"]["HAS the opportunity"] += 1
    print("\n=== 2. why the ladder flags are NULL ===")
    for flag, counts in out.items():
        total = sum(counts.values())
        print(f"\n  {flag}  ({total} seat-rows on clean hands)")
        for reason, n in counts.most_common():
            print(f"    {n:>6}  {pct(n, total)}  {reason}")


# ------------------------------------------------------------ 3. the PFR repair

def old_pfr(hand, seat):
    """`db/stats._pfr` as it stood at 6611e3f^: alone on its OWN rung, by FALL.

    Two differences from the rule in place now, and they are separated below:
    the rung came off the stack fall with no blind added, and any rung counted
    rather than only the top one.
    """
    if stats._acted(hand, seat, "preflop", stats.AGGRESSIVE):
        return 1, 0
    c = hand.commitments
    if c is None or not c.trusted:
        return 0, 0
    mine = next((x for x in c.seats if x.seat == seat), None)
    if mine is None or mine.amount <= 1.0 + cm.RUNG_TOL:
        return 0, 0
    alone = sum(1 for x in c.seats if x.rung == mine.rung) == 1
    return (1, 1) if alone else (0, 0)


def mid_pfr(hand, seat):
    """Top rung only, still read off the FALL. Isolates the fall-vs-total half."""
    if stats._acted(hand, seat, "preflop", stats.AGGRESSIVE):
        return 1, 0
    c = hand.commitments
    if c is None or not c.trusted:
        return 0, 0
    falls = {x.seat: x.amount for x in c.seats
             if any(s.seat == x.seat and s.dealt_in is True for s in hand.seats)}
    mine = falls.get(seat)
    if mine is None or mine <= 1.0 + cm.RUNG_TOL:
        return 0, 0
    top = max(falls.values())
    if mine < top - cm.RUNG_TOL:
        return 0, 0
    return (1, 1) if stats._alone(falls, mine) else (0, 0)


POS = {stats.BB_POSITION: "big blind", stats.SB_POSITION: "small blind"}


def pfr_repair(hands):
    n = Counter()
    lost_by_pos, gained_by_pos = Counter(), Counter()
    for h in hands:
        pos = stats.positions(h)
        lad = stats._ladder(h, pos)
        trusted = h.commitments is not None and h.commitments.trusted
        for s in h.seats:
            if s.dealt_in is not True:
                continue
            n["opportunity"] += 1
            new, new_money = stats._pfr(h, s.seat, lad)
            old, old_money = old_pfr(h, s.seat)
            mid, mid_money = mid_pfr(h, s.seat)
            n["pfr new"] += new
            n["pfr old"] += old
            n["pfr mid"] += mid
            n["from_money new"] += new_money
            n["from_money old"] += old_money
            n["from_money mid"] += mid_money
            if old and not new:
                n["old credited, new does not"] += 1
                lost_by_pos[POS.get(pos.get(s.seat), "not a blind")] += 1
                # Lost to coverage rather than to the repair: the money said
                # the same thing, there is just no button to place the blinds.
                if trusted and lad is None:
                    n["  of which: lost purely to the button gate"] += 1
            if old_money and not new_money:
                # The money channel's own loss, which is the one that matters:
                # these are raises nothing else witnessed.
                n["from_money rows the new rule loses"] += 1
                if trusted and lad is None:
                    n["  of those: lost purely to the button gate"] += 1
            if new and not old:
                n["new credits, old did not"] += 1
                gained_by_pos[POS.get(pos.get(s.seat), "not a blind")] += 1
    d = n["opportunity"]
    print("\n=== 3. the PFR repair: rung off the FALL vs off the TOTAL ===")
    print(f"\n  {d} dealt seat-rows on clean hands\n")
    for rule in ("old", "mid", "new"):
        print(f"    PFR {rule:3}  {n[f'pfr {rule}']:>5}  {pct(n[f'pfr {rule}'], d)}"
              f"   of which from money: {n[f'from_money {rule}']:>5}")
    print("\n    old = alone on its own rung, by stack fall   (6611e3f^)")
    print("    mid = alone on the TOP rung, by stack fall   (the half-way rule)")
    print("    new = alone on the TOP rung, by TOTAL commitment\n")
    for key in ("old credited, new does not",
                "  of which: lost purely to the button gate",
                "new credits, old did not",
                "from_money rows the new rule loses",
                "  of those: lost purely to the button gate"):
        print(f"    {n[key]:>5}  {key.strip()}" if key.startswith(" ")
              else f"    {n[key]:>5}  {key}")
    print("\n    raises the old rule credited and the new one does not, by seat:")
    for p, c in lost_by_pos.most_common():
        print(f"      {c:>5}  {p}")
    print("\n    raises the new rule credits and the old one did not, by seat:")
    for p, c in gained_by_pos.most_common():
        print(f"      {c:>5}  {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="out/railbird.db")
    ap.add_argument("--out", default="out", help="folder of *.jsonl artifacts")
    a = ap.parse_args()

    conn = sqlite3.connect(a.db)
    v, hands_n, ok = conn.execute(
        "select (select count(*) from videos), (select count(*) from hands),"
        " (select count(*) from hands where validity = 'ok')").fetchone()
    print(f"corpus: {v} recordings, {hands_n} hands, {ok} clean "
          f"({pct(ok, hands_n)})   db={a.db}")

    clean = {r[0] for r in conn.execute(
        "select hand_id from hands where validity = 'ok'")}
    artifacts = sorted(glob.glob(os.path.join(a.out, "*.jsonl")))
    hands = [h for p in artifacts for h in read_hands(p)
             if h.hand_id in clean]
    print(f"        {len(artifacts)} artifacts, {len(hands)} clean hands re-read")
    if DROPPED:
        print("        fields dropped as unknown to this model: "
              + ", ".join(f"{k}x{v}" for k, v in DROPPED.most_common()))

    coverage(conn)
    null_reasons(hands)
    pfr_repair(hands)


if __name__ == "__main__":
    main()
