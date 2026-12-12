"""Score the PREFLOP BATTERY against the hands a person checked by eye.

`truth_compare.py` deliberately compares nothing derived -- board, actions and
names only -- so that one underlying fault is not reported twice. That is the
right rule for it and it leaves a gap: the nineteen flags added in
docs/stats.md 23 have never been checked against anything but their own
arithmetic, and a reading can be perfectly self-consistent and wrong.

This closes it without breaking that rule, by not going through the parse at
all. `oracle` derives the expected flags FROM THE TRUTH TRANSCRIPT -- the
ordered preflop actions with their amounts, which is everything the
definitions in docs/stats.md 5.1 and 5.2 need -- and nothing in it reads
`db/paths.py`, `db/stats.py` or the commitment channel. Two independent
implementations of one definition agreeing is the point; if the oracle simply
called the battery it would agree with itself.

THREE VERDICTS, the same three and for the same reason
------------------------------------------------------
    agreed    the battery's flag equals the transcript's
    missing   the battery has None there -- a gate refused the hand
    WRONG     the battery has a different number

Only WRONG is a defect in a stat. `missing` is the gate ladder doing its job
and is measured by `path_census.py`, not here: a hand whose money does not
reconcile or whose button is not corroborated scores NOBODY, by design.

WHAT IT CANNOT TELL YOU YET
---------------------------
The corpus of checked hands is TWO hands. That is enough to have found a real
defect and nowhere near enough to quote an agreement rate, so this prints
counts and never a percentage. Everything in it scales: check more hands on
the review page and the same command says more.

    python scripts/truth_stats.py DATA/truth DATA/out
"""

import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from railbird import truth as T, truth_compare as TC
from railbird.export import read_hands
from railbird.db import stats

BLIND = {"post"}

def oracle(th):
    """Expected flags per seat, from the transcript."""
    pre = [a for a in th.actions if a.street == "preflop"]
    posts = [a for a in pre if a.kind == "post"]
    acts  = [a for a in pre if a.kind != "post"]
    if len(posts) < 2: return None, None
    sb_seat, bb_seat = posts[0].seat, posts[-1].seat
    dealt = sorted({a.seat for a in pre})
    if sb_seat not in dealt: return None, None
    i = dealt.index(sb_seat)
    ring = dealt[i-1:] + dealt[:i-1]          # button first
    n = len(ring)
    pos = {}
    for k, s in enumerate(ring):
        pos[s] = 0 if k == 0 else (9 if k == 1 else (8 if k == 2 else n - k))
    CO, BTN = 1, 0
    f = {s: {} for s in dealt}
    def put(s, k, v): f[s][k] = v

    n_raises = n_limps = 0
    top = 1.0                      # the level owed
    open_seat = tbet_seat = None
    open_amt = tbet_amt = None
    cold_callers = 0
    voluntary = set()
    for a in acts:
        s = a.seat
        faced = n_raises
        is_blind = s in (sb_seat, bb_seat)
        if faced == 0 and n_limps == 0:
            put(s, "rfi_opp", 1); put(s, "rfi", int(a.kind == "raise"))
            if pos[s] in (CO, BTN, 9):
                put(s, "steal_att_opp", 1)
                put(s, "steal_att", int(a.kind == "raise"))
        if faced == 0 and n_limps >= 1:
            put(s, "isolate_opp", 1); put(s, "isolate", int(a.kind == "raise"))
            put(s, "over_limp_opp", 1); put(s, "over_limp", int(a.kind == "call"))
        if faced == 1:
            put(s, "fold_rfi_opp", 1); put(s, "fold_rfi", int(a.kind == "fold"))
            put(s, "p_3bet_opp", 1);  put(s, "p_3bet", int(a.kind == "raise"))
            if a.kind == "raise":
                put(s, "p_3bet_ip" if _ip(pos[s], pos[open_seat], ring) else "p_3bet_oop", 1)
                put(s, "p_3bet_size", a.amount)
                if open_amt: put(s, "p_3bet_mult", round(a.amount/open_amt, 2))
                if cold_callers: put(s, "squeeze", 1)
                tbet_seat, tbet_amt = s, a.amount
            if cold_callers: put(s, "squeeze_opp", 1)
            if not is_blind:
                put(s, "cold_call_opp", 1); put(s, "cold_call", int(a.kind == "call"))
                if a.kind == "call": cold_callers += 1
            if s == bb_seat: put(s, "defend_bb_opp", 1); put(s, "defend_bb", int(a.kind != "fold"))
            if s == sb_seat: put(s, "defend_sb_opp", 1); put(s, "defend_sb", int(a.kind != "fold"))
            if f[open_seat].get("steal_att") == 1 and cold_callers == 0:
                if s == bb_seat: put(s, "fold_bb_steal_opp", 1); put(s, "fold_bb_steal", int(a.kind=="fold"))
                if s == sb_seat: put(s, "fold_sb_steal_opp", 1); put(s, "fold_sb_steal", int(a.kind=="fold"))
        if faced == 2:
            put(s, "p_4bet_opp", 1); put(s, "p_4bet", int(a.kind == "raise"))
            if s == open_seat:
                put(s, "fold_3bet_opp", 1); put(s, "fold_3bet", int(a.kind == "fold"))
                put(s, "call_3bet_opp", 1); put(s, "call_3bet", int(a.kind == "call"))
            if s in (sb_seat, bb_seat) and f.get(tbet_seat, {}).get("squeeze") == 1:
                put(s, "fold_squeeze_opp", 1); put(s, "fold_squeeze", int(a.kind=="fold"))
        if faced >= 3 and s == tbet_seat:
            put(s, "fold_4bet_opp", 1); put(s, "fold_4bet", int(a.kind == "fold"))
        if a.kind == "raise":
            if n_raises == 0:
                open_seat, open_amt = s, a.amount
                put(s, "open_size", a.amount)
            n_raises += 1; top = a.amount; voluntary.add(s)
        elif a.kind == "call":
            if n_raises == 0 and abs((a.amount or 1.0) - 1.0) < 0.01: n_limps += 1
            voluntary.add(s)
    # steal success: the stealer raised first in and nobody came along
    if open_seat is not None and f[open_seat].get("steal_att") == 1:
        f[open_seat]["steal_success"] = int(n_raises == 1 and not
            any(a.kind == "call" for a in acts[[x.seat for x in acts].index(open_seat)+1:]))
    for s in dealt:
        put(s, "vpip", int(s in voluntary))
        put(s, "pfr", int(any(a.seat == s and a.kind == "raise" for a in acts)))
        put(s, "limp", int(s in voluntary and not f[s]["pfr"]
                           and any(a.seat == s and a.kind == "call"
                                   and n_raises == 0 for a in acts)))
    return f, pos

def _ip(p, popen, ring):
    """Is p closer to the button (acts later) than popen? Blinds act last
    preflop but are OUT of position by seat, which is what IP/OOP means."""
    order = {s: i for i, s in enumerate(ring)}   # button first = latest
    def rank(x):
        return {0: 100, 9: -2, 8: -1}.get(x, 100 - x)
    return rank(p) > rank(popen)

def main(truthdir, artifacts):
    import glob, os
    c = Counter(); lines = []; per = {}
    for tp in sorted(glob.glob(os.path.join(truthdir, "*.txt"))):
        tf = T.parse_file(tp)
        art = os.path.join(artifacts, tf.video_id + ".jsonl")
        if not os.path.exists(art):
            print("no artifact for", tf.video_id); continue
        hands = list(read_hands(art))
        for th, h in TC.pair(tf, hands):
            if h is None:
                print("UNPAIRED", tf.video_id, th.pool, th.table_no); continue
            want, pos = oracle(th)
            if want is None:
                print("could not oracle", th.key)
                continue
            c["hands"] += 1
            rows = {r["seat"]: r for r in stats.rows(h)}
            print("\n=== %s %s %s  hand %s" % (tf.video_id[:8], th.pool, th.table_no, h.hand_id[:10]))
            print("    parse: button=%s reconciled=%s ring=%s" % (
                h.button_seat,
                h.commitments.trusted if h.commitments else None,
                stats.ring(h)))
            for seat in sorted(want):
                got = rows.get(seat, {})
                for k, v in sorted(want[seat].items()):
                    g = got.get(k)
                    if g is None: verdict = "--"; c["missing"] += 1
                    elif abs((g or 0) - (v or 0)) < 0.011: verdict = "ok"; c["agreed"] += 1
                    else: verdict = "WRONG"; c["WRONG"] += 1
                    t = per.setdefault(k.replace("_opp", ""), Counter())
                    t[{"ok": "agreed", "--": "missing"}.get(verdict, "WRONG")] += 1
                    if verdict != "ok":
                        lines.append("  %-6s s%-2d %-16s want %-6s got %s"
                                     % (verdict, seat, k, v, g))
            print("\n".join(l for l in lines)); lines = []
    print("\nPER STAT (flag instances over the checked hands)")
    for k in sorted(per):
        t = per[k]
        print("  %-18s agreed %3d  missing %3d  WRONG %3d"
              % (k, t["agreed"], t["missing"], t["WRONG"]))
    print("\nTOTAL agreed %d  missing %d  WRONG %d"
          % (c["agreed"], c["missing"], c["WRONG"]))
    print("\nNo percentage is printed: the checked corpus is %d hands."
          % c["hands"])
    return 1 if c["WRONG"] else 0

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
