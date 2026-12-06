"""The PT4-shaped stat battery, as pure aggregates over `hand_player_stats`.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.] Keyed on `player_id`, so
it goes dark with identity resolution off rather than returning anything
wrong.

Every rate here is `sum(flag) / sum(opportunity_flag)` over the flag table and
nothing else -- no SQL over raw `actions`, which is the point of the flag
model (docs/stats.md 2, railbird/db/stats.py).

Three things this module does that an ordinary stats page does not, all of
them required by docs/stats.md and none of them optional:

1. **Both halves of every ratio are filtered `IS NOT NULL`**, and the rows
   that were dropped for being unobserved are counted and returned. A hand can
   be clean overall and still have an unreadable flop.
2. **Nothing is published as a bare percentage.** Every rate carries `k` and
   `n`, and a per-stat minimum `n` below which the UI greys it out. The
   minimum is not a taste call: it is the sample a proportion needs to reach a
   +/-10 point 95% interval at that stat's typical rate, which is still a
   coarse number -- it is a floor on absurdity, not on usefulness.
3. **A stat that cannot be computed honestly is listed as blocked, with the
   reason, rather than shown as 0.** A page of zeros reads as "this player
   never 3-bets". The blocked list is most of PT3's battery and that is the
   accurate picture of what this parser witnesses today.
"""

from __future__ import annotations

import math
import sqlite3

# A stat's displayed value is suppressed below the sample a proportion needs
# for a +/-HALF_WIDTH 95% interval at its typical rate:  n = 1.96^2 p(1-p)/w^2
HALF_WIDTH = 0.10
Z2 = 1.96 ** 2


def min_n(typical: float) -> int:
    return math.ceil(Z2 * typical * (1 - typical) / HALF_WIDTH ** 2)


class Rate:
    """A rate as (numerator column, denominator column) over the flag table."""

    kind = "rate"

    def __init__(self, key, label, num, den, typical, note=""):
        self.key, self.label = key, label
        self.num, self.den = num, den
        self.typical, self.note = typical, note
        self.min_n = min_n(typical)

    def select(self) -> str:
        both = f"{self.num} IS NOT NULL AND {self.den} IS NOT NULL"
        return (f"SUM(CASE WHEN {both} THEN {self.num} END) AS {self.key}_k,"
                f"SUM(CASE WHEN {both} THEN {self.den} END) AS {self.key}_n,"
                f"SUM(CASE WHEN NOT ({both}) THEN 1 ELSE 0 END) AS {self.key}_unobserved")

    def read(self, row) -> dict:
        k, n = row[f"{self.key}_k"] or 0, row[f"{self.key}_n"] or 0
        return {
            "key": self.key, "label": self.label, "kind": "rate",
            "note": self.note,
            "k": k, "n": n,
            "value": None if not n else round(100 * k / n, 1),
            "min_n": self.min_n,
            "readable": n >= self.min_n,
            "unobserved": row[f"{self.key}_unobserved"] or 0,
        }


class Count:
    """A plain count. No denominator, so no rate and no minimum sample."""

    kind = "count"

    def __init__(self, key, label, col, note=""):
        self.key, self.label, self.col, self.note = key, label, col, note

    def select(self) -> str:
        return f"SUM({self.col}) AS {self.key}_k"

    def read(self, row) -> dict:
        return {"key": self.key, "label": self.label, "kind": "count",
                "note": self.note, "k": row[f"{self.key}_k"] or 0,
                "n": None, "value": None, "readable": True, "unobserved": 0}


ORDER = ("needs the ORDER of actions within a street, which this parser does "
         "not witness for every hand")
AGGRESSOR = ("needs to know who made the last bet on the previous street, "
             "which needs action order")
CHECKS = ("needs checks, which leave no label on the felt and are the worst-"
          "detected action there is -- a ratio over them is biased, not noisy")
MONEY = ("needs the pot attributed to a player. No such field and no detector "
         "exists anywhere in this system (Gate C)")

# Said once per tab rather than on every count row. It applies to all of
# them equally and the repetition buried the stats.
COUNTS_NOTE = ("The counts are what the player was SEEN doing, which is a "
               "lower bound and not a tally: the bet label is unreadable on "
               "roughly 60% of lit seat-frames and a check leaves no label on "
               "the felt at all. No aggression ratio is computed from them -- "
               "the under-detection is not uniform across kinds, checks fare "
               "worst, so a ratio over them is biased rather than noisy. An "
               "all-in is counted under its own name and added to neither "
               "bets nor raises, because which one it was is not recorded.")


def _street_tab(key, label, letter, saw, fold, fold_opp, saw_typical,
                fold_typical, cbet, extra_blocked=()):
    return {
        "key": key, "label": label,
        "stats": [
            Rate(f"saw_{key}", f"Saw {label} %", f"s.{saw}", "s.vpip_opp",
                 saw_typical,
                 "Still holding cards when the street came down. Presence "
                 "only -- it needs no action order, which is why it is here."),
            Rate(f"fold_{key}", f"Fold {label}", f"s.{fold}", f"s.{fold_opp}",
                 fold_typical,
                 "DERIVED FROM PRESENCE: in on this street, gone by the next. "
                 "It cannot tell a fold from a disconnect or a sit-out, and "
                 "it only counts when the board actually reached the next "
                 "street."),
            Count(f"cnt_{key}_bet", "Bets seen", f"s.cnt_{letter}_bet"),
            Count(f"cnt_{key}_raise", "Raises seen", f"s.cnt_{letter}_raise"),
            Count(f"cnt_{key}_call", "Calls seen", f"s.cnt_{letter}_call"),
            Count(f"cnt_{key}_check", "Checks seen", f"s.cnt_{letter}_check"),
            Count(f"cnt_{key}_fold", "Folds seen", f"s.cnt_{letter}_fold"),
        ],
        "note": COUNTS_NOTE,
        "blocked": [
            (cbet, AGGRESSOR),
            (f"Fold to {label} CBet", AGGRESSOR),
            (f"Call {label} CBet", AGGRESSOR),
            (f"Raise {label} CBet", AGGRESSOR),
            (f"Check Raise {label}", ORDER),
            (f"Bet {label}", CHECKS),
            (f"Fold to {label} Bet", ORDER),
            (f"Call {label} Bet", ORDER),
            (f"Raise {label} Bet", ORDER),
            (f"Fold to {label} Raise", ORDER),
            (f"AF {label}", CHECKS),
            (f"AFq {label}", CHECKS),
            *extra_blocked,
        ],
    }


def tabs() -> list[dict]:
    """The battery, grouped the way PT4 groups it: one tab per street."""
    return [
        {
            "key": "preflop", "label": "Preflop",
            "stats": [
                Rate("vpip", "VPIP", "s.vpip", "s.vpip_opp", 0.25,
                     "Put money in preflop by choice. Blinds and antes do not "
                     "count, so a big blind who checks is correctly 0. "
                     "Denominator is every hand dealt, not every opportunity."),
                Rate("pfr", "PFR", "s.pfr", "s.pfr_opp", 0.18,
                     "Raised preflop, in any spot. A LOWER BOUND -- it rests "
                     "entirely on a read action, with no rule of poker to "
                     "recover the ones the CV missed."),
                Count("cnt_p_raise", "Raises seen", "s.cnt_p_raise"),
                Count("cnt_p_call", "Calls seen", "s.cnt_p_call"),
                Count("cnt_p_fold", "Folds seen", "s.cnt_p_fold"),
                Count("vpip_inferred", "VPIP from the flop rule",
                      "s.vpip_inferred",
                      "Of the VPIP hands above, how many were counted because "
                      "the player held cards on the flop rather than because "
                      "an action was read. Nobody but the big blind sees a "
                      "flop for free, so this is a rule of poker, not a "
                      "guess -- but it is a different kind of evidence and is "
                      "shown separately."),
            ],
            "blocked": [
                ("3Bet Preflop", ORDER),
                ("Fold to PF 3Bet", ORDER),
                ("4Bet+ Preflop", ORDER),
                ("RFI", ORDER),
                ("Cold Call PF", ORDER),
                ("Limp PF", ORDER),
                ("Att To Steal", ORDER),
                ("Fold SB to Steal", ORDER),
                ("Fold BB to Steal", ORDER),
                ("Fold BB to SB Steal", ORDER),
                ("Steal Success", ORDER),
                ("VP$IP SB", ORDER),
                ("AF / AFq Preflop", CHECKS),
            ],
            "note": COUNTS_NOTE,
        },
        _street_tab("flop", "Flop", "f", "saw_flop", "fold_flop",
                    "fold_flop_opp", 0.25, 0.35, "CBet Flop",
                    extra_blocked=[("Donk Flop", AGGRESSOR)]),
        _street_tab("turn", "Turn", "t", "saw_turn", "fold_turn",
                    "fold_turn_opp", 0.15, 0.30, "CBet Turn",
                    extra_blocked=[("Donk Turn", AGGRESSOR),
                                   ("Float Turn", AGGRESSOR)]),
        _street_tab("river", "River", "r", "saw_river", "fold_river",
                    "fold_river_opp", 0.10, 0.25, "CBet River",
                    extra_blocked=[("Donk River", AGGRESSOR),
                                   ("Float River", AGGRESSOR)]),
        {
            "key": "showdown", "label": "Showdown",
            "stats": [
                Rate("wtsd", "WTSD", "s.wtsd", "s.wtsd_opp", 0.28,
                     "Went to showdown, of the flops seen. Presence only, and "
                     "with WTSD the single most informative stat available "
                     "without action order."),
                Count("cnt_showdown", "Showdowns seen", "s.saw_showdown",
                      "Held cards at the end of a hand that reached the "
                      "river."),
            ],
            "blocked": [
                ("W$SD", MONEY),
                ("W$WSF", MONEY),
                ("Win %", MONEY),
                ("Amount Won / $ per hand / bb per 100", MONEY),
                ("Rake / MGR", MONEY),
            ],
            "note": (
                "Everything in the money family is blocked on the same "
                "missing thing: the pot attributed to a player. "
                "`hands.pot` is the pot SIZE read off the felt, not who won "
                "it, and there is no showdown-winner detector and no "
                "stack-delta-across-the-boundary read. Nothing here can be "
                "approximated from what exists."),
        },
    ]


def player_battery(conn: sqlite3.Connection, player_id: str,
                   max_seats: int = 9) -> dict:
    """Every computable stat for one opponent, at ONE table size.

    The table size is part of the stat and not a footnote: position is
    relative to the blinds and the number of players still to act behind you
    is what VPIP is a judgement about, so the same number means different
    things at 6-max and 9-max. Mixing them would describe neither.
    """
    spec = tabs()
    items = [it for t in spec for it in t["stats"]]
    select = ",".join(it.select() for it in items)
    row = conn.execute(f"""
        SELECT COUNT(*) AS dealt, {select}
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
         WHERE s.player_id = ? AND h.validity = 'ok'
           AND s.vpip_opp = 1 AND ts.max_seats = ?""",
        (player_id, max_seats)).fetchone()

    out_tabs = []
    for t in spec:
        out_tabs.append({
            "key": t["key"], "label": t["label"],
            "note": t.get("note", ""),
            "stats": [it.read(row) for it in t["stats"]],
            "blocked": [{"label": lbl, "reason": why} for lbl, why in t["blocked"]],
        })
    return {
        "dealt": row["dealt"] or 0,
        "table_size": max_seats,
        "table_size_label": f"{max_seats}-max",
        "half_width": HALF_WIDTH,
        "tabs": out_tabs,
        # Position is computed and stored, and is deliberately NOT offered as
        # a split. It depends on button_seat, whose failure mode is a
        # single-frame excursion to a neighbouring seat, and that error rate
        # has NOT been measured. A wrong button shifts every position in the
        # hand by one, which moves hands between buckets rather than blurring
        # them -- an unmeasured systematic shift is worse here than noise.
        "position_note": (
            "Not split by position. Position is computed from the button, "
            "whose error rate has not been measured, and a wrong button "
            "shifts every position in a hand by one -- that moves hands "
            "between buckets instead of blurring them, so it would corrupt "
            "a positional split rather than widen it."),
    }
