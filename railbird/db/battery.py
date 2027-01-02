"""The PT4-shaped stat battery, as pure aggregates over `hand_player_stats`.

Keyed on whichever seat-hands the caller names: a resolved `player_id` for an
opponent, which is [REGISTRY SEAM -- see the scope note in CLAUDE.md] and goes
dark with identity resolution off rather than returning anything wrong, or
`hands.hero_seat` for the hero, which needs no registry at all because the
hero's seat is found by the colour GG draws its own name in. Same gates, same
rates, same notes either way -- see `_battery`.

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

from . import potshape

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


class Ratio:
    """A ratio of two counts, not a proportion: AF and nothing else so far.

    It needs its own kind because the page formats a rate as a percentage and
    AF is routinely above 1 -- 2.5 shown as "250%" would be read as a bug.
    Both terms are SUMS over the flag table rather than per-hand flags, so
    `n` here is the number of calls, which is also the right thing to judge
    the sample on: the numerator can be large while the denominator is two.

    `min_n` is a stated judgement rather than a derived one. A rate's minimum
    comes from a binomial interval, which a ratio of two unbounded counts does
    not have, so the number below is the one PT3 users treat as the point an
    AF stops moving around, and the note says so.
    """

    kind = "ratio"

    def __init__(self, key, label, num, den, *, min_n, note=""):
        self.key, self.label = key, label
        self.num, self.den = num, den
        self.min_n, self.note = min_n, note

    def select(self) -> str:
        both = f"{self.num} IS NOT NULL AND {self.den} IS NOT NULL"
        return (f"SUM(CASE WHEN {both} THEN {self.num} END) AS {self.key}_k,"
                f"SUM(CASE WHEN {both} THEN {self.den} END) AS {self.key}_n,"
                f"SUM(CASE WHEN NOT ({both}) THEN 1 ELSE 0 END)"
                f" AS {self.key}_unobserved")

    def read(self, row) -> dict:
        k, n = row[f"{self.key}_k"] or 0, row[f"{self.key}_n"] or 0
        return {
            "key": self.key, "label": self.label, "kind": "ratio",
            "note": self.note,
            "k": k, "n": n,
            "value": None if not n else round(k / n, 2),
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


class Mean:
    """The mean of a per-hand quantity, not a proportion.

    bb/100 is the only stat in the battery that is not `did / could have`,
    and it needs its own minimum sample for a reason worth stating on the
    page rather than hiding in a constant: a win rate's spread is enormous
    next to its size. At a per-hand standard deviation of `sd` big blinds,
    a +/-`half_width` bb/100 interval needs n = (1.96 sd / (half_width/100))^2
    hands, which for any realistic pair of numbers is tens of thousands --
    far past anything this corpus will hold. The number is still worth
    showing, because the SUM is exact arithmetic over what the stacks said;
    what the sample does not support is reading it as a win rate.
    """

    kind = "mean"

    def __init__(self, key, label, col, *, scale=1.0, sd=0.0, half_width=0.0,
                 note=""):
        self.key, self.label, self.col = key, label, col
        self.scale, self.note = scale, note
        self.sd, self.half_width = sd, half_width
        self.min_n = (math.ceil((1.96 * sd / (half_width / scale)) ** 2)
                      if sd and half_width and scale else 0)

    def select(self) -> str:
        return (f"SUM({self.col}) AS {self.key}_k,"
                f"COUNT({self.col}) AS {self.key}_n")

    def read(self, row) -> dict:
        k, n = row[f"{self.key}_k"], row[f"{self.key}_n"] or 0
        return {
            "key": self.key, "label": self.label, "kind": "mean",
            "note": self.note,
            "k": None if k is None else round(k, 2), "n": n,
            "value": None if not n else round(self.scale * k / n, 1),
            "min_n": self.min_n,
            "readable": n >= self.min_n,
            "unobserved": 0,
        }


# AF, which is a ratio and not a rate, and whose terms come off the replayed
# round rather than off the badge channel. The old blocked reasons were
# COUNTS_BIAS preflop and unreadable checks per street; the second was simply
# the wrong reason, since AF = (bets + raises) / calls never touches a check.
AF_NOTE = (
    "Aggression factor: (bets + raises) / calls, counted off the replayed "
    "betting round rather than off chip labels. The round is read only where "
    "the money reconciled, so inside it these counts are exact. Judge it on "
    "the number of calls shown beside it; 30 is a stated minimum, not a "
    "binomial interval.")
AF_MIN_N = 30

# MEASURED, and it is the reason AFq carries a warning rather than just a
# minimum sample. A street is read only where its money reconciled, and over
# 22 recordings a street somebody BET reconciled 39.0% of the time against
# 82.6% for a street nobody bet -- a bet is another stack fall to get right,
# and a missed one refuses the street. So the streets that get read
# over-represent the checked ones two to one (1574 unbet against 651 bet), and
# any rate whose numerator lives on bet streets while its denominator spans
# both is pulled DOWN by the mix.
#
# AF is not affected: both its terms live on bet streets, so the mix cancels.
# AFq and Bet are, and worse for an aggressive player than for a passive one,
# since it is their own betting that makes a street hard to read. The measured
# 12.3% postflop AFq is therefore a floor rather than an estimate -- correcting
# for the read rate puts it near 19% -- and the fix is upstream, in the street
# channel's reconciliation rate, not here.
MIX_BIAS = (
    "Read as a floor. A street is scored only where its money reconciled, and "
    "a street somebody bet reconciles less often than one nobody bet (72% "
    "against 83%), so the streets that survive over-represent the checked "
    "ones and pull this rate down. AF beside it is immune, since both its "
    "terms live on bet streets.")

# The witness that took AFq and Bet off the blocked list. It is one note,
# because both stats were blocked on one observation and both now rest on it.
CHECK_NOTE = (
    "The checks here are witnessed, not assumed. On a round somebody bet, the "
    "money reconciling witnesses them; on an unbet round the check has to "
    "have been seen, as an amber action pill or a stack read twice and never "
    "moving. Where neither was seen the seat-round is counted as unobserved "
    "beside the rate.")

ORDER = ("needs the ORDER of actions within a street, which this parser does "
         "not witness for every hand")
# The one check a replayed street cannot witness, and so the whole of what is
# left blocked postflop. It REPLACES the old blanket "checks are the worst-
# detected action there is", which was written against the badge channel and
# is now the wrong reason: inside a street whose money reconciled and whose
# replay closed, a seat seen holding cards with nothing in and nothing owed
# DID check. The exception is a street nobody bet -- the final level is zero,
# nothing is left owing, and a seat that checked is indistinguishable from one
# whose stack was never read. Every frequency that divides by checks needs
# exactly those streets in its denominator.
UNBET_CHECKS = (
    "needs a CHECK on a street nobody bet, which is the one action a "
    "replayed street cannot witness: with no bet the final level is zero and "
    "nothing is owed, so a seat that checked looks identical to a seat whose "
    "stack was never read. Every other check in this battery IS witnessed -- "
    "the street's money reconciled against two pot captions and the replay "
    "accounted for every chip -- which is how Check Raise and Float ship "
    "while the frequencies that divide by checks do not")
AGGRESSOR = ("needs to know who made the last bet on the previous street, "
             "which needs action order")
MONEY = ("needs the pot attributed to a player. No such field and no detector "
         "exists anywhere in this system (Gate C)")
# AF is (bets + raises) / calls and so does not touch a check, which is why it
# is split out from AFq rather than sharing its reason. What blocks it is
# different and weaker: every term is a lower bound, and the three are not
# under-detected at the same rate, so the ratio is skewed by an unknown
# factor rather than merely noisy. Measurable, and not measured.
COUNTS_BIAS = ("every term is a count of what was SEEN, and bets, raises and "
               "calls are not under-detected at the same rate -- the ratio "
               "is skewed by an unmeasured factor, not just noisy")
# These four were blocked on ORDER, which is no longer the accurate reason and
# was hiding how close they are. The stack channel (railbird/commitments.py)
# reads each seat's preflop commitment from its stack and reconciles the total
# against the pot, so on hands that reconcile the LADDER is known -- how many
# raises there were, and what each one was to. Whether a 3bet happened in a
# hand is therefore available; 28 of 84 reconciled hands contain one.
#
# What is missing is whose it was. Everyone who ends a betting round on the
# same rung has matched the same amount, so the rung alone cannot separate the
# 3bettor from the player who called the 3bet, and the only separator is which
# of them got there first. Measured against the badge channel that attribution
# agrees on 65% of opens and 44% of 3bets -- near a coin flip for the one that
# matters, and the comparison is itself confounded because the badge channel
# is a lower bound, so the two cannot even be aligned rung by rung.
#
# A per-player 3bet% needs a named player, so it stays blocked. The one
# inference that IS sound needs no timing and is used: a seat ALONE on a rung
# cannot have been calling. That recovers PFR, not 3bet.
ATTRIBUTION = (
    "the ladder is known on hands whose stacks reconcile with the pot -- how "
    "many raises there were -- but not WHOSE: everyone left on a rung matched "
    "the same amount, so they are ordered by when each stack moved. Checked "
    "against the badge channel on the hands where the two agree how many "
    "raises there were, that names the OPENER correctly 11 times in 13 and "
    "the 3bettor 2 times in 4. The opener looks usable and the 3bettor has no "
    "sample at all; neither is a denominator yet, and more footage is what "
    "would settle it rather than more code")

# Carried by every rate that comes off the preflop ladder (railbird/db/
# ladder.py). It is the gate those three have in common and it is the first
# thing to read before believing any of them.
LADDER_NOTE = (
    "From the money: the stack channel reads each seat's preflop commitment "
    "and reconciles the total against the pot caption, which gives the "
    "ladder. A raise is attributed only where its rung is unshared, so these "
    "cover hands that reconcile, have a corroborated button and have no "
    "4bet.")

# Carried by every stat that comes off the stack deltas (railbird/pots.py).
POT_NOTE = (
    "From the stacks, not from a showdown: what this seat's stack lost or "
    "gained across the hand boundary. Counted only where every dealt seat's "
    "stack paired and the nets conserved against the pot caption. A win must "
    "clear one big blind, so a walked big blind is refused rather than "
    "guessed.")

BLIND_POSTED = (
    "the net already includes the blinds, so adding them back needs the blind "
    "each seat POSTED, which needs its position and so a corroborated button "
    "-- strictly fewer hands than the amount won itself is available on")

RAKE = ("the rake is not rendered anywhere on the felt. It is inside every "
        "net here, as it is in a real win rate, but it cannot be separated "
        "out or reported on its own")

# Carried by every rate that comes off the REPLAY (railbird/db/paths.py). It
# is a different and stronger basis than LADDER_NOTE describes, and the
# difference is worth stating on the page rather than in a docstring: the
# raiser of a rung is named by the TURN ORDER, which is the rules of poker,
# and not by which stack moved first, which was measured at a coin flip for
# the 3bettor.
PATH_NOTE = (
    "From a replay of the betting round over each seat's commitment "
    "trajectory, so a raiser is named by the betting order rather than by "
    "whose stack moved first. The replay has to close, and a hand whose story "
    "will not close is refused (counted as 'Hands the replay refused'). It "
    "also needs the money to reconcile and the button corroborated.")

# Computable, and an artefact rather than a statistic -- which is a different
# reason from everything else on the blocked list and worth stating as such.
FOLD_TO_3BET = (
    "computable and would be a lie. A 3bet can only be attributed to a seat "
    "where its rung is unshared, and an unshared rung means nobody matched "
    "it -- so on every hand this could be computed from, everyone who faced "
    "the 3bet folded, and the number would read 100% whatever the player "
    "does. It measures which hands survive attribution, not anybody's folding")

# Said once per tab rather than on every count row. It applies to all of
# them equally and the repetition buried the stats.
COUNTS_NOTE = ("What the player was SEEN doing: a lower bound, not a tally. "
               "The bet label is unreadable on roughly 60% of lit "
               "seat-frames. An all-in is counted under its own name, since "
               "whether it was a bet or a raise is not recorded.")


# Carried by the three postflop rates. The street channel's gate is NOT the
# preflop one and saying so matters: a street reconciles against a DIFFERENCE
# of two pot captions, which is a narrower check, so these can be available on
# fewer hands than the preflop family even though they need no blind located.
STREET_NOTE = (
    "From the money on this street, replayed: the street opens with nobody "
    "owing anything, so a stack fall is a commitment outright and a bet is a "
    "raise over nothing. Read only where its commitments reconciled against "
    "the pot caption. Where the button is unknown, only the cells no seating "
    "order could change are filled.")


# PT4 asks three of its flop questions again with the pot shape as a
# condition: a continuation bet into a reopened pot is a different decision
# from one into a limped or single-raised pot, and the popup prints both.
#
# No new column and no new read. `hand_shape` already classifies every shaped
# hand (railbird/db/potshape.py) and the cbet flags already exist, so this is
# a join. What it inherits is the shape's own gates -- a hand whose money did
# not reconcile or whose button was not corroborated has no shape at all.
#
# The NULL is the careful bit. A hand that HAS a shape and is not a 3bet pot
# scores 0 of 0: it was asked and it did not qualify, which is not the same
# as not being watched. A hand with no shape scores NULL in both halves and
# is reported as unobserved, because we genuinely do not know which pot it
# was. Writing the first case as NULL too would report every single-raised
# pot in the corpus as an unread hand.
THREE_BET_POT = "sh.shape IN ('three_bet', 'four_bet_plus')"


def _in_3bet_pot(col: str) -> str:
    return (f"(CASE WHEN sh.shape IS NULL THEN NULL "
            f"WHEN {THREE_BET_POT} THEN s.{col} ELSE 0 END)")


THREE_BET_POT_NOTE = (
    "The same decision in a pot that was 3bet or bigger, which the shape of "
    "the preflop commitment ladder already names. A hand whose shape is "
    "unknown -- its money did not reconcile, or its button was not "
    "corroborated -- is unobserved here rather than counted as a small pot.")


def _street_tab(key, label, letter, saw, fold, fold_opp, saw_typical,
                fold_typical, cbet, extra_blocked=(), prev_street=False):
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
            Rate(f"cbet_{key}", cbet, f"s.cbet_{letter}",
                 f"s.cbet_{letter}_opp", 0.60, STREET_NOTE +
                 " The previous street's aggressor betting this street "
                 "first. A street nobody bet leaves the aggressor where it "
                 "was, so a checked-through flop still leaves the preflop "
                 "raiser as the turn's aggressor -- the usual convention, "
                 "and without it the stat would vanish on the hands it is "
                 "most asked about. A seat that was donked into before its "
                 "turn gets no opportunity, because what it faced was a bet "
                 "rather than an open street."),
            Rate(f"fold_cbet_{key}", f"Fold to {label} CBet",
                 f"s.fold_cbet_{letter}", f"s.fold_cbet_{letter}_opp", 0.45,
                 STREET_NOTE +
                 " Folding to that bet, and only to it: a fold to a donk bet "
                 "or to a raise of the continuation bet is a different "
                 "question and would put three decisions in one "
                 "denominator."),
            Rate(f"call_cbet_{key}", f"Call {label} CBet",
                 f"s.call_cbet_{letter}", f"s.fold_cbet_{letter}_opp", 0.40,
                 STREET_NOTE +
                 " Shares its denominator with Fold to CBet and Raise CBet: "
                 "the three are the answers to one question and they sum to "
                 "the opportunity, so the rest of the mass is visible rather "
                 "than implied."),
            Rate(f"raise_cbet_{key}", f"Raise {label} CBet",
                 f"s.raise_cbet_{letter}", f"s.fold_cbet_{letter}_opp", 0.10,
                 STREET_NOTE + " Same denominator as the two above."),
            # PT4 prints these for the flop only, and so do we: the popup's
            # turn and river columns do not ask them.
            *([Rate(f"cbet_{key}_3b", f"CBet {label} in 3Bet+ Pot",
                    _in_3bet_pot(f"cbet_{letter}"),
                    _in_3bet_pot(f"cbet_{letter}_opp"), 0.55,
                    STREET_NOTE + " " + THREE_BET_POT_NOTE),
               Rate(f"fold_cbet_{key}_3b", f"Fold to {label} CBet in 3Bet+ Pot",
                    _in_3bet_pot(f"fold_cbet_{letter}"),
                    _in_3bet_pot(f"fold_cbet_{letter}_opp"), 0.45,
                    STREET_NOTE + " " + THREE_BET_POT_NOTE),
               Rate(f"call_cbet_{key}_3b", f"Call {label} CBet in 3Bet+ Pot",
                    _in_3bet_pot(f"call_cbet_{letter}"),
                    _in_3bet_pot(f"fold_cbet_{letter}_opp"), 0.40,
                    STREET_NOTE + " " + THREE_BET_POT_NOTE +
                    " Shares its denominator with the fold above.")]
              if letter == "f" else []),
            Rate(f"fold_bet_{key}", f"Fold to {label} Bet",
                 f"s.fold_bet_{letter}", f"s.fold_bet_{letter}_opp", 0.45,
                 STREET_NOTE +
                 " Facing a bet from ANYONE on this street. Wider than Fold "
                 "to CBet on two counts: every bettor rather than one, and "
                 "no preflop aggressor has to be named -- so a street scores "
                 "here on hands whose preflop money never reconciled, which "
                 "is the larger of the two effects. The cbet version is the "
                 "subset where the bettor was the previous street's "
                 "aggressor."),
            Rate(f"call_bet_{key}", f"Call {label} Bet",
                 f"s.call_bet_{letter}", f"s.fold_bet_{letter}_opp", 0.42,
                 STREET_NOTE + " Same denominator as Fold to Bet and Raise "
                 "Bet: the three answers to one question, summing to the "
                 "opportunity."),
            Rate(f"raise_bet_{key}", f"Raise {label} Bet",
                 f"s.raise_bet_{letter}", f"s.fold_bet_{letter}_opp", 0.11,
                 STREET_NOTE + " Same denominator as the two above."),
            Rate(f"fold_raise_{key}", f"Fold to {label} Raise",
                 f"s.fold_raise_{letter}", f"s.fold_raise_{letter}_opp", 0.50,
                 STREET_NOTE +
                 " Facing a RAISE rather than a bet. Its own denominator and "
                 "not part of the three above, because a seat that called a "
                 "bet and then faced a raise has been asked twice and the "
                 "two answers are different facts about it."),
            Rate(f"fold_raise_cbet_{key}", f"Fold to {label} Raise After CBet",
                 f"s.fold_raise_cbet_{letter}",
                 f"s.fold_raise_cbet_{letter}_opp", 0.45, STREET_NOTE +
                 " The subset of Fold to Raise where the seat that raised "
                 "had made the continuation bet. PT4's stat, and the "
                 "narrower one: Fold to Raise beside it counts being raised "
                 "for any reason -- after calling a donk bet, or as the "
                 "fourth bet of a street -- which is a different spot. Only "
                 "the FIRST raise over the cbet is scored, since a cbettor "
                 "that called a raise and then faced a re-raise was asked "
                 "twice and the two answers are different facts about it."),
            Rate(f"fold_cr_{key}", f"Fold to {label} Check Raise",
                 f"s.fold_cr_{letter}", f"s.fold_cr_{letter}_opp", 0.55,
                 STREET_NOTE +
                 " The bettor's answer to being check-raised. Its own "
                 "question rather than a slice of Fold to Raise: the raise "
                 "came from a seat that had CHECKED to this bet and could "
                 "have bet itself, which is not the same spot as being "
                 "raised after a donk bet or in a reopened pot. The "
                 "opportunity needs the bettor to get another turn, so an "
                 "all-in check-raise records none."),
            Rate(f"call_cr_{key}", f"Call {label} Check Raise",
                 f"s.call_cr_{letter}", f"s.fold_cr_{letter}_opp", 0.35,
                 STREET_NOTE + " Same denominator as the fold above."),
            Rate(f"raise_cr_{key}", f"Reraise {label} Check Raise",
                 f"s.raise_cr_{letter}", f"s.fold_cr_{letter}_opp", 0.08,
                 STREET_NOTE + " Same denominator as the two above."),
            Rate(f"donk_{key}", f"Donk {label}", f"s.donk_{letter}",
                 f"s.donk_{letter}_opp", 0.08, STREET_NOTE +
                 " The FIRST seat to act betting into an aggressor still to "
                 "come. Restricted to the first actor, which is what the "
                 "stat names -- a later seat leading in a multiway pot is "
                 "not counted."),
            Rate(f"fold_donk_{key}", f"Fold to {label} Donk",
                 f"s.fold_donk_{letter}", f"s.fold_donk_{letter}_opp", 0.45,
                 STREET_NOTE +
                 " The answer to a donk bet, which is its own question and "
                 "not a slice of Fold to Bet: the bet came from a seat out "
                 "of position that did not have the betting lead, and -- for "
                 "the aggressor, which is the seat most often asked -- it "
                 "arrived in front of the continuation bet it was about to "
                 "make. Fold, call and raise share this denominator."),
            Rate(f"call_donk_{key}", f"Call {label} Donk",
                 f"s.call_donk_{letter}", f"s.fold_donk_{letter}_opp", 0.45,
                 STREET_NOTE + " Same denominator as the fold above."),
            Rate(f"raise_donk_{key}", f"Raise {label} Donk",
                 f"s.raise_donk_{letter}", f"s.fold_donk_{letter}_opp", 0.10,
                 STREET_NOTE + " Same denominator as the two above."),
            Rate(f"checkraise_{key}", f"Check Raise {label}",
                 f"s.checkraise_{letter}", f"s.checkraise_{letter}_opp", 0.09,
                 STREET_NOTE +
                 " Checked with nobody having bet, then faced a bet, then "
                 "put it up. The check here is WITNESSED and not inferred: "
                 "the seats in the replay are the ones whose plate was seen "
                 "holding cards on this street, the street's money had to "
                 "reconcile against two pot captions to be read at all, and "
                 "the replay refuses any story leaving a live seat short of "
                 "the final bet. A check-raise needs a bet by definition, so "
                 "it never rests on the one check that cannot be seen -- a "
                 "check on a street NOBODY bet, which is the one the aggression "
                 "frequencies below need and this does not."),
            Mean(f"bet_size_{key}", f"{label} bet size (% pot)",
                 f"s.bet_size_{letter}", sd=25.0, half_width=5.0,
                 note=STREET_NOTE +
                 " The street's OPENING bet as a percentage of the pot it "
                 "was made into. Exact arithmetic over two numbers already "
                 "read: the bet is a level off the trajectory and the pot "
                 "before it is the street's own opening caption, since "
                 "nothing has gone in since the cards landed. Only the first "
                 "bet of a street is sized -- a later raise would need the "
                 "chips put in since, which is a different stat and is not "
                 "claimed here. NULL on artifacts built before the opening "
                 "caption was kept, so a rebuild is what fills it."),
            *([Rate(f"probe_{key}", f"Probe {label}", f"s.probe_{letter}",
                    f"s.probe_{letter}_opp", 0.25, STREET_NOTE +
                    " Betting this street after a street NOBODY bet, as a "
                    "seat that was not the standing aggressor -- taking the "
                    "pot the aggressor declined. Scored only where the "
                    "PREVIOUS street was read, since whether it was checked "
                    "through is the condition the stat is about, and only "
                    "where the aggressor is named. Position is not part of "
                    "it, as it is not part of PT4's: what the stat needs "
                    "from the order is that nobody has bet yet when the "
                    "seat is asked."),
               Rate(f"dcbet_{key}", f"Delayed CBet {label}",
                    f"s.dcbet_{letter}", f"s.dcbet_{letter}_opp", 0.35,
                    STREET_NOTE +
                    " The standing aggressor coming back with the bet it "
                    "passed up: it checked the previous street and bets this "
                    "one. The other half of Probe above -- the two partition "
                    "the seats asked with nobody having bet, so their "
                    "denominators sum to the street's openers. It is the "
                    "subset of CBet where the previous street was checked "
                    "through, split out because players quote it on its "
                    "own."),
               Rate(f"float_{key}", f"Float {label}", f"s.float_{letter}",
                    f"s.float_{letter}_opp", 0.20, STREET_NOTE +
                    " Called a bet on the previous street, then bet this one "
                    "after the seat whose bet it called had already acted and "
                    "checked. That last clause is what separates a float from "
                    "a lead-out, and it makes the denominator NARROWER than "
                    "PT3's, which does not ask who checked first -- so this "
                    "rate is not comparable with a PT3 float. A seat asked "
                    "before the previous bettor gets no opportunity rather "
                    "than a loosely scored one."),
               Rate(f"fold_float_{key}", f"Fold to {label} Float",
                    f"s.fold_float_{letter}", f"s.fold_float_{letter}_opp",
                    0.45, STREET_NOTE +
                    " The answer to somebody else's float: a seat asked "
                    "with that float standing as the only raise. Named for "
                    "the street the float was BET on, as the float itself "
                    "is, so this is PT4's Fold to Float Bet one street "
                    "later. Once the float is raised the next seat is "
                    "answering the raise instead, which is Fold to Raise."),
               Rate(f"barrel_{key}", f"Barrel {label}",
                    f"s.barrel_{letter}", f"s.barrel_{letter}_opp", 0.45,
                    STREET_NOTE +
                    " Firing again having fired the street before -- the "
                    "double barrel on the turn, the triple on the river. It "
                    "is not a slice of CBet beside it with a smaller "
                    "denominator: CBet counts the standing aggressor betting "
                    "however the previous street went, the one it checked "
                    "through included, while this asks only of the seat that "
                    "actually bet last street. Both halves come from the cbet "
                    "columns of the two streets, so there is no new evidence "
                    "and no new gate; it is withheld entirely where the "
                    "previous street was not read, since whether the seat "
                    "fired is exactly what is unknown there.")]
             if prev_street else []),
            Ratio(f"af_{key}", f"AF {label}", f"s.af_{letter}_agg",
                  f"s.af_{letter}_call", min_n=AF_MIN_N, note=AF_NOTE +
                  " Counted on this street alone, over the seat-hands whose "
                  "street replayed."),
            Rate(f"afq_{key}", f"AFq {label}", f"s.af_{letter}_agg",
                 f"(s.af_{letter}_agg + s.af_{letter}_call "
                 f"+ s.af_{letter}_check + s.af_{letter}_fold)", 0.15,
                 "Aggression frequency: bets and raises as a share of every "
                 "action taken on this street -- bets, raises, calls, checks "
                 "and folds. Unlike AF beside it, it has a bounded "
                 "denominator and so reads as a percentage. " + CHECK_NOTE +
                 " The sample is actions rather than hands, so the minimum "
                 "below is a binomial interval over actions. " + MIX_BIAS),
            Rate(f"bet_{key}", f"Bet {label}", f"s.bet_{letter}",
                 f"s.bet_{letter}_opp", 0.20, STREET_NOTE +
                 " Asked with nobody having bet, and betting -- the betting "
                 "LEAD on this street. It needs no aggressor named and no "
                 "previous street read, so its denominator is the widest in "
                 "this tab: CBet, Donk, Probe and Delayed CBet are each a "
                 "slice of it. " + CHECK_NOTE + " " + MIX_BIAS),
            Count(f"path_{key}_read", "Seat-hands read from the replay",
                  f"s.path_{letter}_read",
                  "How many of the seat-hands above rest on this street's "
                  "money having reconciled and its betting round having been "
                  "replayed. The rest of the tab is presence-derived and "
                  "needs none of that."),
            Count(f"path_{key}_void", "Streets the replay refused",
                  f"s.path_{letter}_void",
                  "Streets whose money reconciled but whose replay would not "
                  "close -- a fall the betting order cannot explain, chips "
                  "that do not land, or a bet another seat was seen making "
                  "first. Refused rather than scored, and the aggressor is "
                  "not carried past one: who bet last on it is exactly what "
                  "is unknown."),
            Count(f"cnt_{key}_bet", "Bets seen", f"s.cnt_{letter}_bet"),
            Count(f"cnt_{key}_raise", "Raises seen", f"s.cnt_{letter}_raise"),
            Count(f"cnt_{key}_call", "Calls seen", f"s.cnt_{letter}_call"),
            Count(f"cnt_{key}_check", "Checks seen", f"s.cnt_{letter}_check"),
            Count(f"cnt_{key}_fold", "Folds seen", f"s.cnt_{letter}_fold"),
        ],
        "note": COUNTS_NOTE,
        "blocked": [
            # CBet, Fold to CBet and Donk moved out of this list and into the
            # stats above: what blocked them was per-street money, not a
            # detector (railbird/db/post.py).
            #
            # Fold to Bet, Call Bet, Raise Bet and Fold to Raise followed
            # them, and ORDER had stopped being the reason the moment the
            # replay landed: `raises_standing` on a decision IS the order,
            # and it is the same field the cbet family was already reading.
            # They are worth more than that family rather than less, because
            # they need no preflop aggressor and so no preflop money gate.

            # Bet <street> and AFq <street> moved out of this list and
            # into the stats above. What blocked them was one observation --
            # a check on a street nobody bet -- and it is now made rather
            # than inferred (CHECK_NOTE, railbird/commitments.
            # witnessed_checks). Where it was NOT made the seat-street is
            # unobserved, which is reported beside the rate.
            *extra_blocked,
        ],
    }


# Named only where the name does not depend on how many were dealt. Position
# is seats off the button over the DEALT ring, so at a nine-max table with
# five dealt, position 2 is under the gun and not the hijack -- fixed
# nine-handed names would be wrong on every short-handed hand. The button, the
# blinds and the cutoff are the same chair whatever the ring size; everything
# else is quoted as the distance it actually is.
POSITION_LABELS = {0: "BTN", 1: "CO", 8: "BB", 9: "SB"}
POSITION_SEQUENCE = [7, 6, 5, 4, 3, 2, 1, 0, 9, 8]


def _pooled(streets: tuple[str, ...], term: str) -> str:
    """Sum one AF term over several rounds, counting only the rounds READ.

    A round that was not read is NULL in every one of its columns, and a plain
    sum of a NULL is NULL -- which would restrict a pooled AF to the seat-hands
    where EVERY round replayed, i.e. mostly hands that got to the river with
    nothing refused on the way. That is a far narrower and more selected
    sample than the question needs.

    So each round contributes what it has and a round that was not read
    contributes nothing, exactly as pooling the per-round numbers by hand
    would. The whole expression is still NULL where NO round was read, so
    those seat-hands are reported as unobserved rather than as a silent zero.
    """
    parts = "+".join(f"COALESCE(s.af_{x}_{term},0)" for x in streets)
    read = " OR ".join(f"s.af_{x}_{term} IS NOT NULL" for x in streets)
    return f"(CASE WHEN {read} THEN ({parts}) END)"


def _pooled_afq(streets: tuple[str, ...], top: bool) -> str:
    """AFq's numerator or denominator, pooled over rounds, check-gated.

    AFq divides by checks, and a check is counted only where it was witnessed
    (`CHECK_NOTE`): per round the check column is NULL where it was not, and
    the whole round then goes unobserved. Pooling has to keep that per ROUND
    rather than per seat-hand, so a round whose checks were not witnessed
    contributes nothing to EITHER half while its neighbours still count.
    """
    def one(x: str) -> str:
        inner = (f"s.af_{x}_agg" if top else
                 f"(s.af_{x}_agg + s.af_{x}_call + s.af_{x}_check "
                 f"+ s.af_{x}_fold)")
        return f"CASE WHEN s.af_{x}_check IS NOT NULL THEN {inner} ELSE 0 END"
    parts = "+".join(one(x) for x in streets)
    read = " OR ".join(f"s.af_{x}_check IS NOT NULL" for x in streets)
    return f"(CASE WHEN {read} THEN ({parts}) END)"


POSTFLOP = ("f", "t", "r")
WHOLE_HAND = ("p", "f", "t", "r")

POOLED_NOTE = (
    "Pooled over the rounds that were read, each contributing what it has: a "
    "street the money refused contributes nothing and does not withhold the "
    "others. ")


def position_label(p: int) -> str:
    return POSITION_LABELS.get(p) or f"{p} off BTN"


# Why this is now offered, when the comment it replaces said it never would
# be. It said position depends on the button, whose failure mode is a
# single-frame excursion to a neighbouring seat, and that the error rate had
# not been measured. Both halves have since changed:
#
#   * It is measured. Consecutive hands at one table audit each other -- the
#     button advances exactly one OCCUPIED seat per hand, which is a rule of
#     poker and needs no ground truth. 153 of 228 adjacent pairs (67.1%) step
#     by exactly one.
#   * The 33% that fail no longer reach here. tracker._audit_buttons flags a
#     hand whose button either contradicts a neighbour or is corroborated by
#     none, and stats.positions refuses to assign any position at all on a
#     flagged hand -- so an unaudited button yields NULL, not a guess. The
#     buckets below are built from the hands that passed.
#
# What is left is the honest cost, and it is a sample-size cost rather than a
# correctness one: splitting into nine buckets divides the rows by nine, so
# most cells sit under their `min_n` and are greyed out. That is the same
# rule every other number on the page obeys.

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
                     "Raised preflop, in any spot. Still a lower bound, but "
                     "no longer an unsupported one: a raise counts either "
                     "because the badge was read or because this seat was "
                     "ALONE on a betting rung, which a caller cannot be -- a "
                     "caller shares the rung with whoever it called. The rung "
                     "rule only ever adds a raise, never denies one."),
                Rate("limp", "Limp PF", "s.limp", "s.limp_opp", 0.12,
                     "Entered the pot for exactly one big blind. Neither "
                     "order nor attribution is needed for this one: the "
                     "smallest legal open is two big blinds, so a non-blind "
                     "whose whole preflop commitment is one big blind called "
                     "it. The denominator is every non-blind seat dealt in on "
                     "a hand whose commitments reconciled with the pot and "
                     "whose button was corroborated -- NOT only the hands "
                     "nobody raised, which would be a denominator chosen by "
                     "what happened after the limp."),
                Rate("fold_pf", "Fold Preflop", "s.fold_pf", "s.fold_pf_opp",
                     0.72,
                     "DERIVED FROM PRESENCE: dealt in, and gone before the "
                     "flop came down. It cannot tell a fold from a "
                     "disconnect or a sit-out, and it only counts on hands "
                     "that reached a flop -- a hand that ended preflop would "
                     "otherwise score its whole field as folding. Not the "
                     "complement of VPIP and worth reading beside it: a big "
                     "blind who checks a limped pot has VPIP 0 and folded "
                     "nothing, and this witness is the board rather than a "
                     "badge."),
                Rate("fold_pf_raise", "Fold blind to a PF raise",
                     "s.fold_pf_raise", "s.fold_pf_raise_opp", 0.60,
                     "The two BLINDS only, and the reason is what makes it "
                     "computable: whether a seat faced a raise is an order "
                     "question everywhere else, but the blinds act after "
                     "every other seat in the first round, so a raise was "
                     "already standing when they were asked -- unless the "
                     "blind made it itself, which is excluded by the rung "
                     "rule PFR uses. The fold is read off the money (short "
                     "of the top rung, so they did not continue), which also "
                     "counts an all-in for less than the standing bet as a "
                     "fold."),
                Rate("rfi", "RFI", "s.rfi", "s.rfi_opp", 0.22, LADDER_NOTE +
                     " Raised with nobody in the pot ahead of them. The "
                     "opportunity is readable off the amounts: a seat acting "
                     "ahead of the opener cannot have cold-called a raise "
                     "that had not happened yet, so any chips in front of it "
                     "got there by limping, and a limp closes the first-in "
                     "window. KNOWN UNDERCOUNT, and only on the hands that "
                     "fall back to the money-only reading: an opener that "
                     "gets 3bet and calls leaves the same amounts as a limper "
                     "that called a raise, so a raise first in is scored 0 "
                     "there. Where the REPLAY closes -- which is where this "
                     "rate now mostly comes from -- the trajectory shows the "
                     "open and the 3bet as two levels of one seat and the two "
                     "hands are read apart, so the undercount is gone. "
                     "Refusing the shape in the fallback instead was tried "
                     "and is worse: the same amounts are every ordinary "
                     "open-and-called hand, so it would leave only the opens "
                     "nobody called. 'Opens placed by timing' below counts "
                     "what is left resting on it."),
                Rate("p_3bet", "3Bet Preflop", "s.p_3bet", "s.p_3bet_opp",
                     0.07, LADDER_NOTE +
                     " The denominator is the open's whole audience, which is "
                     "the betting ORDER and so is the rules rather than an "
                     "observation: a seat that folded to the open is in it "
                     "too, which is the half a tracker reading only witnessed "
                     "actions loses. A hand with one raise therefore scores a "
                     "zero for everyone behind the opener -- a fact about the "
                     "ladder, not a miss."),
                Rate("p_4bet", "4Bet+ Preflop", "s.p_4bet", "s.p_4bet_opp",
                     0.05, PATH_NOTE +
                     " The opportunity is a turn taken with two or more "
                     "raises standing, so a 5bet counts as the same decision "
                     "one rung up -- PT4 lumps them and splitting them here "
                     "would cost the sample without asking a new question."),
                Rate("fold_3bet", "Fold to PF 3Bet", "s.fold_3bet",
                     "s.fold_3bet_opp", 0.55, PATH_NOTE +
                     " Asked only of the seat that OPENED: it raised, got "
                     "raised back, and had to answer. A seat that cold-called "
                     "the open and then faced the 3bet is answering a squeeze, "
                     "which is a different stat and is not counted here. This "
                     "was previously blocked as an artefact -- on the old "
                     "final-totals reading a 3bet was only attributable when "
                     "nobody had matched it, so the stat could only ever read "
                     "100%. The replay attributes a 3bet that was CALLED just "
                     "as readily, which is what removes the survivorship."),
                Rate("cold_call", "Cold Call PF", "s.cold_call",
                     "s.cold_call_opp", 0.06, PATH_NOTE +
                     " Calling a raise with nothing in yet. A limper that "
                     "calls the same raise for the same price is NOT a cold "
                     "caller and is excluded, and so are the two blinds -- "
                     "posting is not investing, and calling out of a blind is "
                     "a different decision at a different price (see 'Fold "
                     "blind to a PF raise')."),
                Rate("steal_att", "Att To Steal", "s.steal_att",
                     "s.steal_att_opp", 0.30, PATH_NOTE +
                     " A raise first in from the cutoff, the button or the "
                     "small blind. The denominator is those three seats' "
                     "first-in opportunities, so it is RFI restricted by "
                     "position rather than a different observation."),
                Rate("steal_success", "Steal Success", "s.steal_success",
                     "s.steal_success_opp", 0.45, PATH_NOTE +
                     " Of the steals attempted, how many took the pot down "
                     "there and then -- everybody else folding, which the "
                     "replay knows exactly because it knows who was still in "
                     "at the end."),
                Rate("squeeze", "Squeeze PF", "s.squeeze", "s.squeeze_opp",
                     0.08, PATH_NOTE +
                     " A raise over an open that somebody has already "
                     "called. Kept apart from 3Bet rather than folded into "
                     "it because it is a different decision: there is dead "
                     "money in the pot and two players to get through. The "
                     "opportunity is a turn facing one raise with at least "
                     "one caller behind it, which the replay knows exactly."),
                Rate("fold_bb_steal", "Fold BB to Steal", "s.fold_bb_steal",
                     "s.fold_bb_steal_opp", 0.60, PATH_NOTE +
                     " The big blind answering a steal with nobody else in. "
                     "A cold caller between the raise and the blind withholds "
                     "the opportunity rather than counting it: what the blind "
                     "then faced was a multiway pot at the same price, which "
                     "is a different decision from the one the stat is named "
                     "after."),
                Rate("fold_sb_steal", "Fold SB to Steal", "s.fold_sb_steal",
                     "s.fold_sb_steal_opp", 0.70, PATH_NOTE +
                     " The same, for the small blind, and only against a "
                     "steal from the cutoff or the button -- the small blind "
                     "cannot be stolen from by itself."),
                Rate("fold_rfi", "Fold to Open", "s.fold_rfi",
                     "s.fold_rfi_opp", 0.75, PATH_NOTE +
                     " The same decision Cold Call scores, answered the "
                     "other way: a non-blind seat asked with one raise "
                     "standing and nothing of its own in. Widest denominator "
                     "in this family, since most seats dealt a hand face "
                     "exactly this. The blinds are not in it -- their money "
                     "was posted and their price is different, which is what "
                     "the two Defend rates are for."),
                Rate("defend_bb", "BB Defend vs Open", "s.defend_bb",
                     "s.defend_bb_opp", 0.35, PATH_NOTE +
                     " The big blind not folding -- calling or raising -- "
                     "against ANY open rather than against a steal only. "
                     "Wider than Fold BB to Steal by every open from early "
                     "position, and it is the version players quote."),
                Rate("defend_sb", "SB Defend vs Open", "s.defend_sb",
                     "s.defend_sb_opp", 0.25, PATH_NOTE +
                     " The same for the small blind, which defends less "
                     "because it is out of position to everyone."),
                Rate("fold_4bet", "Fold to 4Bet", "s.fold_4bet",
                     "s.fold_4bet_opp", 0.50, PATH_NOTE +
                     " One rung up from Fold to PF 3Bet and asked of the seat "
                     "that 3BET: it raised, got raised back, and had to "
                     "answer."),
                Rate("call_3bet", "Call 3Bet", "s.call_3bet",
                     "s.call_3bet_opp", 0.25, PATH_NOTE +
                     " Facing a 3bet and calling it, asked of every seat "
                     "rather than of the opener alone -- so it is NOT the "
                     "complement of Fold to PF 3Bet, which is the opener's "
                     "question only."),
                Rate("fold_squeeze", "Fold to Squeeze", "s.fold_squeeze",
                     "s.fold_squeeze_opp", 0.60, PATH_NOTE +
                     " The cold caller raised off its call. Same price as a "
                     "3bet and a different question: it has chips in already, "
                     "there is dead money in the pot, and the opener is still "
                     "to speak. The opener's own answer is Fold to PF 3Bet."),
                Rate("isolate", "Isolate vs Limpers", "s.isolate",
                     "s.isolate_opp", 0.20, PATH_NOTE +
                     " Raising with limpers in and no raise yet. RFI's window "
                     "shuts at the first limp, so without this flag the raise "
                     "over limpers was missing from the battery entirely -- "
                     "the replay separates it from an open for nothing, since "
                     "it knows the standing bet was still one big blind."),
                Rate("over_limp", "Over-limp", "s.over_limp",
                     "s.over_limp_opp", 0.15, PATH_NOTE +
                     " Limping behind a limper. The denominator is the same "
                     "decision Isolate scores, and the first limper is not in "
                     "it -- that seat had a first-in chance and is counted "
                     "under RFI."),
                Rate("limp_fold", "Limp-Fold", "s.limp_fold",
                     "s.limp_fold_opp", 0.55, LADDER_NOTE +
                     " What a limper did when the pot got raised behind it. "
                     "The limp itself says little -- most limps are never "
                     "punished -- and the answer to the raise is what "
                     "separates a passive limper from a trapper. Fold, call "
                     "and raise share this denominator: three answers to one "
                     "question. Blinds excluded, as they are from Isolate "
                     "and Over-limp, since posted chips are not a limp; a "
                     "blind facing a raise is the defend pair instead. Only "
                     "the FIRST raise the limper faced is scored, because a "
                     "limper that raised and then faced a 4bet has been "
                     "asked a different question."),
                Rate("limp_call", "Limp-Call", "s.limp_call",
                     "s.limp_fold_opp", 0.35,
                     "Same decision and the same denominator as Limp-Fold."),
                Rate("limp_raise", "Limp-Raise", "s.limp_raise",
                     "s.limp_fold_opp", 0.08,
                     "Same decision and the same denominator as the two "
                     "above -- the limp-reraise, which at these stakes is "
                     "the strongest single read in the limp family."),
                Rate("p_3bet_ip", "3Bet IP", "s.p_3bet_ip",
                     "s.p_3bet_ip_opp", 0.07, PATH_NOTE +
                     " 3Bet, restricted to seats that will act AFTER the "
                     "opener once the flop comes down. One bit off the order "
                     "the replay already walked: postflop the ring starts at "
                     "the small blind, so the comparison is arithmetic."),
                Rate("p_3bet_oop", "3Bet OOP", "s.p_3bet_oop",
                     "s.p_3bet_oop_opp", 0.06, PATH_NOTE +
                     " The other half, which is mostly the blinds. The two "
                     "together are 3Bet Preflop exactly."),
                Rate("p_3bet_steal", "3Bet vs Steal", "s.p_3bet_steal",
                     "s.p_3bet_steal_opp", 0.12, PATH_NOTE +
                     " 3betting an open made first-in from the cutoff, the "
                     "button or the small blind -- the opens that are mostly "
                     "position rather than cards, which is why the rate "
                     "against them runs above the plain 3bet rate. Same "
                     "decision as 3Bet Preflop with the denominator "
                     "restricted to those opens; the stealing seat is named "
                     "by the replay, since the steal IS the raise that put "
                     "the standing count at one. A raise over a steal that "
                     "somebody has already called is counted here too, and "
                     "told apart by Squeeze."),
                Mean("open_size", "Open size (bb)", "s.open_size",
                     sd=1.2, half_width=0.25, note=PATH_NOTE +
                     " What the open was TO, in big blinds, averaged over the "
                     "opens this seat made. An amount rather than a rate, and "
                     "the only family here that needs no attribution beyond "
                     "the one the replay already did -- the trajectory holds "
                     "every rung's level."),
                Mean("p_3bet_size", "3Bet size (bb)", "s.p_3bet_size",
                     sd=4.0, half_width=1.0, note=PATH_NOTE +
                     " What the 3bet was TO, in big blinds."),
                Mean("p_3bet_mult", "3Bet as x the open", "s.p_3bet_mult",
                     sd=1.0, half_width=0.25, note=PATH_NOTE +
                     " The 3bet divided by the open it raised, which is how "
                     "sizing is actually discussed and is comparable across "
                     "stakes and across open sizes."),
                Count("cnt_p_raise", "Raises seen", "s.cnt_p_raise"),
                Count("cnt_p_call", "Calls seen", "s.cnt_p_call"),
                Count("cnt_p_fold", "Folds seen", "s.cnt_p_fold"),
                Count("pfr_from_money", "PFR from the rung rule",
                      "s.pfr_from_money",
                      "Of the PFR hands above, how many were counted from "
                      "stack arithmetic rather than a read badge -- a seat "
                      "alone on a voluntary betting rung. Only available on "
                      "hands whose per-seat commitments reconciled with an "
                      "independently-read pot caption. Measured over three "
                      "videos the rule finds 85 raises where badges saw 57, "
                      "so it lifts PFR by about half where it applies."),
                Count("p_3bet_void", "3Bets nobody could attribute",
                      "s.p_3bet_void",
                      "Hands holding a 3bet that no rule could pin on a "
                      "seat, so the 3bet rate above excludes them entirely "
                      "rather than scoring zeroes. It is therefore a LOWER "
                      "BOUND, and this is the size of the gap: a voided hand "
                      "takes one 3bet out of the numerator and only its own "
                      "handful of opportunities out of the denominator."),
                Count("open_from_timing", "Opens placed by timing",
                      "s.open_from_timing",
                      "Of the seat-hands feeding RFI and 3Bet above, how "
                      "many rest on the open being credited to whichever "
                      "stack moved first rather than to a seat that could "
                      "not have been calling. Measured at 11 right in 13 "
                      "against the badge channel."),
                Count("path_read", "Seat-hands read from the replay",
                      "s.path_read",
                      "How many of the seat-hands above rest on a replayed "
                      "betting round rather than on the older final-totals "
                      "reading, which could only name the raiser of the top "
                      "rung and so fills RFI and 3Bet alone. An artifact "
                      "parsed before the commitment trajectory was kept falls "
                      "back to that reading; re-parsing it moves these rows "
                      "across."),
                Count("path_void", "Hands the replay refused", "s.path_void",
                      "Hands that had a trajectory and whose replay would not "
                      "close -- a fall the betting order cannot explain, "
                      "chips that do not land, or a raise another seat was "
                      "seen making first. They are refused rather than "
                      "scored, and counted here so the hole is visible: the "
                      "commonest causes are two of one seat's falls merging "
                      "between samples and an all-in for less than the "
                      "standing bet."),
                Ratio("af_p", "AF Preflop", "s.af_p_agg", "s.af_p_call",
                      min_n=AF_MIN_N, note=AF_NOTE +
                      " Preflop, so it inherits the preflop gates: the "
                      "money had to reconcile and the button had to be "
                      "corroborated before the round could be replayed at "
                      "all. A blind that matched an open counts as a call, "
                      "which is PT3's reading too."),
                Rate("afq_p", "AFq Preflop", "s.af_p_agg",
                     "(s.af_p_agg + s.af_p_call + s.af_p_check "
                     "+ s.af_p_fold)", 0.13,
                     "Aggression frequency preflop: raises as a share of "
                     "every action taken -- raises, calls, checks and folds. "
                     "Dominated by the folds, which is why it reads far "
                     "lower than the postflop ones and is not comparable "
                     "with them. Preflop needs the check witness less often "
                     "than a street does: the pot caption is an absolute "
                     "reading of a non-zero pot rather than a difference of "
                     "two, so a blind that raised and went unread would "
                     "leave the sum short and the hand would never "
                     "reconcile. The exception is a WALK, where nobody "
                     "entered and the big blind's check is invisible unless "
                     "the frames saw it. Unlike the postflop AFq this one "
                     "carries no mix bias: there is one preflop round per "
                     "hand and one gate on it, so the hands that are read "
                     "are not selected by whether anybody raised. " +
                     CHECK_NOTE),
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
                # Fold to PF 3Bet, 4Bet+, Cold Call and the steal family all
                # moved out of this list and into the stats above when the
                # replay landed. What they were blocked on was never the
                # pixels: it was that the money channel kept each seat's
                # final total and threw its trajectory away, so no rung but
                # the top one could name a raiser (docs/stats.md 11.1).
                ("Fold BB to SB Steal", "the steal family is not split by "
                 "which seat attempted the steal. Readable from the same "
                 "replay -- the stealing seat is named -- and left out only "
                 "because splitting a rate that already needs ~60 "
                 "opportunities three ways puts every cell under its minimum "
                 "sample"),

                # VP$IP SB is not an order stat at all -- it is VPIP with the
                # rows restricted to one position, and it was only blocked
                # because nothing was split by position. It now appears in
                # the positional breakdown, as does every other rate here.

            ],
            "note": COUNTS_NOTE,
        },
        _street_tab("flop", "Flop", "f", "saw_flop", "fold_flop",
                    "fold_flop_opp", 0.25, 0.35, "CBet Flop"),
        _street_tab("turn", "Turn", "t", "saw_turn", "fold_turn",
                    "fold_turn_opp", 0.15, 0.30, "CBet Turn",
                    prev_street=True),
        _street_tab("river", "River", "r", "saw_river", "fold_river",
                    "fold_river_opp", 0.10, 0.25, "CBet River",
                    prev_street=True),
        {
            "key": "showdown", "label": "Showdown",
            "stats": [
                Rate("wtsd", "WTSD", "s.wtsd", "s.wtsd_opp", 0.28,
                     "Went to showdown, of the flops seen. Presence only, and "
                     "with WTSD the single most informative stat available "
                     "without action order."),
                Rate("saw_showdown", "Saw Showdown %", "s.saw_showdown",
                     "s.vpip_opp", 0.12,
                     "Held cards at the end, over every hand dealt -- WTSD's "
                     "numerator against the wider denominator. Presence "
                     "only, and free beside WTSD: the two differ in what "
                     "they are a judgement about, since a player who folds "
                     "most hands preflop and never folds after the flop has "
                     "a low number here and a high WTSD."),
                Rate("won_hand", "Win %", "s.won_hand", "s.won_hand_opp",
                     0.15, POT_NOTE +
                     " Over every hand dealt, so it is the share of hands "
                     "this player took the pot in and not a showdown "
                     "statistic."),
                Rate("won_sd", "W$SD", "s.won_sd", "s.won_sd_opp", 0.52,
                     POT_NOTE +
                     " Of the showdowns SEEN, which is PT3's denominator. "
                     "The showdown half is presence, like WTSD above: held "
                     "cards at the end of a hand that reached the river."),
                Rate("won_wsf", "W$WSF", "s.won_wsf", "s.won_wsf_opp", 0.45,
                     POT_NOTE +
                     " Of the FLOPS seen -- won money having seen a flop, "
                     "whether it got to a showdown or not."),
                Mean("bb_100", "bb/100", "s.amount_won",
                     scale=100, sd=12.0, half_width=10.0,
                     note=POT_NOTE +
                     " Big blinds won per 100 hands: the mean of the "
                     "per-hand net, times 100. The net is chips in minus "
                     "chips out INCLUDING the blinds posted, which is what "
                     "PT3 calls amount won. The blind-phase uncertainty on "
                     "each hand's net is one big blind in either direction, "
                     "but it largely telescopes across consecutive hands -- "
                     "the sum over a paired run is the first and last stack "
                     "and nothing in between -- so it costs this mean about "
                     "one big blind per unbroken run, not per hand. The "
                     "sample is the real problem: a win rate needs tens of "
                     "thousands of hands before its interval is narrower "
                     "than the number itself."),
                Count("cnt_showdown", "Showdowns seen", "s.saw_showdown",
                      "Held cards at the end of a hand that reached the "
                      "river."),
            ],
            "blocked": [
                ("Without Blind", BLIND_POSTED),
                ("Rake / MGR", RAKE),
            ],
            "note": (
                "Won from the stacks, not from a showdown: the change in a "
                "seat's opening stack from one hand to the next is what the "
                "hand paid it. Pots smaller than a big blind are out of "
                "reach, and a hand whose nets do not add up to the pot less "
                "rake is refused."),
        },
        {
            "key": "overall", "label": "Overall",
            "stats": [
                Ratio("af_post", "AF Postflop",
                      _pooled(POSTFLOP, "agg"), _pooled(POSTFLOP, "call"),
                      min_n=AF_MIN_N,
                      note=AF_NOTE + " " + POOLED_NOTE +
                      "Postflop only, which is the AF players mean when they "
                      "say AF: preflop is dominated by folds and by the "
                      "blinds' forced calls, and mixing it in moves the "
                      "number without changing what it is about."),
                Rate("afq_post", "AFq Postflop",
                     _pooled_afq(POSTFLOP, True), _pooled_afq(POSTFLOP, False),
                     0.16, "Aggression frequency over the flop, turn and "
                     "river together: bets and raises as a share of every "
                     "action taken on them. " + POOLED_NOTE + CHECK_NOTE +
                     " " + MIX_BIAS),
                Ratio("af_all", "AF Total",
                      _pooled(WHOLE_HAND, "agg"), _pooled(WHOLE_HAND, "call"),
                      min_n=AF_MIN_N,
                      note=AF_NOTE + " " + POOLED_NOTE +
                      "Every round of the hand, preflop included. It is the "
                      "PT3 column called Total AF, and it reads lower than "
                      "AF Postflop above because a preflop call is a call "
                      "like any other while most preflop aggression is one "
                      "raise."),
                Rate("afq_all", "AFq Total",
                     _pooled_afq(WHOLE_HAND, True),
                     _pooled_afq(WHOLE_HAND, False),
                     0.14, "Aggression frequency over the whole hand. " +
                     POOLED_NOTE + "Dominated by preflop folds, which is why "
                     "it sits well below AFq Postflop and is not comparable "
                     "with it. " + CHECK_NOTE + " " + MIX_BIAS),
            ],
            "blocked": [],
            "note": (
                "The whole-hand versions of the aggression pair. Nothing new "
                "is read: these are the per-street counts of the tabs above, "
                "added up over the rounds that were read."),
        },
    ]


def player_subject(player_id: str) -> tuple[str, list]:
    """The seat-hands of one resolved opponent. [REGISTRY SEAM.]"""
    return "s.player_id = ?", [player_id]


def hero_subject(video_id: str | None = None) -> tuple[str, list]:
    """The hero's own seat-hands, which need no registry -- see
    `hero_battery` for why the seat rather than an identity."""
    subject = "h.hero_seat IS NOT NULL AND s.seat = h.hero_seat"
    args: list = []
    if video_id:
        subject += " AND h.video_id = ?"
        args.append(video_id)
    return subject, args


def player_battery(conn: sqlite3.Connection, player_id: str,
                   max_seats: int = 9) -> dict:
    """Every computable stat for one opponent, at ONE table size.

    The table size is part of the stat and not a footnote: position is
    relative to the blinds and the number of players still to act behind you
    is what VPIP is a judgement about, so the same number means different
    things at 6-max and 9-max. Mixing them would describe neither.
    """
    subject, args = player_subject(player_id)
    return _battery(conn, subject, args, max_seats)


def hero_battery(conn: sqlite3.Connection, max_seats: int = 9,
                 video_id: str | None = None) -> dict:
    """The same battery, for the HERO, keyed on `hands.hero_seat`.

    NOT behind the registry seam, and that is the whole point of it existing
    separately. `player_battery` needs a `player_id`, which only exists once
    identity resolution has clustered a name plate -- so the user's own
    statistics used to be reachable only through the optional half of the
    system, and they MOVED when that read drifted, since a new cluster mints a
    new id (CLAUDE.md, Player identity resolution).

    The hero needs none of that. GG renders the hero's own name in orange, so
    the seat is found by colour and voted on per hand (tracker._hero_seat);
    `hands.hero_seat` is that vote, and joining the flag table on it names the
    subject without an OCR'd string anywhere in the chain. It is the one
    player in the corpus whose identity is not a guess.
    """
    subject, args = hero_subject(video_id)
    return _battery(conn, subject, args, max_seats)


# The columns PT4 puts on a player LIST, as against its popup: enough to
# decide who is worth opening, and no more. Same keys as the battery, so a
# number in the list and the same number on the profile cannot disagree.
LIST_KEYS = ("vpip", "pfr", "p_3bet", "af_all", "wtsd", "won_sd")


def summaries(conn: sqlite3.Connection, player_ids: list[str],
              max_seats: int) -> dict[str, dict]:
    """LIST_KEYS for many opponents at once, keyed by player_id.

    One grouped query rather than a battery each: the list draws up to 200
    rows and the battery is ~150 aggregates wide.

    Gated exactly as `_battery` gates the profile -- clean hands, dealt and
    asked to act, at this table size -- because a list column that does not
    agree with the page it links to is worse than no column.
    """
    if not player_ids:
        return {}
    items = [it for t in tabs() for it in t["stats"] if it.key in LIST_KEYS]
    select = ",".join(it.select() for it in items)
    marks = ",".join("?" * len(player_ids))
    rows = conn.execute(f"""
        SELECT s.player_id AS player_id, COUNT(*) AS dealt, {select}
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
         WHERE s.player_id IN ({marks}) AND h.validity = 'ok'
           AND s.vpip_opp = 1 AND ts.max_seats = ?
      GROUP BY s.player_id""", (*player_ids, max_seats)).fetchall()
    return {r["player_id"]: {
        "dealt": r["dealt"] or 0,
        "stats": [_served(it.read(r))
                  for it in sorted(items, key=lambda i: LIST_KEYS.index(i.key))],
    } for r in rows}


def _battery(conn: sqlite3.Connection, subject: str, args: list,
             max_seats: int) -> dict:
    """The battery over whichever seat-hands `subject` selects.

    `subject` is a SQL predicate over `s` (hand_player_stats) and `h`
    (hands) that names the player -- a resolved `player_id` for an opponent,
    or `hero_seat` for the hero. Everything else is identical and must stay
    so: the two pages are comparable only if the gates are the same ones.
    """
    spec = tabs()
    items = [it for t in spec for it in t["stats"]]
    select = ",".join(it.select() for it in items)
    row = conn.execute(f"""
        SELECT COUNT(*) AS dealt, {select}
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
          LEFT JOIN hand_shape sh ON sh.hand_id = s.hand_id
         WHERE {subject} AND h.validity = 'ok'
           AND s.vpip_opp = 1 AND ts.max_seats = ?""",
        (*args, max_seats)).fetchone()

    out_tabs = []
    for t in spec:
        out_tabs.append({
            "key": t["key"], "label": t["label"],
            "note": t.get("note", ""),
            "stats": [_served(it.read(row)) for it in t["stats"]],
            "blocked": [{"label": lbl, "reason": why} for lbl, why in t["blocked"]],
        })
    return {
        "dealt": row["dealt"] or 0,
        "table_size": max_seats,
        "table_size_label": f"{max_seats}-max",
        "half_width": HALF_WIDTH,
        "tabs": out_tabs,
        "positions": _positions(conn, subject, args, max_seats,
                                [it for it in items if it.kind == "rate"]),
        "positions_vs": _positions_vs(conn, subject, args, max_seats,
                                      [it for it in items
                                       if it.key in VS_OPENER]),
    }


# The stats PT4 asks a second time grouped by the OPENER's position rather
# than the subject's own. Only the 3bet: it is the one decision of ours whose
# opponent is named by the replay, and PT4's popup asks for no other.
VS_OPENER = ("p_3bet",)


def _positions_vs(conn: sqlite3.Connection, subject: str, args: list,
                  max_seats: int, rates: list) -> dict:
    """PT4's 3Bet VS Position: the same 3bets, grouped by who OPENED.

    The subject's own position says what it was willing to 3bet with; the
    opener's says who it was willing to do it to, and the two read
    differently -- 3betting a button open is the ordinary play and 3betting
    an early open is not. Same numerator and same denominator as 3Bet BY
    Position, so the two rows sum to the same total.

    `p_3bet_vs` is written by db/ladder with the opportunity itself, so this
    needs no join and no second gate: every seat-hand that has a 3bet
    opportunity and a corroborated button has it. A row with NULL there had
    no opportunity to group.
    """
    if not rates:
        return {"stats": [], "buckets": [], "unpositioned": 0}
    select = ",".join(it.select() for it in rates)
    rows = conn.execute(f"""
        SELECT s.p_3bet_vs AS position, COUNT(*) AS dealt, {select}
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
          LEFT JOIN hand_shape sh ON sh.hand_id = s.hand_id
         WHERE {subject} AND h.validity = 'ok'
           AND s.vpip_opp = 1 AND ts.max_seats = ?
         GROUP BY s.p_3bet_vs""", (*args, max_seats)).fetchall()

    by_pos = {r["position"]: r for r in rows}
    order = [p for p in POSITION_SEQUENCE if p in by_pos]
    order += sorted(p for p in by_pos
                    if p is not None and p not in POSITION_SEQUENCE)
    return {
        "stats": [{"key": it.key, "label": it.label, "min_n": it.min_n}
                  for it in rates],
        "buckets": [{"position": p, "label": position_label(p),
                     "dealt": by_pos[p]["dealt"],
                     "stats": [_served(it.read(by_pos[p])) for it in rates]}
                    for p in order],
        "unpositioned": (by_pos[None]["dealt"] if None in by_pos else 0),
    }


def _served(stat: dict) -> dict:
    """One statistic as the web app receives it: without its prose.

    Every Rate, Count, Mean and Ratio in this module carries a `note` saying
    how it is derived and what it refuses. That is the record of why the
    number can be trusted and it stays here, but it came to ~96,000
    characters over 149 rows, which is the whole payload of the stats page
    several times over and had nowhere honest to go on screen.
    docs/writing.md is explicit: explanation lives in docs/, not in the UI.

    What a reader actually needs to judge a number travels with it anyway --
    `k`, `n`, `min_n`, `readable` and `unobserved`. The tab-level note and
    the `blocked` reasons are kept, because they are one sentence each and
    say what a whole tab is over.
    """
    return {k: v for k, v in stat.items() if k != "note"}


def _positions(conn: sqlite3.Connection, subject: str, args: list,
               max_seats: int, rates: list[Rate]) -> dict:
    """The same rates again, one row per position the player was dealt in.

    Only the rates, not the counts: a count split nine ways is nine small
    numbers that say nothing a nine-times-larger one did not, while a RATE
    changes meaning with position, which is the whole reason to split.

    Rows with no position are not dropped silently -- a hand whose button
    could not be corroborated yields NULL here (see the comment above), and how
    many were set aside that way is reported alongside the buckets. It is the
    one number that says how much of this split's sample the button cost.
    """
    select = ",".join(it.select() for it in rates)
    rows = conn.execute(f"""
        SELECT s.position AS position, COUNT(*) AS dealt, {select}
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
          LEFT JOIN hand_shape sh ON sh.hand_id = s.hand_id
         WHERE {subject} AND h.validity = 'ok'
           AND s.vpip_opp = 1 AND ts.max_seats = ?
         GROUP BY s.position""", (*args, max_seats)).fetchall()

    by_pos = {r["position"]: r for r in rows}
    order = [p for p in POSITION_SEQUENCE if p in by_pos]
    # A position outside the documented ring still gets shown rather than
    # dropped: it means stats.positions produced something this module does
    # not know about, and hiding it would hide the bug.
    order += sorted(p for p in by_pos if p is not None and p not in POSITION_SEQUENCE)
    return {
        "stats": [{"key": it.key, "label": it.label, "min_n": it.min_n}
                  for it in rates],
        "buckets": [{"position": p, "label": position_label(p),
                     "dealt": by_pos[p]["dealt"],
                     "stats": [_served(it.read(by_pos[p])) for it in rates]}
                    for p in order],
        "unpositioned": (by_pos[None]["dealt"] if None in by_pos else 0),
    }


# ---------------------------------------------------------------------
# The hands behind one number.
# ---------------------------------------------------------------------

def _hand_terms(item) -> tuple[str, str, str]:
    """Which seat-hands one statistic counted, and what each contributed.

    The rows are the DENOMINATOR's, not the numerator's, and each carries
    its own `k`: a rate is only readable next to the opportunities it
    declined, and a list of hits alone cannot be checked against anything.
    The predicate is the same `IS NOT NULL` pair the aggregate filters on,
    so the rows returned here sum back to the `k` and `n` on the page.
    """
    if item.kind in ("rate", "ratio"):
        where = f"{item.num} IS NOT NULL AND {item.den} IS NOT NULL"
        if item.kind == "ratio":
            # AF: both terms are counts rather than flags, and a seat-hand
            # that neither bet nor called is not an observation of anything.
            where += f" AND ({item.num} > 0 OR {item.den} > 0)"
        return where, item.num, item.den
    if item.kind == "count":
        return f"{item.col} = 1", item.col, "NULL"
    return f"{item.col} IS NOT NULL", item.col, "NULL"      # mean


def stat_hands(conn: sqlite3.Connection, subject: str, args: list,
               max_seats: int, key: str, positions: list[int] | None = None,
               limit: int = 300) -> dict | None:
    """The seat-hands behind one statistic, newest recording first.

    Gated identically to `_battery` -- same subject, same `validity = 'ok'`,
    same dealt-in and table-size conditions. If this list and the number
    above it ever disagree, one of the two is wrong, so they are written
    from the same terms.
    """
    item = next((it for t in tabs() for it in t["stats"] if it.key == key), None)
    if item is None:
        return None
    where, k_expr, n_expr = _hand_terms(item)
    pos = ""
    if positions:
        pos = f" AND s.position IN ({','.join('?' * len(positions))})"
    gate = (f"WHERE {subject} AND h.validity = 'ok'"
            f"   AND s.vpip_opp = 1 AND ts.max_seats = ?"
            f"   AND ({where}){pos}")
    params = (*args, max_seats, *(positions or []))
    total = conn.execute(f"""
        SELECT COUNT(*) FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
        {gate}""", params).fetchone()[0]
    rows = conn.execute(f"""
        SELECT h.hand_id, h.video_id, h.board, h.t_start_ms,
               ts.pool, ts.table_no, s.seat, s.position,
               {k_expr} AS k, {n_expr} AS n
          FROM hand_player_stats s
          JOIN hands h ON h.hand_id = s.hand_id
          JOIN table_sessions ts ON ts.table_session_id = h.table_session_id
          JOIN videos v ON v.video_id = h.video_id
        {gate}
     ORDER BY v.created_at DESC, h.t_start_ms DESC
        LIMIT ?""", (*params, limit)).fetchall()
    return {
        "key": item.key, "label": item.label, "kind": item.kind,
        "total": total, "shown": len(rows),
        "hands": [dict(r, position_label=position_label(r["position"]))
                  for r in rows],
    }


# ---------------------------------------------------------------------
# Pot shape. One row per HAND (railbird/db/potshape.py), so none of this is
# keyed on a player_id and none of it is behind the registry seam: it is the
# only part of the battery that survives `--no-link`, and the widest-coverage
# set of numbers in the project.
# ---------------------------------------------------------------------

SHAPE_LABELS = {
    potshape.WALK: "Walk",
    potshape.LIMPED: "Limped",
    potshape.SINGLE_RAISED: "Single-raised",
    potshape.THREE_BET: "3bet",
    potshape.FOUR_BET_PLUS: "4bet+",
}

# Typical share, used only to set the sample below which a figure is greyed
# out (see `min_n`). Rough live-9-max numbers; they move the suppression
# threshold and nothing else.
SHAPE_TYPICAL = {
    potshape.WALK: 0.05,
    potshape.LIMPED: 0.30,
    potshape.SINGLE_RAISED: 0.50,
    potshape.THREE_BET: 0.10,
    potshape.FOUR_BET_PLUS: 0.03,
}

SHAPE_NOTE = (
    "The shape of a pot names no player, which is why these cover far more "
    "hands than the rest of the battery and are the only statistics that "
    "survive identity resolution being switched off. It is counted in rungs "
    "of total preflop commitment, so it still needs the money to reconcile "
    "and the button corroborated; the hands those gates cost are counted "
    "below.")

SHAPE_STREET_NOTE = (
    "Off the board, not off anybody's actions, so these are filled for every "
    "clean hand. The exception is the showdown, which also asks whether two "
    "seats still held cards at the end and can be unknown.")

SHAPE_POT_NOTE = (
    "The largest 'Total Pot' caption read during the hand, in big blinds: one "
    "OCR read of one pill, not a reconciled figure. The median is quoted "
    "ahead of the mean because one misread caption moves a mean.")


def _quantile(values: list[float], q: float) -> float | None:
    """Nearest-rank quantile over an already-sorted list.

    No interpolation on purpose: these are OCR'd pot captions, and a number
    half way between two readings was never read off anything.
    """
    if not values:
        return None
    i = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return values[i]


def _share(key: str, label: str, k: int, n: int, typical: float) -> dict:
    floor = min_n(typical)
    return {"key": key, "label": label, "k": k, "n": n,
            "value": None if not n else round(100 * k / n, 1),
            "min_n": floor, "readable": n >= floor}


def shape_report(conn: sqlite3.Connection, video_id: str | None = None) -> dict:
    """Pot shape over every clean hand, corpus-wide or for one recording.

    Computed in Python over the `hand_shape` rows rather than in SQL. The
    corpus is hundreds of hands per session (CLAUDE.md), medians and
    quartiles in SQLite need window functions to say what two lines of Python
    say plainly, and every figure here has to carry the count it rests on.
    """
    where, args = "WHERE h.validity = 'ok'", []
    if video_id:
        where += " AND h.video_id = ?"
        args.append(video_id)
    rows = [dict(r) for r in conn.execute(f"""
        SELECT s.*, h.t_start_ms AS t_start_ms, h.t_end_ms AS t_end_ms,
               h.table_session_id AS table_session_id
          FROM hand_shape s JOIN hands h USING (hand_id)
          {where}""", args)]

    shaped = [r for r in rows if r["shape"]]
    unshaped: dict[str, int] = {}
    for r in rows:
        if not r["shape"]:
            unshaped[r["unshaped_reason"] or "unrecorded"] = (
                unshaped.get(r["unshaped_reason"] or "unrecorded", 0) + 1)

    shapes = [
        _share(k, SHAPE_LABELS[k], sum(1 for r in shaped if r["shape"] == k),
               len(shaped), SHAPE_TYPICAL[k])
        for k in potshape.SHAPES
    ]

    flops = [r for r in rows if r["reached_flop"]]
    sd_known = [r for r in rows if r["reached_showdown"] is not None]
    sd_known_flops = [r for r in flops if r["reached_showdown"] is not None]
    streets = [
        _share("reached_flop", "Hands that saw a flop",
               len(flops), len(rows), 0.35),
        _share("reached_turn", "Hands that saw a turn",
               sum(1 for r in rows if r["reached_turn"]), len(rows), 0.25),
        _share("reached_river", "Hands that saw a river",
               sum(1 for r in rows if r["reached_river"]), len(rows), 0.18),
        _share("reached_showdown", "Hands that reached a showdown",
               sum(1 for r in sd_known if r["reached_showdown"]),
               len(sd_known), 0.12),
        # The same numerator over the hands that got a flop -- the pool WTSD
        # is a rate over, so the two sit beside each other on purpose.
        _share("showdown_of_flops", "...of the hands that saw a flop",
               sum(1 for r in sd_known_flops if r["reached_showdown"]),
               len(sd_known_flops), 0.28),
    ]

    return {
        "video_id": video_id,
        "hands": {
            "ok": len(rows),
            "shaped": len(shaped),
            "unshaped": sorted(
                ({"reason": why, "n": n} for why, n in unshaped.items()),
                key=lambda d: -d["n"]),
        },
        "shapes": {"note": SHAPE_NOTE, "stats": shapes},
        "streets": {"note": SHAPE_STREET_NOTE, "stats": streets},
        "pot": _pot_sizes(rows, shaped),
        "players": _player_counts(rows, flops),
        "pace": _pace(rows),
        "blocked": [
            {"label": "Pot won / bb per 100",
             "reason": MONEY},
            {"label": "Hands per orbit",
             "reason": ("needs the hands at one table to be CONSECUTIVE, and "
                        "a table drops out of the window whenever it is "
                        "covered or retiled -- the gaps are not measured, so "
                        "hands per hour below is the honest version")},
        ],
    }


def _pot_sizes(rows: list[dict], shaped: list[dict]) -> dict:
    """Final pot size in big blinds: overall, and per shape.

    Per shape is the half worth having. An overall median mixes a walk with a
    4bet pot and describes neither, while "a 3bet pot here runs 20bb" is a
    fact about the game being played.
    """
    def summary(sample: list[dict], key: str, label: str) -> dict:
        vals = sorted(r["pot_bb"] for r in sample if r["pot_bb"] is not None)
        return {
            "key": key, "label": label, "n": len(vals),
            "unread": len(sample) - len(vals),
            "median": _quantile(vals, 0.5),
            "p25": _quantile(vals, 0.25), "p75": _quantile(vals, 0.75),
            "mean": round(sum(vals) / len(vals), 2) if vals else None,
            # Ten pots is not a distribution. Low enough to be a floor on
            # absurdity rather than a claim about usefulness, like min_n.
            "readable": len(vals) >= 10,
        }

    return {
        "note": SHAPE_POT_NOTE,
        "overall": summary(rows, "all", "All clean hands"),
        "by_shape": [summary([r for r in shaped if r["shape"] == k],
                             k, SHAPE_LABELS[k])
                     for k in potshape.SHAPES],
    }


def _player_counts(rows: list[dict], flops: list[dict]) -> dict:
    """Players dealt, and players still in when the flop came down.

    Players-per-flop is the one number here that says how loose the pool is
    without needing a single action read, and it is the denominator everything
    postflop will eventually be quoted against.
    """
    def mean(sample: list[dict], col: str) -> dict:
        vals = [r[col] for r in sample if r[col] is not None]
        return {"n": len(vals), "unread": len(sample) - len(vals),
                "mean": round(sum(vals) / len(vals), 2) if vals else None}

    return {
        "note": ("Players on the flop is presence, so a hand with an unjudged "
                 "plate is left out rather than counted one player short."),
        "dealt": {"label": "Players dealt per hand", **mean(rows, "n_dealt")},
        "flop": {"label": "Players on the flop", **mean(flops, "n_flop")},
    }


PACE_NOTE = (
    "Per table-hour, summing each table session's own span, because the "
    "tables are played at once. Gaps while a table was covered sit inside its "
    "span, so this is a lower bound.")


def _pace(rows: list[dict]) -> dict:
    """Hands per table-hour, from the hand timestamps.

    Per TABLE-hour, summing each table session's own span: the tables are
    played simultaneously, so dividing the hand count by the wall clock of
    the recording would report the multi-tabling rate rather than how fast a
    table runs. Gaps while a table was covered or off-window are inside its
    span and are not subtracted -- nothing measures them -- so this is a
    LOWER bound on how fast a table was dealing.
    """
    spans: dict[str, list[int]] = {}

    for r in rows:
        if r["t_start_ms"] is None or r["t_end_ms"] is None:
            continue
        lo, hi = spans.setdefault(r["table_session_id"], [r["t_start_ms"], r["t_end_ms"]])
        spans[r["table_session_id"]] = [min(lo, r["t_start_ms"]),
                                        max(hi, r["t_end_ms"])]
    table_hours = sum(hi - lo for lo, hi in spans.values()) / 3_600_000
    timed = sum(1 for r in rows
                if r["t_start_ms"] is not None and r["t_end_ms"] is not None)
    return {
        "note": PACE_NOTE,
        "hands": timed, "table_sessions": len(spans),
        "table_hours": round(table_hours, 2) if table_hours else None,
        "hands_per_table_hour": (round(timed / table_hours, 1)
                                 if table_hours else None),
    }
