"""Resolve OCR'd seat names to stable player identities.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.]

This module is OPTIONAL and nothing else depends on it. Ingest, hand
reconstruction and hero-only review all work with it removed; what is lost is
`Seat.player_id` and anything built on it. That isolation is deliberate:
opponent identity tracking is the part that runs into GGPoker's rules on
third-party data collection, so it has to be switchable off in one place.

Raw OCR strings NEVER become identities directly. Observations go in, a
resolution step runs separately and re-runnably, and only then is a player_id
attached -- otherwise every aggregate inherits the OCR error rate permanently.

What the measurements changed about the plan
--------------------------------------------
CLAUDE.md's rung 2 is "per-character confidence as wildcards, from Tesseract's
TSV output". Two findings:

  * TSV reports confidence per WORD, and a seat name is one word, so it cannot
    say which character is doubtful. hOCR with hocr_char_boxes=1 does report
    per character.
  * It does not matter, because per-character confidence DOES NOT DISCRIMINATE
    here. Measured against a known name over 20 frames x 4 tables: median
    confidence 98.6 on characters that were right and 97.9 on characters that
    were wrong, and not one wrong character scored below 70. Tesseract is
    confidently wrong, so wildcarding low-confidence characters would wildcard
    nothing.

The errors are systematic per seat instead: the same table misreads the same
name the same way in every frame, so per-seat modal voting (rung 1) locks the
mistake in rather than averaging it out. The hero, whose name is known, read as

    Zayveapoker_777   cayeeapoker_777   Zayveapoker_?77   fayveanoker_/77

on the four tables -- right on one, consistently wrong on two.

What works is voting character-wise ACROSS tables. No position is wrong on a
majority of tables, so the vote recovers the name exactly where per-seat
consensus cannot. That is also precisely the v1 goal of identifying opponents
who persist across tables within a video.

Clustering threshold: measured over 382 real cross-table pairs with known
answers, the same player scored 0.750-1.000 and different players at most
0.516. The threshold sits in that gap.
"""

from __future__ import annotations

import collections
import difflib
import functools
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .model import Hand

# Measured gap is 0.516 (highest different-player) to 0.750 (lowest same
# player). Midpoint, so neither side is close to it.
MERGE_THRESHOLD = 0.63

# How many hands a group must hold in a session before its seat there counts as
# evidence that someone else was sitting in it. One is not enough: a seat number
# comes from geometry, and a single frame of bad geometry renumbers a whole
# table for that frame (see frame._off_ring), so a lone hand at an odd seat is
# far more likely a misread than a second person. Measured on the two-video
# corpus, three opponents -- TundraMark, waszkiw, Mathew Lewis -- were each
# split into two identities by exactly one such hand vetoing a merge of 12-30
# consistent ones. Someone who really sat at a table appears in several hands.
CONFLICT_MIN_HANDS = 2


@dataclass
class Observation:
    """One seat, held across one hand, with every read of its name."""

    table_session_id: str
    hand_id: str
    seat: int
    reads: list[str]
    is_hero: bool = False

    # CACHED, and that is not a micro-optimisation. Clustering compares this
    # string millions of times, and as a plain property every one of those
    # comparisons re-ran the whole character-wise vote -- a Counter and a
    # most_common() per character position. Profiled on 110 hands: vote() was
    # called 3.7 million times for 124 of 128 seconds, 97% of resolution.
    # `reads` is never mutated after an Observation is built, so one
    # computation per observation is all that was ever needed.
    @functools.cached_property
    def consensus(self) -> str:
        return vote(self.reads)


@dataclass
class Player:
    player_id: str
    name: str
    confidence: float
    is_hero: bool = False
    observations: list[Observation] = field(default_factory=list)

    @property
    def hand_ids(self) -> list[str]:
        return sorted({o.hand_id for o in self.observations})

    @property
    def table_sessions(self) -> list[str]:
        return sorted({o.table_session_id for o in self.observations})

    @property
    def variants(self) -> list[tuple[str, int]]:
        c = collections.Counter(r for o in self.observations for r in o.reads)
        return c.most_common()


# Resolution compares the same handful of strings over and over: every
# observation against every member of every candidate group, then again for
# every pair of groups in _reconcile, which restarts its whole scan after each
# merge. The corpus holds thousands of observations but only a few hundred
# DISTINCT names, so almost every one of those calls is a repeat.
#
# Measured on a 573-hand corpus: resolution had not finished after 15 minutes
# at 100% CPU, and it runs on every ingest because identity is resolved
# corpus-wide. Caching is safe because similarity is a pure function of its
# two arguments -- the cache changes how often it runs, never what it returns.
# The key is left unordered rather than sorted: SequenceMatcher is not
# guaranteed symmetric, so reordering could change a result.
@functools.lru_cache(maxsize=1 << 20)
def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def similarity(a: str, b: str) -> float:
    return _ratio(a.casefold(), b.casefold())


def vote(reads: list[str]) -> str:
    """Character-wise majority vote over several reads of one name.

    The most common read is the spine; every other read is aligned to it and
    votes position by position. Alignment matters because the reads differ in
    length ("fayveap." against "Zayveapoker_777"), and a plain positional vote
    would compare unrelated characters.

    Insertions relative to the spine are dropped: there is nowhere to put them,
    and the spine being the modal read makes them rare.
    """
    reads = [r for r in reads if r]
    if not reads:
        return ""
    spine = collections.Counter(reads).most_common(1)[0][0]
    votes: list[collections.Counter] = [collections.Counter() for _ in spine]
    for read in reads:
        matcher = difflib.SequenceMatcher(None, spine, read)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    votes[i1 + k][spine[i1 + k]] += 1
            elif tag == "replace":
                for k in range(min(i2 - i1, j2 - j1)):
                    votes[i1 + k][read[j1 + k]] += 1
            # 'delete' -> this read is missing the spine's character: no vote.
            # 'insert' -> extra character with no spine position: dropped.
    out = []
    for counter in votes:
        if counter:
            out.append(counter.most_common(1)[0][0])
    return "".join(out).strip()


def agreement(reads: list[str], name: str) -> float:
    """Fraction of reads that match the resolved name exactly."""
    reads = [r for r in reads if r]
    if not reads:
        return 0.0
    return sum(1 for r in reads if r == name) / len(reads)


def observe(hands: list[Hand]) -> list[Observation]:
    """Pull one observation per seat per hand out of the hand records."""
    out = []
    for hand in hands:
        for seat in hand.seats:
            if not seat.name_raw:
                continue
            out.append(Observation(
                table_session_id=hand.table_session_id,
                hand_id=hand.hand_id,
                seat=seat.seat,
                reads=[seat.name_raw],
                is_hero=seat.is_hero,
            ))
    return out


def _player_id(name: str, key: str) -> str:
    return hashlib.sha1(f"{name}\x1f{key}".encode()).hexdigest()[:16]


def _session_seats(group) -> dict:
    """session -> {seat: hands} for one group."""
    out: dict = {}
    for o in group:
        out.setdefault(o.table_session_id, collections.Counter())[o.seat] += 1
    return out


def _consensus_set(group: list) -> tuple[str, ...]:
    """The distinct consensus strings in a group, order preserved."""
    seen: dict[str, None] = {}
    for o in group:
        seen.setdefault(o.consensus, None)
    return tuple(seen)


@functools.lru_cache(maxsize=1 << 16)
def _counts(s: str) -> collections.Counter:
    return collections.Counter(s)


@functools.lru_cache(maxsize=1 << 16)
def _fold(s: str) -> str:
    return s.casefold()


def _upper_bound(a: str, b: str, floor: float = 0.0) -> float:
    """The most `similarity(a, b)` could possibly be, without matching.

    `SequenceMatcher.ratio()` is 2*(matching characters)/(total length), and
    two quantities bound it from ABOVE without doing the matching: the shorter
    string's length, and the characters the two strings have in common counted
    as multisets. Neither can be beaten by any arrangement, so a pair they
    rule out is ruled out exactly, not approximately -- this is difflib's own
    `real_quick_ratio`/`quick_ratio` pair, computed without building a matcher
    per pair. Both arguments must already be casefolded.

    `floor` is the lowest bound worth knowing exactly. The length bound is a
    division and the multiset bound is a walk over one string's characters,
    so the cheap one answers first and the expensive one is skipped where it
    cannot change the verdict. Leaving it out cost 27 seconds of a 145-second
    resolution: the bound was being computed in full ten million times.
    """
    la, lb = len(a), len(b)
    total = la + lb
    if not total:
        return 1.0              # two empty strings: difflib calls that 1.0
    bound = 2 * min(la, lb) / total
    if bound < floor:
        return bound
    ca, cb = _counts(a), _counts(b)
    if len(ca) > len(cb):
        ca, cb = cb, ca         # walk the shorter alphabet
    shared = sum(min(n, cb[ch]) for ch, n in ca.items() if ch in cb)
    return min(bound, 2 * shared / total)


def best_similarity(name: str, against, floor: float) -> float:
    """The best `similarity(name, x)` over `against`, or anything under
    `floor` where none of them reaches it.

    `resolve`'s greedy pass needs the best SCORE and not just a verdict, so
    `_at_least` cannot serve it and it ran `ratio()` against every distinct
    name of every group: 153,780 calls through `max`, half the cost of a
    corpus load, with `difflib.find_longest_match` the largest single leaf in
    the profile. The bounds that make `_at_least` cheap work here too, and
    the floor is what makes the answer interchangeable: every caller compares
    the score with a threshold it can never fall below, so a pair the bounds
    rule out needs no number, only a small one.
    """
    folded = _fold(name)
    best = 0.0
    for other in against:
        other = _fold(other)
        # Anything at or below the best so far cannot win either, so the
        # floor rises as the walk goes on.
        if _upper_bound(folded, other, max(floor, best)) <= max(floor, best):
            continue
        best = max(best, _ratio(folded, other))
    return best


class _NameIndex:
    """Every distinct group name, in one array, so one string can be scored
    against all of them at once.

    THE REASON THIS EXISTS. The greedy pass asked, for every observation,
    "how well does this name read like each group's?" -- and it asked it of
    EVERY group, in Python, one at a time. That is the corpus times the
    players: 160,000 observations against 2,177 groups is 350 million turns
    of a loop, and caching the answer per (name, group) removed the
    arithmetic but not the walk. Profiled here on a synthetic corpus, the
    greedy pass was 40 of 45 seconds and `_reconcile` was 5 -- the opposite
    of what the notes assumed.

    What removes the walk is that the same two bounds `_upper_bound` uses are
    pure arithmetic on lengths and character counts, so they can be computed
    for every name at once. Names are appended and never change, so a string
    that has already been scored only has to look at the names added since.

    EXACT, not approximate. The prefilter keeps every name whose bound is
    strictly above the threshold, which is a superset of the names
    `best_similarity` would have looked at: a name it skipped had a bound at
    or below the running floor, so its ratio cannot beat the best either way.
    `_ratio` then decides, the same call on the same two folded strings.
    """

    def __init__(self) -> None:
        self.names: list[str] = []        # folded, append-only
        self.group: list[int] = []        # which group each name belongs to
        self._col: dict[str, int] = {}
        self._counts = np.zeros((0, 0), dtype=np.int32)
        self._lens = np.zeros(0, dtype=np.int32)
        self._pending: list[str] = []

    def __len__(self) -> int:
        return len(self.names)

    def add(self, folded: str, group: int) -> None:
        self.names.append(folded)
        self.group.append(group)
        self._pending.append(folded)

    def _flush(self) -> None:
        if not self._pending:
            return
        for name in self._pending:
            for ch in name:
                if ch not in self._col:
                    self._col[ch] = len(self._col)
        width = len(self._col)
        rows = np.zeros((len(self._pending), width), dtype=np.int32)
        for r, name in enumerate(self._pending):
            for ch in name:
                rows[r, self._col[ch]] += 1
        if self._counts.shape[1] < width:
            self._counts = np.pad(
                self._counts,
                ((0, 0), (0, width - self._counts.shape[1])))
        self._counts = np.vstack([self._counts, rows]) if len(self._counts) \
            else rows
        self._lens = np.concatenate(
            [self._lens, np.fromiter((len(n) for n in self._pending),
                                     dtype=np.int32,
                                     count=len(self._pending))])
        self._pending = []

    def candidates(self, folded: str, lo: int, threshold: float):
        """Indices at or after `lo` whose upper bound beats `threshold`."""
        self._flush()
        if lo >= len(self.names):
            return []
        lens = self._lens[lo:]
        total = lens + len(folded)
        # difflib's real_quick_ratio: 2 * the shorter length / both lengths.
        bound = 2.0 * np.minimum(lens, len(folded)) / total
        live = np.flatnonzero(bound > threshold)
        if not len(live):
            return []
        # difflib's quick_ratio: characters in common as multisets. Only
        # computed where the cheap bound did not already settle it, which is
        # the same order `_upper_bound` does it in and for the same reason.
        vec = np.zeros(self._counts.shape[1], dtype=np.int32)
        for ch in folded:
            col = self._col.get(ch)
            if col is not None:
                vec[col] += 1
        rows = self._counts[lo:][live]
        shared = np.minimum(rows, vec).sum(axis=1)
        keep = np.minimum(bound[live], 2.0 * shared / total[live]) > threshold
        return (live[keep] + lo).tolist()


class Decisions:
    """A person's verdicts on pairs of names, as resolution reads them.

    Two things the clustering cannot work out for itself. `apart` is a pair
    of names that read alike and are two people; `together` is a pair that
    read differently and are one -- a rename, or an OCR error no edit
    distance recovers.

    Held folded, because every name inside resolution is folded
    (`_Facts.names`), and empty by default so the no-verdicts path is the
    one that was always there. The store is `railbird/db/identity.py`.
    """

    def __init__(self, pairs=()) -> None:
        self.apart: dict[str, set[str]] = {}
        self.together: list[tuple[str, str]] = []
        for name_a, name_b, same in pairs:
            a, b = _fold(name_a), _fold(name_b)
            if not a or not b or a == b:
                continue
            if same:
                self.together.append((a, b))
            else:
                self.apart.setdefault(a, set()).add(b)
                self.apart.setdefault(b, set()).add(a)

    def __bool__(self) -> bool:
        return bool(self.apart or self.together)

    def kept_apart(self, names_a, names_b) -> bool:
        """Is any name on one side pinned apart from any on the other?

        One pinned pair vetoes the whole merge. The alternative -- merging
        anyway because the other names agree -- would put the two names the
        person separated back in one cluster, which is the thing they said
        not to do.
        """
        if not self.apart:
            return False
        for a in names_a:
            against = self.apart.get(a)
            if against and any(b in against for b in names_b):
                return True
        return False

    def joined(self, names_a, names_b) -> bool:
        """Is any name on one side pinned to any on the other?"""
        for a, b in self.together:
            if (a in names_a and b in names_b) or (b in names_a
                                                   and a in names_b):
                return True
        return False


def _at_least(a: str, b: str, threshold: float) -> bool:
    """Is `similarity(a, b)` at least `threshold`? Two cheap bounds first.

    `SequenceMatcher.ratio()` is 2*(matching characters)/(total length), and
    two quantities bound it from ABOVE without doing the matching: the shorter
    string's length, and the characters the two strings have in common
    counted as multisets. Neither can be beaten by any arrangement, so a pair
    they rule out is ruled out exactly, not approximately -- this is difflib's
    own `real_quick_ratio`/`quick_ratio` pair, computed without building a
    matcher per pair.

    THE REASON THIS EXISTS. `_reconcile` asks the name question of millions of
    pairs, and the corpus holds 10,519 distinct consensus strings, so the
    `_ratio` cache cannot hold the cross product and `ratio()` runs again and
    again on names that share almost nothing. Nearly every pair is two
    strangers, and a stranger is refused by counting characters.
    """
    if _upper_bound(a, b, threshold) < threshold:
        return False
    return _ratio(a, b) >= threshold


def _names_match(a: tuple[str, ...], b: tuple[str, ...],
                 threshold: float) -> bool:
    """Does any name on one side read like any name on the other?

    The old form took a MAX over the cross product and compared it with the
    threshold. Only the comparison was ever wanted, so the first pair over the
    line now ends it.
    """
    return any(_at_least(x, y, threshold) for x in a for y in b)


@dataclass
class _Facts:
    """Everything `_compatible` asks of a group, worked out once.

    All three are O(group) to build and none of them changes while the group
    does not, but `_compatible` was rebuilding them on both sides of every
    pair it judged -- and `_reconcile` judges millions of pairs. The hero
    group alone holds thousands of observations, so it was walked thousands
    of times to answer the same question.
    """

    # Distinct consensus strings, in order, ALREADY CASEFOLDED: `_at_least`
    # requires that, and folding inside the cross product meant one cache
    # lookup per name per pair -- 4.8 million of them on a 800-player
    # synthetic corpus, for a few thousand distinct strings.
    names: tuple[str, ...]
    seats_by_hand: dict                 # hand_id -> {seat}
    session_seats: dict                 # session -> Counter(seat -> hands)


def _facts(group: list) -> _Facts:
    seats_by_hand: dict = {}
    for o in group:
        seats_by_hand.setdefault(o.hand_id, set()).add(o.seat)
    return _Facts(names=tuple(dict.fromkeys(
                      _fold(n) for n in _consensus_set(group))),
                  seats_by_hand=seats_by_hand,
                  session_seats=_session_seats(group))


def _compatible(a: list, b: list, threshold: float) -> bool:
    """May these two groups be the same person? See `_compatible_facts`."""
    return _compatible_facts(_facts(a), _facts(b), threshold)


def _compatible_facts(fa: _Facts, fb: _Facts, threshold: float) -> bool:
    """May these two groups be the same person?

    Two rules, and the difference between them is the whole point.

    SAME HAND, different seat -- absolute. Both seats were occupied at one
    table at one instant, so they are two people no matter how alike the names
    read. No amount of evidence makes that one person.

    SAME SESSION, different HANDS, different seat -- a judgement. A player's
    seat is fixed for a session, so this normally means two people. But a seat
    number comes from geometry, and one frame of bad geometry renumbers the
    whole table at once (frame._off_ring), so a group holding a single hand at
    an odd seat is more likely a misread than a second player. It takes
    CONFLICT_MIN_HANDS agreeing hands to argue against a merge -- which anyone
    who genuinely sat at that table will have.
    """
    # Over DISTINCT consensus strings, not over every observation. A group of
    # forty reads of one player usually holds one or two distinct consensus
    # values, so the cross product collapses from |a|x|b| to a handful. The
    # result is unchanged by construction: a max over a multiset is the max
    # over its distinct values.
    if not _names_match(fa.names, fb.names, threshold):
        return False
    # Walk the SMALLER side and look up in the larger. The hands and sessions
    # two groups SHARE are the same list whichever way round it is found, but
    # the cost is not: a regular's group holds tens of thousands of hands, and
    # walking it to ask about a group of one was most of resolution's time.
    ha, hb = fa.seats_by_hand, fb.seats_by_hand
    for hand in (ha if len(ha) <= len(hb) else hb):
        seats, mine = hb.get(hand), ha.get(hand)
        if seats is not None and mine is not None and not seats <= mine:
            return False        # both seats filled in the same hand
    sa, sb = fa.session_seats, fb.session_seats
    for session in (sa if len(sa) <= len(sb) else sb):
        ca, cb = sa.get(session), sb.get(session)
        if ca is None or cb is None:
            continue
        if ca.most_common(1)[0][0] == cb.most_common(1)[0][0]:
            continue
        if sum(ca.values()) >= CONFLICT_MIN_HANDS and \
                sum(cb.values()) >= CONFLICT_MIN_HANDS:
            return False        # both sat there often enough to be believed
    return True


def _merge_facts(fa: _Facts, fb: _Facts) -> _Facts:
    """`fa` grown by `fb`, without walking either group again.

    `_facts` is O(the group), and the hero group holds a hundred thousand
    observations, so rebuilding it on every merge made the merges themselves
    the cost. All three fields compose: the names concatenate, the hands union
    their seats, and the session counters add.
    """
    names = dict.fromkeys(fa.names)
    for n in fb.names:
        names.setdefault(n, None)
    for hand, seats in fb.seats_by_hand.items():
        fa.seats_by_hand.setdefault(hand, set()).update(seats)
    for session, counter in fb.session_seats.items():
        mine = fa.session_seats.get(session)
        if mine is None:
            fa.session_seats[session] = counter.copy()
        else:
            mine.update(counter)
    return _Facts(names=tuple(names), seats_by_hand=fa.seats_by_hand,
                  session_seats=fa.session_seats)


def _reconcile(groups: list[list], threshold: float,
               decisions: Decisions | None = None) -> list[list]:
    """Second pass: merge groups the greedy pass could not have merged.

    Clustering is greedy and single-pass, so it decides a conflict at the
    moment it first sees one -- when both sides may be a single hand and there
    is no way to tell which is the misread. By the end there is: the counts are
    in. This pass revisits those decisions with the whole picture.

    It runs to a FIXED POINT: it ends when no two groups left are compatible.
    Which pair is merged first is not fixed and never was -- the greedy pass
    ahead of it settles that -- so what this guarantees is the ending, not an
    order.

    It used to send the double loop back to (0, 0) after every merge, which is
    where the hours went. A merge changes the verdict of exactly the pairs the
    merged group is in; every other pair's verdict stands, and `ruled_out`
    already knew that, so the restart re-walked a corpus-sized list of groups
    to skip almost all of it. MEASURED on the corpus 2026-12-19: 4,169 groups,
    and resolution had not finished reconciling after two and a half hours.
    Re-testing just the group that CHANGED is the same set of judgements with
    the walk taken out -- quadratic in the groups once, rather than once per
    merge.

    A merged-away group leaves a HOLE rather than being deleted, so an index
    keeps naming the same group for the whole pass. Deleting shifted every
    index above it, which is why the old loop could only ever start again from
    the beginning.
    """
    # Copied, and then grown with `extend` rather than `+`: a group that
    # absorbs a thousand others would otherwise rebuild its whole member
    # list a thousand times.
    live: list[list | None] = [list(g) for g in groups]
    facts: list[_Facts | None] = [_facts(g) for g in live]
    # A token per group, minted fresh whenever a group CHANGES. `ruled_out`
    # remembers the pairs already judged not-the-same, by the tokens the two
    # groups carried when it was judged -- so a merged group's old verdicts
    # are dropped along with its old token and nothing stale is believed.
    tokens = list(range(len(live)))
    fresh = len(live)
    ruled_out: set[tuple[int, int]] = set()
    # The pair key is SORTED, so a verdict is remembered once for both
    # directions. That is what makes re-testing only the merged group enough:
    # a merge changes one group's token, and whichever side asks next finds
    # the pair missing from `ruled_out` and asks again. Re-queueing every
    # other group as well would put the quadratic walk straight back.
    #
    # Each group is visited once, and keeps absorbing until it can absorb
    # nothing more. Nothing is revisited: a merge changes one group's token,
    # and whoever asks about that pair next finds no verdict and asks again.
    for i in range(len(live)):
        while live[i] is not None:
            merged_any = False
            for j in range(len(live)):
                if j == i or live[j] is None:
                    continue
                pair = (min(tokens[i], tokens[j]), max(tokens[i], tokens[j]))
                if pair in ruled_out:
                    continue
                if decisions is not None and decisions.kept_apart(
                        facts[i].names, facts[j].names):
                    ruled_out.add(pair)
                    continue
                if not _compatible_facts(facts[i], facts[j], threshold):
                    ruled_out.add(pair)
                    continue
                live[i].extend(live[j])
                facts[i] = _merge_facts(facts[i], facts[j])
                live[j] = facts[j] = None
                merged_any = True
            if not merged_any:
                break
            # One new token per SWEEP, not per merge. A merge makes every
            # verdict about this group stale, and minting the token inside the
            # loop meant re-asking all 4,169 of them after each absorption --
            # a group that swallows a thousand others then costs a thousand
            # full scans. Absorbing everything compatible first and re-asking
            # once collapses that to a handful of scans: the refusals made
            # during a sweep are keyed on the token the group carried while it
            # was being asked, so they are dropped here and asked again with
            # the group as it now stands.
            tokens[i] = fresh
            fresh += 1
    return [g for g in live if g is not None]


def _join_pinned(groups: list[list], decisions: Decisions) -> list[list]:
    """Merge the groups a person pinned together.

    Runs after `_reconcile`, on whole groups rather than on observations, so
    one verdict carries every hand behind both names -- the unit of review is
    the cluster (railbird/CLAUDE.md).

    The one thing a verdict cannot overrule is two seats filled in the SAME
    hand: both chairs were occupied at one instant, so that is two people
    whatever the names say. Such a pair is left unmerged rather than
    refused loudly; the page can see it still split and the records say why.
    """
    live: list[list | None] = [list(g) for g in groups]
    facts: list[_Facts | None] = [_facts(g) for g in live]
    changed = True
    while changed:
        changed = False
        for i in range(len(live)):
            if live[i] is None:
                continue
            for j in range(i + 1, len(live)):
                if live[j] is None:
                    continue
                if not decisions.joined(facts[i].names, facts[j].names):
                    continue
                if _same_hand_clash(facts[i], facts[j]):
                    continue
                live[i].extend(live[j])
                facts[i] = _merge_facts(facts[i], facts[j])
                live[j] = facts[j] = None
                changed = True
    return [g for g in live if g is not None]


def _same_hand_clash(fa: _Facts, fb: _Facts) -> bool:
    """Do these two groups hold different seats of one hand?"""
    ha, hb = fa.seats_by_hand, fb.seats_by_hand
    for hand in (ha if len(ha) <= len(hb) else hb):
        seats, mine = hb.get(hand), ha.get(hand)
        if seats is not None and mine is not None and not seats <= mine:
            return True
    return False


def resolve(observations: list[Observation], *,
            threshold: float = MERGE_THRESHOLD,
            decisions: Decisions | None = None) -> list[Player]:
    """Cluster observations into players.

    `decisions` is the person's own verdicts on pairs of names, which
    overrule the name matching in both directions -- see `Decisions`. None
    means none, and that path is the clustering exactly as it was.

    Two constraints keep this honest:

      * Two seats occupied at the SAME table session are different people, so
        they are never merged however alike their names read.
      * Every hero observation is the same person by construction -- the client
        only ever shows one hero -- so they are merged outright rather than
        left to name matching, which is exactly where the OCR is worst.
    """
    groups: list[list[Observation]] = []
    hero_group: list[Observation] = []

    # Two indexes maintained alongside `groups`, both derived from it.
    # `names` holds each group's DISTINCT consensus strings; `blocked` maps
    # each session the group occupies to the seats it holds there, which is
    # what the veto below actually asks -- a flat set of (session, seat)
    # pairs made the veto a SEARCH whose cost grew with the group's own
    # size, and a group is every hand a regular was ever seen in.
    names: list[dict[str, None]] = []
    folded: list[set[str]] = []
    blocked: list[dict[str, set]] = []
    # One array of every group name (see _NameIndex), plus, per distinct
    # consensus string, the groups it could join and how well it reads like
    # each -- and how far down the array that answer is up to date. A string
    # asked twice only looks at the names added in between, which is what
    # takes the corpus-by-players walk out of the pass.
    index = _NameIndex()
    cands: dict[str, dict[int, float]] = {}
    marks: dict[str, int] = {}

    def _scored(consensus: str) -> dict[int, float]:
        seen = cands.get(consensus)
        if seen is None:
            seen = cands[consensus] = {}
        lo = marks.get(consensus, 0)
        if lo < len(index):
            folded = _fold(consensus)
            for k in index.candidates(folded, lo, threshold):
                score = _ratio(folded, index.names[k])
                if score >= threshold:
                    g = index.group[k]
                    if score > seen.get(g, 0.0):
                        seen[g] = score
            marks[consensus] = len(index)
        return seen

    for obs in observations:
        if obs.is_hero:
            hero_group.append(obs)
            continue
        best_score, best_i = threshold, None
        mine = (_fold(obs.consensus),)
        for i, score in _scored(obs.consensus).items():
            # A name the person separated from this one. Checked before the
            # seat veto because it is the stronger statement of the two.
            if decisions is not None and decisions.kept_apart(mine,
                                                              folded[i]):
                continue
            # Someone else at that table at that time: the group holds the
            # same session at a DIFFERENT seat.
            seats = blocked[i].get(obs.table_session_id)
            if seats and seats != {obs.seat}:
                continue
            # The old walk went through the groups in order and took the
            # best with `>=`, so the LAST group holding the best score won.
            # Kept, because the clustering's output is compared run to run.
            if score > best_score or (score == best_score
                                      and (best_i is None or i > best_i)):
                best_score, best_i = score, i
        if best_i is None:
            index.add(_fold(obs.consensus), len(groups))
            groups.append([obs])
            names.append({obs.consensus: None})
            folded.append({_fold(obs.consensus)})
            blocked.append({obs.table_session_id: {obs.seat}})
        else:
            groups[best_i].append(obs)
            if obs.consensus not in names[best_i]:
                names[best_i][obs.consensus] = None
                folded[best_i].add(_fold(obs.consensus))
                index.add(_fold(obs.consensus), best_i)
            blocked[best_i].setdefault(obs.table_session_id,
                                       set()).add(obs.seat)

    if hero_group:
        groups.insert(0, hero_group)

    groups = _reconcile(groups, threshold, decisions)
    if decisions is not None and decisions.together:
        groups = _join_pinned(groups, decisions)

    players = []
    for group in groups:
        reads = [r for o in group for r in o.reads]
        name = vote(reads)
        # Anchor the id to ONE observation -- the earliest seat this cluster
        # was seen at -- rather than taking the minimum session and the
        # minimum seat separately. Those two minima can come from different
        # observations, and then two clusters that share neither a session nor
        # a seat can still produce the same key: measured on a 300s parse,
        # where two groups the clustering had deliberately REFUSED to merge
        # ("G Stepanyan" at Purple 27 seats 5 and 8) collided on one id and
        # were silently merged again by the database's primary key. Groups
        # partition the observations, so anchoring on a whole observation
        # makes a collision impossible.
        anchor = min((o.table_session_id, o.seat, o.hand_id) for o in group)
        key = "{0}#{1}#{2}".format(*anchor)
        players.append(Player(
            player_id=_player_id(name, key),
            name=name,
            confidence=agreement(reads, name),
            is_hero=any(o.is_hero for o in group),
            observations=group,
        ))
    players.sort(key=lambda p: (not p.is_hero, -len(p.hand_ids), p.name))
    return players


def apply(hands: list[Hand], players: list[Player]) -> int:
    """Write resolved player_ids onto the hand records. Returns seats filled."""
    index = {}
    for p in players:
        for o in p.observations:
            index[(o.hand_id, o.seat)] = p
    filled = 0
    for hand in hands:
        for seat in hand.seats:
            p = index.get((hand.hand_id, seat.seat))
            if p is not None:
                seat.player_id = p.player_id
                filled += 1
    return filled


def link(hands: list[Hand], *, threshold: float = MERGE_THRESHOLD,
         decisions: Decisions | None = None) -> list[Player]:
    """observe -> resolve -> apply, the whole seam in one call."""
    players = resolve(observe(hands), threshold=threshold,
                      decisions=decisions)
    apply(hands, players)
    return players
