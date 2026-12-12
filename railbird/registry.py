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


def _best_similarity(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    return max(similarity(x, y) for x in a for y in b)


@dataclass
class _Facts:
    """Everything `_compatible` asks of a group, worked out once.

    All three are O(group) to build and none of them changes while the group
    does not, but `_compatible` was rebuilding them on both sides of every
    pair it judged -- and `_reconcile` judges millions of pairs. The hero
    group alone holds thousands of observations, so it was walked thousands
    of times to answer the same question.
    """

    names: tuple[str, ...]              # distinct consensus strings, in order
    seats_by_hand: dict                 # hand_id -> {seat}
    session_seats: dict                 # session -> Counter(seat -> hands)


def _facts(group: list) -> _Facts:
    seats_by_hand: dict = {}
    for o in group:
        seats_by_hand.setdefault(o.hand_id, set()).add(o.seat)
    return _Facts(names=_consensus_set(group), seats_by_hand=seats_by_hand,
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
    if _best_similarity(fa.names, fb.names) < threshold:
        return False
    for hand, seats in fb.seats_by_hand.items():
        mine = fa.seats_by_hand.get(hand)
        if mine is not None and not seats <= mine:
            return False        # both seats filled in the same hand
    sa, sb = fa.session_seats, fb.session_seats
    for session in set(sa) & set(sb):
        ca, cb = sa[session], sb[session]
        if ca.most_common(1)[0][0] == cb.most_common(1)[0][0]:
            continue
        if sum(ca.values()) >= CONFLICT_MIN_HANDS and \
                sum(cb.values()) >= CONFLICT_MIN_HANDS:
            return False        # both sat there often enough to be believed
    return True


def _reconcile(groups: list[list], threshold: float) -> list[list]:
    """Second pass: merge groups the greedy pass could not have merged.

    Clustering is greedy and single-pass, so it decides a conflict at the
    moment it first sees one -- when both sides may be a single hand and there
    is no way to tell which is the misread. By the end there is: the counts are
    in. This pass revisits those decisions with the whole picture.
    """
    facts = [_facts(g) for g in groups]
    # A token per group, minted fresh whenever a group CHANGES. `ruled_out`
    # remembers the pairs already judged not-the-same, by the tokens the two
    # groups carried when it was judged -- so a merged group's old verdicts
    # are dropped along with its old token and nothing stale is believed.
    #
    # This is bookkeeping, not a different answer. The scan order and the
    # merges are exactly what they were; the only pairs skipped are ones
    # `_compatible` has already refused with both groups unchanged since.
    # Measured on 10 recordings: 650 groups and 181 merges cost 10.1 MILLION
    # compatibility judgements, because every merge sent the double loop back
    # to the start over a corpus-sized list of groups. The work is quadratic
    # in the groups and the merges MULTIPLIED it; now they add to it.
    tokens = list(range(len(groups)))
    fresh = len(groups)
    ruled_out: set[tuple[int, int]] = set()
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                pair = (tokens[i], tokens[j])
                if pair in ruled_out:
                    continue
                if _compatible_facts(facts[i], facts[j], threshold):
                    groups[i] = groups[i] + groups[j]
                    del groups[j]
                    facts[i] = _facts(groups[i])
                    del facts[j]
                    tokens[i] = fresh
                    fresh += 1
                    del tokens[j]
                    merged = True
                    break
                ruled_out.add(pair)
            if merged:
                break
    return groups


def resolve(observations: list[Observation], *,
            threshold: float = MERGE_THRESHOLD) -> list[Player]:
    """Cluster observations into players.

    Two constraints keep this honest:

      * Two seats occupied at the SAME table session are different people, so
        they are never merged however alike their names read.
      * Every hero observation is the same person by construction -- the client
        only ever shows one hero -- so they are merged outright rather than
        left to name matching, which is exactly where the OCR is worst.
    """
    groups: list[list[Observation]] = []
    hero_group: list[Observation] = []

    # Three indexes maintained alongside `groups`, all derived from it, so the
    # inner loop stops rescanning every member of every group for every
    # observation. `names` holds each group's DISTINCT consensus strings;
    # `blocked` maps each session the group occupies to the seats it holds
    # there, which is what the veto below actually asks -- a flat set of
    # (session, seat) pairs made the veto a SEARCH whose cost grew with the
    # group's own size, and a group is every hand a regular was ever seen in.
    #
    # `scores` is the third, and the one the greedy pass needed: the score
    # between one name and one group is a pure function of the two, and the
    # OCR error is systematic per seat (see the reads above), so a seat-session
    # reads as a handful of distinct strings over hundreds of hands and nearly
    # every observation asks a question already answered. `version` counts the
    # strings a group holds, so an entry computed before the group grew is
    # recognised as stale instead of being invalidated by sweeping the cache.
    names: list[dict[str, None]] = []
    blocked: list[dict[str, set]] = []
    scores: dict[tuple[str, int], tuple[int, float]] = {}
    version: list[int] = []

    for obs in observations:
        if obs.is_hero:
            hero_group.append(obs)
            continue
        best, best_score, best_i = None, threshold, None
        for i, group in enumerate(groups):
            # Someone else at that table at that time: the group holds the
            # same session at a DIFFERENT seat.
            seats = blocked[i].get(obs.table_session_id)
            if seats and seats != {obs.seat}:
                continue
            hit = scores.get((obs.consensus, i))
            if hit is not None and hit[0] == version[i]:
                score = hit[1]
            else:
                score = max(similarity(obs.consensus, g) for g in names[i])
                scores[(obs.consensus, i)] = (version[i], score)
            if score >= best_score:
                best, best_score, best_i = group, score, i
        if best is None:
            groups.append([obs])
            names.append({obs.consensus: None})
            version.append(1)
            blocked.append({obs.table_session_id: {obs.seat}})
        else:
            best.append(obs)
            names[best_i].setdefault(obs.consensus, None)
            version[best_i] = len(names[best_i])
            blocked[best_i].setdefault(obs.table_session_id,
                                       set()).add(obs.seat)

    if hero_group:
        groups.insert(0, hero_group)

    groups = _reconcile(groups, threshold)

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


def link(hands: list[Hand], *, threshold: float = MERGE_THRESHOLD) -> list[Player]:
    """observe -> resolve -> apply, the whole seam in one call."""
    players = resolve(observe(hands), threshold=threshold)
    apply(hands, players)
    return players
