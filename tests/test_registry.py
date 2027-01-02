"""Identity resolution: character voting, clustering, and the optional seam.

The strings here are real reads taken from the corpus, not invented noise.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.model import Hand, Seat, TableId
from railbird.registry import (MERGE_THRESHOLD, Observation, apply, link,
                               observe, resolve, similarity, vote)

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)

# How the hero's name actually read on each of the four tables.
HERO_READS = ["Zayveapoker_777", "cayeeapoker_777",
              "Zayveapoker_?77", "fayveanoker_/77"]


def _hand(hid, session, seats):
    return Hand(hand_id=hid, video_id="vid", table_session_id=session,
                table=TABLE, frame_start=0, frame_end=9, seats=seats)


def test_character_vote():
    """Per-seat modal voting cannot fix a systematic misread; voting
    character-wise across tables can, because no position is wrong on a
    majority of them."""
    assert vote(HERO_READS) == "Zayveapoker_777"
    # Modal voting on the same input returns a wrong answer whenever the
    # correct string is not itself the most common one.
    assert vote(["cayeeapoker_777", "cayeeapoker_777", "Zayveapoker_777"]) \
        == "cayeeapoker_777"
    # Alignment matters: a short truncated read must not shift every position.
    assert vote(["fayveap.", "Zayveapoker_777", "Zayveapoker_777"]) \
        == "Zayveapoker_777"
    assert vote(["Fish_Slayer88", "Fish_S1ayer88", "Fish_Slayer88"]) \
        == "Fish_Slayer88"
    assert vote([]) == "" and vote(["", ""]) == ""
    print("character voting         ok (alignment, systematic misreads)")


def test_threshold_separates():
    """Measured over 382 real cross-table pairs: same player 0.750-1.000,
    different players at most 0.516."""
    same = [("Zayveapoker_777", "fayveanoker_/ 77"),
            ("Zayveapoker_777", "‘Layveapoker_777"),
            ("G Stepanyan", "G Stepanyan")]
    diff = [("‘Layveapoker_777", "LuckyJoker_2475"),
            ("nightOpia", "Nicholas0612"),
            ("Jay321", "Lady1103")]
    for a, b in same:
        assert similarity(a, b) >= MERGE_THRESHOLD, (a, b, similarity(a, b))
    for a, b in diff:
        assert similarity(a, b) < MERGE_THRESHOLD, (a, b, similarity(a, b))
    print("merge threshold          ok (same >= %.2f > different)" % MERGE_THRESHOLD)


def test_same_table_never_merges():
    """Two seats occupied at one table at one time are different people,
    however alike the OCR makes them look."""
    obs = [
        Observation("sess-A", "h1", 1, ["Fish_Slayer88"]),
        Observation("sess-A", "h1", 4, ["Fish_Slayer88"]),   # same table!
    ]
    players = resolve(obs)
    assert len(players) == 2, [p.name for p in players]

    # Across different tables, the identical name is one person.
    obs2 = [
        Observation("sess-A", "h1", 1, ["Fish_Slayer88"]),
        Observation("sess-B", "h9", 4, ["Fish_Slayer88"]),
    ]
    assert len(resolve(obs2)) == 1
    print("same-table constraint    ok (never merged, cross-table merged)")


def test_hero_merges_without_name_matching():
    """The client shows one hero, so hero observations are the same person by
    construction -- which matters because the hero's name is where the OCR is
    worst (30% agreement on the real corpus)."""
    obs = [Observation(f"sess-{i}", f"h{i}", 0, [r], is_hero=True)
           for i, r in enumerate(HERO_READS)]
    players = resolve(obs)
    assert len(players) == 1, [p.name for p in players]
    assert players[0].is_hero and players[0].name == "Zayveapoker_777"
    assert len(players[0].table_sessions) == 4
    print("hero identity            ok (merged by construction, name recovered)")


def test_seam_is_optional():
    """Nothing outside registry.py depends on it: skip it and every record is
    unchanged except player_id."""
    hands = [
        _hand("h1", "sess-A", [Seat(seat=0, name_raw="Zayveapoker_777", is_hero=True),
                               Seat(seat=3, name_raw="G Stepanyan")]),
        _hand("h2", "sess-B", [Seat(seat=0, name_raw="fayveanoker_/77", is_hero=True),
                               Seat(seat=5, name_raw="G Stepanyan")]),
    ]
    assert all(s.player_id is None for h in hands for s in h.seats)

    players = link(hands)
    assert {p.name for p in players} == {"Zayveapoker_777", "G Stepanyan"}
    ids = {(h.hand_id, s.seat): s.player_id for h in hands for s in h.seats}
    assert ids[("h1", 0)] == ids[("h2", 0)], "hero is one player"
    assert ids[("h1", 3)] == ids[("h2", 5)], "same opponent, different seats"
    assert ids[("h1", 0)] != ids[("h1", 3)]

    # Deterministic: re-resolving the same records gives the same ids.
    again = resolve(observe(hands))
    assert sorted(p.player_id for p in again) == sorted(p.player_id for p in players)

    # A seat that never read is left alone rather than guessed at.
    blank = [_hand("h3", "sess-C", [Seat(seat=2, name_raw=None)])]
    assert link(blank) == [] and blank[0].seats[0].player_id is None
    print("registry seam            ok (optional, deterministic, no guessing)")


def main():
    test_character_vote()
    test_threshold_separates()
    test_same_table_never_merges()
    test_hero_merges_without_name_matching()
    test_seam_is_optional()
    print("\nall registry checks passed")


if __name__ == "__main__":
    main()


def test_clusters_that_refuse_to_merge_get_different_ids():
    """Two seats at one table session are different people, and must stay
    different people all the way into the database.

    The id was built from the minimum session and the minimum seat taken
    SEPARATELY, so two clusters could collide on it and be merged again by the
    players primary key -- undoing the very rule that kept them apart.
    """
    from railbird.registry import Observation, resolve

    obs = [
        Observation("s-27", "h1", 8, ["G Stepanyan"]),
        Observation("s-01", "h2", 5, ["G Stepanyan"]),
        Observation("s-27", "h1", 5, ["G Stepanyan"]),
    ]
    players = resolve(obs)
    assert len(players) == 2, [(p.name, p.player_id) for p in players]
    assert len({p.player_id for p in players}) == 2, [p.player_id for p in players]


def test_one_stray_seat_does_not_split_an_identity():
    """A seat number comes from geometry, and one bad frame renumbers a whole
    table (frame._off_ring). A single hand at an odd seat must not veto a merge.

    Taken from the corpus: TundraMark held seat 1 at Purple 06 across three
    sessions, and ONE hand in one of those sessions read as seat 0. Greedy
    clustering decides the conflict the moment it meets it, when both sides are
    a single hand and nothing distinguishes them -- so it split 30 consistent
    hands off from 12. The reconcile pass revisits that with the counts in.
    """
    obs = ([Observation("sess-A", f"h{i}", 1, ["TundraMark"]) for i in range(12)]
           + [Observation("sess-A", "hx", 0, ["TundraMark"])]
           + [Observation("sess-B", f"g{i}", 1, ["TundraMark"]) for i in range(18)])
    players = resolve(obs)
    assert len(players) == 1, [(p.name, len(p.hand_ids)) for p in players]
    assert len(players[0].hand_ids) == 31

    # But a seat backed by real evidence still argues two people, and two
    # seats filled in ONE hand always do.
    both = ([Observation("sess-A", f"h{i}", 1, ["TundraMark"]) for i in range(12)]
            + [Observation("sess-A", f"h{i}", 6, ["TundraMark"]) for i in range(12)])
    assert len(resolve(both)) == 2
    print("stray seat               ok (merged; real second seat still splits)")


def test_consensus_is_computed_once_per_observation():
    """[REGISTRY SEAM.] The vote is cached, and that is load-bearing.

    `consensus` was a plain property, so every comparison in clustering re-ran
    the whole character-wise vote -- a Counter and a most_common() per
    character. Profiled on 110 hands: vote() ran 3.7 million times, 124 of 128
    seconds, 97% of resolution. Resolution runs corpus-wide on EVERY ingest,
    so it grew with the corpus and stopped finishing: a 573-hand corpus was
    still going after 15 minutes at 100% CPU.

    Counting calls rather than timing, because a wall-clock assertion would be
    flaky on a loaded machine and would not say what actually went wrong.
    """
    import railbird.registry as R

    calls = []
    real_vote = R.vote
    R.vote = lambda reads: (calls.append(tuple(reads)), real_vote(reads))[1]
    try:
        obs = [
            R.Observation(table_session_id=f"s{i // 4}", hand_id=f"h{i}",
                          seat=i % 4, reads=["Fish_Slayer88", "Fish_S1ayer88"])
            for i in range(24)
        ]
        before = len(calls)
        players = R.resolve(obs)
        votes_during_resolve = len(calls) - before
    finally:
        R.vote = real_vote

    assert players, "nothing resolved"
    # One vote per observation to build its consensus, plus one per resulting
    # player for the display name. Anything near |observations|^2 means the
    # property is recomputing inside the clustering loops again.
    assert votes_during_resolve <= len(obs) + len(players), (
        f"vote() ran {votes_during_resolve} times for {len(obs)} observations "
        f"and {len(players)} players -- consensus is not being cached")
    # And the cache must not go stale within one observation's lifetime.
    o = obs[0]
    assert o.consensus == o.consensus == real_vote(o.reads)
    print("consensus caching        ok (one vote per observation)")


def test_reconcile_merges_the_same_clusters_as_the_naive_pass():
    """[REGISTRY SEAM.] The fast second pass must decide what the slow one did.

    `_reconcile` revisits every pair of groups and merges the first compatible
    one it finds, then starts the scan again -- and the restart is what cost
    the corpus. Measured on 10 recordings: 650 groups and 181 merges came to
    10.1 million compatibility judgements, 92% of the whole resolution, and
    the growth is worse than quadratic because the merges MULTIPLY the
    quadratic scan rather than adding to it. At the fifty-plus recordings the
    corpus is headed for, one pass would not finish in a working day.

    The fix remembers which pairs have already been refused, and mints a new
    token for a group whenever it changes so none of its old verdicts carry
    over. That is bookkeeping and must not be a different answer, so this
    pins it against the implementation it replaced, written out in full
    below: same merges, same order, same clusters.
    """
    import railbird.registry as R

    def naive(groups, threshold, decisions=None):
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if R._compatible(groups[i], groups[j], threshold):
                        groups[i] = groups[i] + groups[j]
                        del groups[j]
                        merged = True
                        break
                if merged:
                    break
        return groups

    # Names that chain: each reads close enough to its neighbour to merge, so
    # the pass has to make several merges and re-judge the survivors. Mixed in
    # with seat conflicts, which is the case the second pass exists for.
    obs = []
    for i in range(14):
        for variant in ("Fish_Slayer88", "Fish_S1ayer88", "Fish_Slay3r88"):
            obs.append(R.Observation(table_session_id=f"s{i // 3}",
                                     hand_id=f"h{i}", seat=i % 5,
                                     reads=[variant]))
    for i in range(8):
        obs.append(R.Observation(table_session_id=f"s{i // 3}",
                                 hand_id=f"h{i}", seat=(i % 5) + 5,
                                 reads=["Zayveapoker_777"]))

    def clusters(players):
        return sorted((p.name, tuple(sorted(p.hand_ids)), p.player_id)
                      for p in players)

    fast = clusters(R.resolve(obs))
    real = R._reconcile
    R._reconcile = naive
    try:
        slow = clusters(R.resolve(obs))
    finally:
        R._reconcile = real

    assert fast == slow, (
        "the fast reconcile clustered differently from the naive one\n"
        f"fast: {fast}\nslow: {slow}")
    assert fast, "nothing resolved, so this pins nothing"

    # And the saving itself, counted rather than timed: a wall clock would be
    # flaky on a loaded machine and would not say what went wrong.
    calls = []
    real_pair = R._compatible_facts
    R._compatible_facts = lambda a, b, t: (calls.append(1),
                                           real_pair(a, b, t))[1]
    try:
        R.resolve(obs)
    finally:
        R._compatible_facts = real_pair
    groups = len(obs)            # the greedy pass's worst case
    assert len(calls) <= groups * groups, (
        f"{len(calls)} compatibility calls -- the scan is being restarted "
        "from nothing after every merge again")
    print("reconcile bookkeeping    ok (same clusters, no restart)")


def test_resolution_indexes_do_not_change_a_single_cluster():
    """The scaling work in `resolve` and `_reconcile` is bookkeeping only.

    Identity is resolved over the WHOLE corpus on every ingest, so resolution
    cost grows with the number of recordings and was measured at 33s on a
    synthetic 50-recording corpus (6,000 hands, 42,000 observations) against
    1s at 8 recordings. Three indexes now carry it: an O(1) same-session seat
    veto, one score per (name, group) pair rather than per hand, and a
    remembered "not the same person" verdict for a pair of groups neither side
    of which has changed.

    All three are caches, so the answer must be bit-identical to the obvious
    implementation. `test_reconcile_merges_the_same_clusters_as_the_naive_pass`
    pins the second pass; this one pins the GREEDY pass with it, because the
    score cache and the seat veto live there and a swapped-out `_reconcile`
    does not exercise either. This pins it against a reference written from the rules
    rather than from the optimised code: greedy single pass, best scoring
    group above the threshold, never merging two seats of one session, then
    repeat `_compatible` merges until nothing moves.
    """
    import railbird.registry as R

    def reference(observations, threshold=MERGE_THRESHOLD):
        groups, hero = [], []
        for obs in observations:
            if obs.is_hero:
                hero.append(obs)
                continue
            best, best_score = None, threshold
            for group in groups:
                if any(o.table_session_id == obs.table_session_id
                       and o.seat != obs.seat for o in group):
                    continue
                score = max(R.similarity(obs.consensus, o.consensus)
                            for o in group)
                if score >= best_score:
                    best, best_score = group, score
            if best is None:
                groups.append([obs])
            else:
                best.append(obs)
        if hero:
            groups.insert(0, hero)
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    if R._compatible(groups[i], groups[j], threshold):
                        groups[i] = groups[i] + groups[j]
                        del groups[j]
                        merged = True
                        break
                if merged:
                    break
        return [sorted((o.hand_id, o.seat) for o in g) for g in groups]

    # A seeded pseudo-corpus, because the paths the indexes have to get
    # right are the awkward ones: a group acquiring a new spelling AFTER
    # something was scored against it, two seats of one session reading
    # alike, and a name that only reaches its cluster through a third
    # spelling. Hand-written fixtures do not reliably contain any of them.
    rng = random.Random(20261212)
    confusions = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5",
                  "8": "B", "B": "8", "i": "1", "o": "0"}

    def misread(name):
        """Damage a name the way the OCR does: a confusion pair, not noise."""
        chars = list(name)
        for i, c in enumerate(chars):
            if rng.random() < 0.12:
                chars[i] = confusions.get(c, c)
        return "".join(chars)

    people = [f"{a}{b}_{n}" for a, b, n in
              [("Fish", "Slayer", 88), ("Lucky", "Joker", 2475),
               ("night", "Opia", 11), ("Stepan", "yan", 7),
               ("Jay", "Bird", 321), ("Lady", "Luck", 1103),
               ("Rail", "Bird", 42), ("Tilt", "Monkey", 909)]]
    obs = []
    for s_i in range(4):
        cast = rng.sample(people, 5)
        # The OCR error is systematic per seat, so a seat-session has a few
        # spellings rather than one per hand.
        spellings = {seat: [misread(who) for _ in range(3)]
                     for seat, who in enumerate(cast, start=1)}
        for hand in range(12):
            for seat in spellings:
                obs.append(Observation(
                    table_session_id=f"sess{s_i}", hand_id=f"s{s_i}h{hand}",
                    seat=seat, reads=[rng.choice(spellings[seat])]))
        obs.append(Observation(table_session_id=f"sess{s_i}",
                               hand_id=f"s{s_i}h99", seat=8,
                               reads=[misread(cast[0])]))
    obs += [Observation(table_session_id="sess0", hand_id=f"s0h{i}", seat=7,
                        reads=[HERO_READS[i % len(HERO_READS)]], is_hero=True)
            for i in range(8)]

    want = sorted(reference(list(obs)))
    got = sorted(sorted((o.hand_id, o.seat) for o in p.observations)
                 for p in resolve(list(obs)))
    assert got == want, (
        f"{len(got)} clusters against the reference's {len(want)}")
    assert len(got) >= 8, got
    print("resolution indexes       ok (%d observations, %d clusters, "
          "identical to the reference)" % (len(obs), len(got)))


def test_reconcile_leaves_no_two_groups_that_could_still_merge():
    """`_reconcile` ends at a FIXED POINT, and that is the whole contract.

    It used to send its double loop back to the beginning after every merge,
    which cost hours on the corpus -- 4,169 groups and resolution unfinished
    after two and a half hours. Now only the group that CHANGED is re-tested,
    which is the same set of judgements with the corpus-sized walk taken out.
    What has to survive that is the ending: no two groups left may still be
    compatible, however long the chain of merges needed to get there.
    """
    from railbird.registry import _compatible, _reconcile

    # A chain: no two of these can merge until the middle links join up, so a
    # pass that stopped after one look at each pair would leave them apart.
    groups = [[Observation(f"sess-{i}", f"h{i}", i % 9, ["Wifecoach"])]
              for i in range(6)]
    # ...and a crowd that must NOT all collapse: two seats of one hand are two
    # people, whatever the name reads as.
    groups += [[Observation("sess-X", "hX", 1, ["Bannalia"])],
               [Observation("sess-X", "hX", 6, ["Bannalia"])],
               [Observation("sess-Y", "hY", 2, ["Sassassas"])]]

    out = _reconcile([list(g) for g in groups], MERGE_THRESHOLD)
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            assert not _compatible(a, b, MERGE_THRESHOLD), (a, b)
    assert sum(len(g) for g in out) == sum(len(g) for g in groups)
    # The six links became one player; the pair sharing a hand stayed two.
    assert sorted(len(g) for g in out) == [1, 1, 1, 6], \
        [[o.consensus for o in g] for g in out]


def test_the_cheap_name_bounds_never_drop_a_real_match():
    """`_at_least` short-circuits on two upper bounds -- the shorter string's
    length and the characters the pair share as multisets. Both bound
    `SequenceMatcher.ratio()` from above, so neither may ever refuse a pair
    the exact ratio would have accepted. Checked against the exact answer over
    every pair of reads taken from the corpus.
    """
    from railbird.registry import _at_least

    reads = HERO_READS + [
        "aQp-thevagos", "2Qp-thevagos", "alp-thevagos", "aQp-thevag",
        "Fish_Slayer88", "Fish_S1ayer88", "DuzyAleWariat", "Mathew Lewis",
        "TundraMark", "waszkiw", "Wifecoach", "Bannalia", "Sassassas",
        "nncc", "ic", "87", "", "Qp-t", "G Stepanyan", "ConkeyDong",
    ]
    for a in reads:
        for b in reads:
            exact = similarity(a, b)
            for threshold in (0.3, MERGE_THRESHOLD, 0.75, 0.9, 1.0):
                assert _at_least(a.casefold(), b.casefold(), threshold) == \
                    (exact >= threshold), (a, b, threshold, exact)


def test_the_bounded_best_score_agrees_with_a_plain_max():
    import railbird.registry as R
    """`best_similarity` skips pairs two exact upper bounds rule out, so it
    must either return the same number as taking a max over every pair, or a
    number that is also under the threshold -- which every caller compares
    against and so cannot act on."""
    random.seed(7)
    alpha = "abcdefgh_0123XYZ"
    names = ["".join(random.choice(alpha) for _ in range(random.randint(4, 14)))
             for _ in range(120)]
    t = R.MERGE_THRESHOLD
    for _ in range(300):
        one = random.choice(names)
        against = random.sample(names, random.randint(1, 6))
        fast = R.best_similarity(one, against, t)
        slow = max(R.similarity(one, g) for g in against)
        assert fast == slow or (fast < t and slow < t), (one, against)


def test_the_name_index_agrees_with_the_bound_it_replaces():
    """`_NameIndex.candidates` is `_upper_bound`, computed all at once.

    The greedy pass no longer walks the groups, so the array is the only
    thing deciding which names are worth a `_ratio` call. It has to keep
    exactly the names the one-at-a-time bound would have kept: a name it
    drops is never compared, and a player split in two is not an error
    anything downstream can see.
    """
    import random

    from railbird.registry import _NameIndex, _fold, _upper_bound

    rnd = random.Random(11)
    alphabet = "abcdefgHIJK01_ Ä"
    names = ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 14)))
             for _ in range(400)]
    index = _NameIndex()
    for i, n in enumerate(names):
        index.add(_fold(n), i)
    for threshold in (0.0, 0.63, 0.9):
        for query in names[:40] + ["", "zzzz", "abc"]:
            folded = _fold(query)
            want = [i for i, n in enumerate(names)
                    if _upper_bound(folded, _fold(n), 0.0) > threshold]
            assert index.candidates(folded, 0, threshold) == want


def test_the_name_index_only_looks_at_names_added_since():
    """A string asked twice rescans nothing it has already scanned."""
    from railbird.registry import _NameIndex, _fold

    index = _NameIndex()
    for i, n in enumerate(["alice", "alicia", "bob"]):
        index.add(_fold(n), i)
    assert index.candidates("alice", 0, 0.63) == [0, 1]
    assert index.candidates("alice", 2, 0.63) == []
    index.add(_fold("alicee"), 3)
    assert index.candidates("alice", 3, 0.63) == [3]
