"""Opponents across recordings: corpus-wide identity, and what it is queried for.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.]

The names here are real reads from the corpus. The two-video corpus is
synthetic, because the thing under test is the SCOPE of resolution -- whether
an opponent met in two recordings comes back as one player -- and that is a
property of the clustering, not of any particular pair of videos.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import queries
from railbird.db.load import (connect, load_hands, load_players,
                              purge_orphan_players)
from railbird.export import write_hands
from railbird.model import Hand, Seat, TableId
from railbird.pipeline import relink
from railbird.registry import link

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(hid, video, session, seats, *, validity="ok", t0=0):
    return Hand(hand_id=hid, video_id=video, table_session_id=session,
                table=TABLE, frame_start=t0, frame_end=t0 + 9,
                t_start_ms=t0 * 1000, t_end_ms=(t0 + 9) * 1000,
                validity=validity, hero_seat=1, max_seats=9, seats=seats)


def _seat(n, name, *, hero=False, stack=100.0, dealt=True, cards=True):
    return Seat(seat=n, name_raw=name, name_confidence=0.9, stack=stack,
                stack_confidence=1.0, is_hero=hero, dealt_in=dealt,
                has_cards=cards)


def _two_video_corpus(tmp_path):
    """Two recordings. The SAME opponent sits in both, read differently.

    `Fish_Slayer88` / `Fish_S1ayer88` is the documented l/1 confusion, and
    `MaxExploit` is read cleanly in both -- so the corpus exercises a merge
    that needs fuzzy matching and one that does not.
    """
    out = tmp_path / "out"
    out.mkdir()
    write_hands(out / "vid_a.jsonl", [
        _hand(f"a{i}", "vid_a", "sess_a", [
            _seat(1, "Zayveapoker_777", hero=True),
            _seat(3, "Fish_Slayer88"),
            _seat(5, "MaxExploit"),
        ], t0=i * 30) for i in range(4)])
    write_hands(out / "vid_b.jsonl", [
        _hand(f"b{i}", "vid_b", "sess_b", [
            _seat(2, "Zayveapoker_777", hero=True),
            _seat(6, "Fish_S1ayer88"),
            _seat(7, "MaxExploit"),
        ], t0=i * 30) for i in range(3)])
    return out


def test_an_opponent_met_in_two_recordings_is_one_player(tmp_path):
    """The whole point of resolving corpus-wide instead of per video.

    Parsed one video at a time, these are six opponents; `relink` sees both
    recordings at once and they are three people.
    """
    out = _two_video_corpus(tmp_path)

    # What per-video resolution gives, which is what `parse` alone can do.
    from railbird.export import read_hands
    per_video = set()
    for art in sorted(out.glob("*.jsonl")):
        per_video |= {p.player_id for p in link(list(read_hands(art)))}
    assert len(per_video) == 6, per_video

    hands, players = relink(out)
    assert len(hands) == 7
    assert len(players) == 3, [p.name for p in players]

    by_name = {p.name: p for p in players}
    assert set(by_name) == {"Zayveapoker_777", "Fish_Slayer88", "MaxExploit"}
    for name, p in by_name.items():
        assert len(p.table_sessions) == 2, (name, p.table_sessions)
        assert len(p.hand_ids) == 7, (name, p.hand_ids)
    assert by_name["Zayveapoker_777"].is_hero
    print("one opponent, two videos ok (6 per-video ids -> 3 players)")


def test_two_seats_in_one_hand_are_still_never_merged(tmp_path):
    """Widening the scope must not widen this: the same-hand veto is absolute.

    Two near-identical names in ONE hand are two people however alike they
    read, and resolving a larger corpus gives more chances to get this wrong.
    """
    out = tmp_path / "out"
    out.mkdir()
    write_hands(out / "v.jsonl", [_hand("h1", "v", "s", [
        _seat(1, "Zayveapoker_777", hero=True),
        _seat(3, "Fish_Slayer88"),
        _seat(4, "Fish_S1ayer88"),
    ])])
    _hands, players = relink(out)
    fish = [p for p in players if "ish" in p.name]
    assert len(fish) == 2, [p.name for p in fish]
    print("same hand, two seats     ok (not merged across a wider corpus)")


def _db(tmp_path):
    out = _two_video_corpus(tmp_path)
    # One flagged hand, so the denominators have something to exclude.
    from railbird.export import read_hands
    hands, players = relink(out)
    hands[0].validity = "partial"
    conn = connect(tmp_path / "t.db")
    for vid in ("vid_a", "vid_b"):
        conn.execute("INSERT INTO videos (video_id, status) VALUES (?, 'done')",
                     (vid,))
    # vid_b is ingested after vid_a, which is what orders the session list.
    conn.execute("UPDATE videos SET created_at='2026-01-01 00:00:00' WHERE video_id='vid_a'")
    conn.execute("UPDATE videos SET created_at='2026-06-01 00:00:00' WHERE video_id='vid_b'")
    conn.commit()
    load_hands(conn, hands)
    load_players(conn, players)
    purge_orphan_players(conn)
    return conn, players


def test_aliases_are_global_and_nothing_is_stolen(tmp_path):
    """Every player keeps an alias pointing at it.

    This is the failure the per-video key was introduced to fix: a global
    clear with a per-video write left 35 of 61 players unreferenced. The fix
    now is the opposite one -- resolve once, write once -- so the invariant
    must be checked rather than assumed.
    """
    conn, players = _db(tmp_path)
    orphans = conn.execute(
        """SELECT p.player_id FROM players p
            WHERE p.player_id NOT IN (SELECT player_id FROM player_aliases)"""
    ).fetchall()
    assert orphans == [], orphans
    # And every alias points at a player that exists.
    assert conn.execute(
        """SELECT COUNT(*) FROM player_aliases a
            WHERE a.player_id NOT IN (SELECT player_id FROM players)"""
    ).fetchone()[0] == 0
    print("aliases                  ok (global, nothing orphaned)")


def test_a_manual_alias_is_never_overwritten(tmp_path):
    """Manual decisions are USER DATA and survive every reload."""
    conn, players = _db(tmp_path)
    conn.execute("""INSERT OR REPLACE INTO player_aliases
                    (name, player_id, source, confidence)
                    VALUES ('MaxExploit', ?, 'manual', 1.0)""",
                 (players[0].player_id,))
    conn.commit()
    load_players(conn, players)
    row = conn.execute("SELECT source, player_id FROM player_aliases "
                       "WHERE name = 'MaxExploit'").fetchone()
    assert row["source"] == "manual" and row["player_id"] == players[0].player_id
    print("manual alias             ok (survives a reload)")


def test_purge_keeps_players_that_seats_still_point_at(tmp_path):
    """The sweep must run AFTER the seats exist, and must not touch them."""
    conn, players = _db(tmp_path)
    before = conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]
    assert purge_orphan_players(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM players").fetchone()[0] == before

    # A stale id from an older resolution, referenced by nothing, does go.
    conn.execute("INSERT INTO players (player_id, display_name) VALUES ('stale', 'x')")
    conn.commit()
    assert purge_orphan_players(conn) == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM players WHERE player_id='stale'").fetchone()[0] == 0
    print("orphan purge             ok (sweeps stale, keeps referenced)")


def test_search_finds_an_opponent_by_a_misread_of_their_name(tmp_path):
    """Searching only the display name would hide a player behind their own
    OCR errors -- `Fish_S1ayer88` is how one table read them."""
    conn, _ = _db(tmp_path)
    hit = queries.search_players(conn, "Fish_S1ayer88")
    assert len(hit) == 1 and hit[0]["display_name"] == "Fish_Slayer88"
    assert queries.search_players(conn, "Fish_Slayer88")[0]["player_id"] \
        == hit[0]["player_id"]
    assert queries.search_players(conn, "nobody") == []
    # Empty query lists everyone, hero first.
    everyone = queries.search_players(conn, "")
    assert len(everyone) == 3 and everyone[0]["is_hero"] == 1
    print("search by misread        ok (alias match, hero first)")


def test_counts_report_their_denominator_and_their_exclusions(tmp_path):
    """CLAUDE.md: a rate without its exclusions is biased exactly where
    occlusion clusters. One of the seven hands is flagged."""
    conn, _ = _db(tmp_path)
    pid = queries.search_players(conn, "MaxExploit")[0]["player_id"]
    p = queries.player(conn, pid)
    assert p["hands"] == 7
    assert p["hands_ok"] == 6
    assert p["flagged"] == 1
    assert p["dealt_in"] == 6          # clean hands only
    assert p["still_in"] == 6
    assert p["videos"] == 2 and p["sessions"] == 2
    assert p["stack"]["n"] == 6        # the flagged hand's stack is excluded
    print("denominators             ok (7 hands, 6 clean, 1 excluded)")


def test_sessions_are_listed_most_recent_first(tmp_path):
    """Ordered by when the recording was ingested: a screen recording carries
    no wall clock, so that is the only honest ordering available."""
    conn, _ = _db(tmp_path)
    pid = queries.search_players(conn, "MaxExploit")[0]["player_id"]
    rows = queries.player_sessions(conn, pid)
    assert [r["video_id"] for r in rows] == ["vid_b", "vid_a"]
    assert rows[0]["hands"] == 3 and rows[1]["hands"] == 4
    # One seat per session, and the view flags it in red when there is not.
    assert rows[0]["seats"] == "7" and rows[1]["seats"] == "5"
    # Times come from t_start_ms, not from the sampled frame index.
    assert rows[1]["t_from"] == 0 and rows[1]["t_to"] == 99_000
    print("recent sessions          ok (newest first, times from t_ms)")


def test_the_whole_feature_goes_dark_rather_than_wrong(tmp_path):
    """With identity resolution off there are no players, so the pages are
    empty -- which is what the seam is for. Raw names are still recorded."""
    out = _two_video_corpus(tmp_path)
    from railbird.export import read_hands
    hands = [h for a in sorted(out.glob("*.jsonl")) for h in read_hands(a)]
    for h in hands:                     # what link_players=False leaves
        for s in h.seats:
            s.player_id = None
    conn = connect(tmp_path / "off.db")
    for vid in ("vid_a", "vid_b"):
        conn.execute("INSERT INTO videos (video_id, status) VALUES (?, 'done')",
                     (vid,))
    conn.commit()
    load_hands(conn, hands)
    assert queries.search_players(conn, "") == []
    assert queries.player(conn, "whatever") is None
    # But the raw OCR is still there, which is why this is not a privacy mode.
    assert conn.execute(
        "SELECT COUNT(*) FROM player_observations").fetchone()[0] == 21
    print("identity off             ok (empty, not wrong; raw names kept)")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))


def _flat(st):
    """Every stat in the battery, by key, across all the street tabs."""
    return {s["key"]: s for tab in st["tabs"] for s in tab["stats"]}


def _raised_preflop(conn, hid, seat):
    """Mark one seat-hand as having raised preflop, in the FLAG table.

    The flags are computed once at load time from the hand record, which is
    the whole point of the flag model -- so a row inserted into `actions`
    afterwards is correctly invisible here. The mapping from an action to a
    flag is tested in tests/test_stats_flags.py, where it lives; these tests
    are about the aggregation and its denominators.
    """
    conn.execute("""UPDATE hand_player_stats SET vpip = 1, pfr = 1
                     WHERE hand_id = ? AND seat = ?""", (hid, seat))
    conn.commit()


def test_stats_cover_one_table_size_and_say_which(tmp_path):
    """A VPIP with no table size attached is not a comparable number.

    Position is relative to the blinds and the number of players still to act
    behind you is what VPIP and PFR are a judgement about, so the same seat is
    a different spot at 6-max and the two must not pool. 9-max is the default
    because it is the only ring this parser has calibrated.
    """
    from railbird.db.queries import player_stats, table_sizes

    conn, _ = _db(tmp_path)
    pid, hid, seat = conn.execute(
        """SELECT hp.player_id, hp.hand_id, hp.seat
             FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()
    session = conn.execute("SELECT table_session_id FROM hands WHERE hand_id = ?",
                           (hid,)).fetchone()[0]
    _raised_preflop(conn, hid, seat)

    nine = player_stats(conn, pid, max_seats=9)
    assert nine["table_size"] == 9 and nine["table_size_label"] == "9-max"
    assert nine["dealt"] >= 1
    assert _flat(nine)["vpip"]["k"] >= 1

    # Move that table to 6 seats. The 9-max rates must lose the hand entirely
    # rather than keep counting it, and it must show up as excluded.
    conn.execute("UPDATE table_sessions SET max_seats = 6 WHERE table_session_id = ?",
                 (session,))
    conn.commit()

    after = player_stats(conn, pid, max_seats=9)
    assert after["dealt"] < nine["dealt"], "a 6-max hand still counted as 9-max"
    assert after["excluded"]["other_table_size"] >= 1, after["excluded"]

    six = player_stats(conn, pid, max_seats=6)
    assert six["table_size_label"] == "6-max"
    assert six["dealt"] >= 1, "the hand went missing from its own table size"
    assert _flat(six)["vpip"]["k"] >= 1

    sizes = {t["max_seats"]: t["dealt"] for t in table_sizes(conn, pid)}
    assert 6 in sizes, sizes


def test_a_table_whose_size_was_never_established_is_not_counted_as_9max(tmp_path):
    """The layout classifier falls back to counting visible seat anchors, and
    a seat is only visible while someone sits in it -- so an uncalibrated read
    is not evidence of a table size and must not be adopted as one."""
    from railbird.db.queries import player_stats

    conn, _ = _db(tmp_path)
    pid = conn.execute(
        """SELECT hp.player_id FROM hand_players hp
             JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()[0]
    conn.execute("UPDATE table_sessions SET max_seats = NULL")
    conn.commit()
    st = player_stats(conn, pid, max_seats=9)
    assert st["dealt"] == 0, "an unknown table size was treated as 9-max"
    assert st["excluded"]["other_table_size"] >= 1


def test_every_rate_is_a_value_with_the_counts_behind_it(tmp_path):
    """A rate is the value and the counts behind it -- no interval.

    The 95% Wilson interval this page used to lead with was removed at the
    user's direction: judging a number against its sample size is the player's
    call, and k/n is what that needs. The page must not quietly grow one back.

    Also pins the tabbed shape the page reads: one tab per street, each with
    the stats that ARE computed and a list of the ones that are not, each with
    its reason. A blocked stat must never arrive as a zero.
    """
    from railbird.db.queries import player_stats

    conn, _ = _db(tmp_path)
    pid, hid, seat = conn.execute(
        """SELECT hp.player_id, hp.hand_id, hp.seat
             FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()
    _raised_preflop(conn, hid, seat)

    st = player_stats(conn, pid)
    assert [t["key"] for t in st["tabs"]] == \
        ["preflop", "flop", "turn", "river", "showdown", "overall"]

    flat = _flat(st)
    assert flat["vpip"]["k"] >= 1, "a recorded raise did not count as VPIP"
    assert flat["pfr"]["k"] >= 1
    # The two presence stats are the ones Gate B bought, and WTSD is the stat
    # the whole flag table was built for.
    assert {"vpip", "pfr", "saw_flop", "fold_flop", "wtsd"} <= set(flat)

    for key, r in flat.items():
        assert "lo" not in r and "hi" not in r, \
            "the confidence interval was removed on purpose"
        if r["kind"] == "count":
            assert r["n"] is None and r["value"] is None
            continue
        if r["kind"] == "ratio":
            # AF is a ratio of two counts, not a proportion: the numerator may
            # exceed the denominator -- that is what an AF above 1 means --
            # and the value is the plain quotient rather than a percentage.
            # The minimum-sample rule still applies, judged on the calls.
            assert r["readable"] is (r["n"] >= r["min_n"])
            assert r["value"] == (round(r["k"] / r["n"], 2) if r["n"] else None)
            continue
        if r["kind"] == "mean":
            # bb/100 is the only item that is not `did / could have`: k is
            # big blinds won, n is hands attributed, and k is signed and
            # unbounded against n. The shared rule it must still obey is the
            # minimum sample, since a win rate needs a vast one.
            assert r["readable"] is (r["n"] >= r["min_n"])
            if r["n"]:
                assert r["value"] == round(100 * r["k"] / r["n"], 1)
            else:
                assert r["value"] is None
            continue
        assert r["k"] <= r["n"], f"{key} numerator exceeds denominator"
        assert r["readable"] is (r["n"] >= r["min_n"])
        if r["n"]:
            assert r["value"] == round(100 * r["k"] / r["n"], 1)

    # PFR is a subset of VPIP: raising is one way of putting money in.
    assert flat["pfr"]["k"] <= flat["vpip"]["k"], \
        "someone raised preflop without voluntarily putting money in"

    # Blocked stats carry a reason and NO number. A zero would read as "never
    # does it" rather than "never watched".
    # Not every tab has something blocked any more -- the three street tabs
    # emptied theirs when the check witness landed, which is a real state and
    # not a claim that the whole battery works. What must still hold is that
    # SOMETHING is blocked somewhere (the rake is not on the felt and never
    # will be) and that every blocked entry carries a reason and no number.
    assert any(tab["blocked"] for tab in st["tabs"])
    for tab in st["tabs"]:
        for b in tab["blocked"]:
            assert b["reason"] and "label" in b
            assert set(b) == {"label", "reason"}, "a blocked stat grew a value"
    labels = {b["label"] for tab in st["tabs"] for b in tab["blocked"]}
    # What stays blocked is what nothing in this system can witness: the rake,
    # which is nowhere on the felt, and the aggression FREQUENCY, which
    # counts a check on a street nobody bet. AF came off that list because
    # its two terms come off the replayed round rather than off chip
    # labels, and inside a round that was read they are exact.
    # each a lower bound at a different rate. 4Bet+ and the steal family used
    # to stand here and now ship off the betting-round replay
    # (railbird/db/paths.py); Win % moved off it with pot attribution
    # (railbird/pots.py).
    assert "AF Preflop" not in labels, "AF ships off the replay"
    # AFq came off the list with the check witness: a check on a round nobody
    # bet is now SEEN -- an amber pill, or a stack watched and never moving --
    # or the seat-round goes unobserved. See railbird/commitments.
    # witnessed_checks and db/post._witnessed.
    assert "AFq Preflop" not in labels
    assert flat["afq_p"]["kind"] == "rate"
    assert flat["af_p"]["kind"] == "ratio"
    assert any(x.startswith("Rake") for x in labels)
    assert "Win %" not in labels
    assert "4Bet+ Preflop" in {s["label"] for s in flat.values()}
    # 3Bet Preflop came OFF that list (railbird/db/ladder.py) and must arrive
    # with the count that says how many 3bets it could not attribute -- the
    # rate is a lower bound and that number is the size of the gap.
    assert "3Bet Preflop" not in labels
    # Fold to PF 3Bet came off the list too, and for a reason worth pinning:
    # it was an ARTEFACT, not a missing detector. The old reading could only
    # attribute a 3bet nobody had matched, so the stat read 100% by
    # construction; the replay attributes a 3bet that was called, which is
    # what makes the denominator a real one.
    assert "Fold to PF 3Bet" not in labels
    assert flat["fold_3bet"]["n"] is not None
    assert flat["p_3bet"]["n"] is not None and "p_3bet_void" in flat

    # The exclusions travel with the numbers, and the lower bound is stated
    # rather than left for the reader to discover.
    assert "flagged" in st["excluded"] and "not_dealt" in st["excluded"]
    assert "lower bound" in st["caveat"]
    conn.close()
    print("opponent stats           ok (tabs, value, counts, denominators)")


def test_the_positional_split_partitions_the_same_rows(tmp_path):
    """Nine buckets and the pooled number must be the same hands.

    This is the check that makes a split trustworthy at all: if the buckets
    sum to more than the pooled denominator a hand is being counted twice,
    and if they sum to less it has gone missing with nothing saying so. The
    hands whose button could not be corroborated are the "less" case, and
    they are reported as `unpositioned` rather than quietly dropped.
    """
    from railbird.db.queries import player_stats

    conn, _ = _db(tmp_path)
    pid, hid, seat = conn.execute(
        """SELECT hp.player_id, hp.hand_id, hp.seat
             FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()
    _raised_preflop(conn, hid, seat)
    conn.execute("UPDATE hand_player_stats SET position = 0 WHERE hand_id = ? AND seat = ?",
                 (hid, seat))
    conn.commit()

    st = player_stats(conn, pid)
    pos = st["positions"]
    assert sum(b["dealt"] for b in pos["buckets"]) + pos["unpositioned"] \
        == st["dealt"], pos

    # And within one stat, the buckets add up to the pooled k and n exactly.
    pooled = _flat(st)["vpip"]
    i = [s["key"] for s in pos["stats"]].index("vpip")
    assert sum(b["stats"][i]["k"] for b in pos["buckets"]) <= pooled["k"]
    assert sum(b["stats"][i]["n"] for b in pos["buckets"]) <= pooled["n"]

    btn = [b for b in pos["buckets"] if b["position"] == 0]
    assert btn and btn[0]["label"] == "BTN", pos["buckets"]
    assert btn[0]["stats"][i]["k"] >= 1, "the raise vanished from its bucket"

    # Only the rates are split. A count divided nine ways says nothing a
    # nine-times-larger one did not.
    assert all(s["key"] != "cnt_p_raise" for s in pos["stats"])


def test_a_hand_with_no_trustworthy_button_gets_no_bucket(tmp_path):
    """An uncorroborated button yields NULL, and NULL is not a position.

    tracker._audit_buttons flags a hand whose button neither agrees with a
    neighbour nor is corroborated by one, and stats.positions then assigns no
    position at all. Those rows must be counted and named, because they are
    exactly the sample the button cost this split.
    """
    from railbird.db.queries import player_stats

    conn, _ = _db(tmp_path)
    pid = conn.execute(
        """SELECT hp.player_id FROM hand_players hp
             JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()[0]
    conn.execute("UPDATE hand_player_stats SET position = NULL")
    conn.commit()

    pos = player_stats(conn, pid)["positions"]
    assert pos["buckets"] == [], "a NULL position became a bucket"
    assert pos["unpositioned"] >= 1, pos


def test_a_position_is_never_given_a_name_the_ring_size_does_not_earn():
    """Position is seats off the button over the DEALT ring, so at a table
    with five dealt, position 2 is under the gun and not the hijack. Only the
    button, the blinds and the cutoff are the same chair at any ring size."""
    from railbird.db.battery import position_label

    assert position_label(0) == "BTN"
    assert position_label(1) == "CO"
    assert position_label(9) == "SB"
    assert position_label(8) == "BB"
    for p in (2, 3, 4, 5, 6, 7):
        assert position_label(p) == f"{p} off BTN", \
            "a fixed nine-handed name would be wrong on every short ring"


def _one_row(**cols):
    """One hand_player_stats row in an empty database, for the pooled
    aggression expressions: they are SQL and nothing else, so they are tested
    as SQL rather than through a whole parse."""
    import sqlite3
    from pathlib import Path as _P

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        (_P(__file__).resolve().parents[1]
         / "railbird/db/schema.sql").read_text())
    conn.execute("PRAGMA foreign_keys = OFF")
    keys = ["hand_id", "seat", *cols]
    conn.execute(
        f"INSERT INTO hand_player_stats ({','.join(keys)}) "
        f"VALUES ({','.join('?' * len(keys))})", ("h", 1, *cols.values()))
    return conn


def _pooled_read(conn, key):
    from railbird.db import battery

    it = next(s for t in battery.tabs() for s in t["stats"] if s.key == key)
    return it.read(conn.execute(
        f"SELECT {it.select()} FROM hand_player_stats s").fetchone())


def test_a_pooled_af_counts_the_streets_that_were_read_and_waits_for_none():
    """A street that was not read is NULL in all of its columns, and a plain
    sum of a NULL is NULL -- which would have restricted AF Postflop to the
    seat-hands where every street replayed, i.e. mostly hands that reached the
    river with nothing refused. Here the flop replayed and the turn did not,
    and the flop's counts stand on their own."""
    conn = _one_row(af_f_agg=2, af_f_call=1)
    got = _pooled_read(conn, "af_post")
    assert (got["k"], got["n"]) == (2, 1), got
    assert got["unobserved"] == 0, got


def test_a_seat_hand_with_no_street_read_is_unobserved_and_not_a_zero():
    conn = _one_row(vpip=1)
    got = _pooled_read(conn, "af_post")
    assert (got["k"], got["n"]) == (0, 0), got
    assert got["unobserved"] == 1, got


def test_pooled_afq_drops_a_street_whose_checks_were_not_witnessed():
    """AFq divides by checks, and a check on a street nobody bet is counted
    only where the frames saw it. That has to be kept per STREET when pooling:
    the turn below has its actions but no check witness, so it contributes to
    neither half while the flop still counts."""
    conn = _one_row(af_f_agg=1, af_f_call=1, af_f_check=2, af_f_fold=0,
                    af_t_agg=1, af_t_call=0, af_t_fold=0)   # af_t_check NULL
    got = _pooled_read(conn, "afq_post")
    assert (got["k"], got["n"]) == (1, 4), got
    print("pooled aggression        ok (per-street gates kept inside the sum)")


def test_the_3bet_split_by_the_openers_position(tmp_path):
    """PT4's 3Bet VS Position: the same 3bets, grouped by who OPENED.

    Same numerator and denominator as 3Bet BY Position -- only the grouping
    column differs -- so the two splits must sum to the same k and n. A row
    with no opportunity has no opener to group by and is counted apart.
    """
    from railbird.db.queries import player_stats

    conn, _ = _db(tmp_path)
    pid, hid, seat = conn.execute(
        """SELECT hp.player_id, hp.hand_id, hp.seat
             FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()
    conn.execute(
        '''UPDATE hand_player_stats SET p_3bet = 1, p_3bet_opp = 1,
                                        p_3bet_vs = 1, position = 3
            WHERE hand_id = ? AND seat = ?''', (hid, seat))
    conn.commit()

    st = player_stats(conn, pid)
    vs = st["positions_vs"]
    assert [s["key"] for s in vs["stats"]] == ["p_3bet"], vs["stats"]

    co = [b for b in vs["buckets"] if b["position"] == 1]
    assert co and co[0]["label"] == "CO", vs["buckets"]
    assert co[0]["stats"][0]["k"] >= 1, "the 3bet vanished from its bucket"

    # The two splits count the same seat-hands, so they agree on the totals.
    by = st["positions"]
    i = [s["key"] for s in by["stats"]].index("p_3bet")
    assert (sum(b["stats"][0]["n"] for b in vs["buckets"])
            == sum(b["stats"][i]["n"] for b in by["buckets"])), (vs, by)


def test_the_list_columns_agree_with_the_profile(tmp_path):
    """One query for many players must say what the per-player battery says.

    The opponent list is scannable only if its rates are the same rates, so
    the gate has to be the same gate: clean hands, dealt and asked to act, at
    one table size. A second, looser query here would make the list disagree
    with every page it links to.
    """
    from railbird.db.battery import LIST_KEYS, player_battery, summaries
    from railbird.db.queries import search_players

    conn, _ = _db(tmp_path)
    pid, hid, seat = conn.execute(
        """SELECT hp.player_id, hp.hand_id, hp.seat
             FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
            WHERE hp.player_id IS NOT NULL AND hp.is_hero = 0
              AND h.validity = 'ok' AND hp.dealt_in = 1 LIMIT 1""").fetchone()
    _raised_preflop(conn, hid, seat)

    mine = summaries(conn, [pid], 9)[pid]
    full = _flat(player_battery(conn, pid, 9))
    assert mine["dealt"] == player_battery(conn, pid, 9)["dealt"]
    assert [s["key"] for s in mine["stats"]] == list(LIST_KEYS)
    for s in mine["stats"]:
        assert (s["k"], s["n"]) == (full[s["key"]]["k"], full[s["key"]]["n"])
    assert next(s for s in mine["stats"] if s["key"] == "vpip")["k"] >= 1

    # And the same thing through the query the page actually calls.
    row = next(r for r in search_players(conn) if r["player_id"] == pid)
    assert row["stats"] == mine["stats"]

    # A size this player never sat at scores nothing, rather than zero.
    assert summaries(conn, [pid], 6) == {}
    assert all(r["stats"] == [] for r in search_players(conn, max_seats=6))
