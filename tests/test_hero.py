"""The hero's own battery, keyed on the seat instead of on an identity.

NOT the registry seam, and that is the whole claim under test: these numbers
have to be there with identity resolution switched off, and they have to agree
with the player-keyed battery when it is on. If they ever disagree, one of the
two is reading a different set of seat-hands and the pages stop being
comparable.

The corpus is the synthetic two-video one from test_opponents: what is being
tested is which rows the battery selects, which is a property of the join and
not of any particular footage.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import hero, queries
from railbird.db.load import connect, load_hands, load_players
from railbird.export import read_hands
from railbird.pipeline import relink
from tests.test_opponents import _two_video_corpus


def _flat(st):
    return {s["key"]: s for tab in st["tabs"] for s in tab["stats"]}


def _load(tmp_path, *, link_players=True, name="t.db"):
    """The two-video corpus in a database, with identity on or off.

    `link_players=False` is what the CLI's `--no-link` leaves behind: the
    records are identical except that no seat carries a player_id, so nothing
    reaches `players` and every opponent page goes empty.
    """
    out = _two_video_corpus(tmp_path)
    hands, players = relink(out)
    if not link_players:
        hands = [h for a in sorted(out.glob("*.jsonl")) for h in read_hands(a)]
        for h in hands:
            for s in h.seats:
                s.player_id = None
    # The shared fixture pins `hero_seat=1` on every hand, but the hero sits
    # in seat 2 in vid_b -- it is `is_hero` that moves there. Make the two
    # agree, because a hand whose hero_seat names an empty chair is a parse
    # fault and not the thing these tests are about.
    for h in hands:
        h.hero_seat = next((s.seat for s in h.seats if s.is_hero), None)
    conn = connect(tmp_path / name)
    for vid in ("vid_a", "vid_b"):
        conn.execute("INSERT INTO videos (video_id, status) VALUES (?, 'done')",
                     (vid,))
    conn.execute("UPDATE videos SET created_at='2026-01-01 00:00:00' WHERE video_id='vid_a'")
    conn.execute("UPDATE videos SET created_at='2026-06-01 00:00:00' WHERE video_id='vid_b'")
    conn.commit()
    load_hands(conn, hands)
    if link_players:
        load_players(conn, players)
    return conn


def _raised_preflop(conn, hand_ids_seats):
    for hid, seat in hand_ids_seats:
        conn.execute("""UPDATE hand_player_stats SET vpip = 1, pfr = 1
                         WHERE hand_id = ? AND seat = ?""", (hid, seat))
    conn.commit()


def test_my_stats_are_there_with_identity_resolution_off(tmp_path):
    """The reason this exists. `--no-link` empties every opponent page, and
    the user's own numbers used to go with them -- the hero was reachable only
    at /api/opponents/{player_id}, so the one player whose identity is not a
    guess was behind the one part of the system that guesses."""
    conn = _load(tmp_path, link_players=False)
    assert queries.search_players(conn, "") == [], "identity is not off"

    rep = hero.report(conn)
    assert rep["dealt"] == 7, rep["dealt"]      # 4 hands in vid_a, 3 in vid_b
    assert rep["hands"]["hero_located"] == 7
    assert _flat(rep)["vpip"]["n"] == 7, "no opportunities without a player_id"


def test_the_hero_page_and_the_opponent_page_count_the_same_hands(tmp_path):
    """With identity ON, the two routes to the hero's numbers must agree.

    Same gates, same rows, same rates (db/battery._battery) -- the only
    difference is how the subject is named. A disagreement here means one of
    the pages is quietly selecting a different sample.
    """
    conn = _load(tmp_path)
    pid = conn.execute("""SELECT player_id FROM hand_players
                           WHERE is_hero = 1 AND player_id IS NOT NULL
                           LIMIT 1""").fetchone()[0]
    # Something non-zero in the numerators, or every rate agrees at 0/0.
    _raised_preflop(conn, [("a0", 1), ("b0", 2)])

    mine = hero.report(conn)
    theirs = queries.player_stats(conn, pid)
    assert mine["dealt"] == theirs["dealt"] == 7
    for key, stat in _flat(mine).items():
        assert (stat["k"], stat["n"]) == (_flat(theirs)[key]["k"],
                                          _flat(theirs)[key]["n"]), key
    assert _flat(mine)["pfr"]["k"] == 2


def test_a_hand_whose_hero_seat_was_never_found_is_counted_not_guessed(tmp_path):
    """Exactly one seat can be the hero and the orange detector fires on
    others, so a hand with no majority gets no hero seat at all. Those hands
    leave the rates and are reported, like every other exclusion here."""
    conn = _load(tmp_path)
    conn.execute("UPDATE hands SET hero_seat = NULL WHERE hand_id = 'a0'")
    conn.commit()

    rep = hero.report(conn)
    assert rep["dealt"] == 6, "a hand with no hero seat still scored somebody"
    assert rep["excluded"]["no_hero"] == 1, rep["excluded"]
    assert rep["hands"]["hero_located"] == 6


def test_a_flagged_hand_is_excluded_and_counted(tmp_path):
    conn = _load(tmp_path)
    conn.execute("UPDATE hands SET validity = 'partial' WHERE hand_id = 'a0'")
    conn.commit()

    rep = hero.report(conn)
    assert rep["dealt"] == 6
    assert rep["excluded"]["flagged"] == 1
    assert rep["hands"]["ok"] == 6 and rep["hands"]["total"] == 7


def test_one_session_can_be_asked_about_on_its_own(tmp_path):
    """The hero is the one player whose every hand belongs to the person
    reading the page, so "how did I play in this session" is a question the
    opponent page never gets asked."""
    conn = _load(tmp_path)
    assert hero.report(conn, video_id="vid_a")["dealt"] == 4
    assert hero.report(conn, video_id="vid_b")["dealt"] == 3
    sessions = hero.sessions(conn)
    assert [s["video_id"] for s in sessions] == ["vid_b", "vid_a"]
    assert [s["hero_hands"] for s in sessions] == [3, 4]


def test_a_table_of_another_size_is_set_aside_rather_than_pooled(tmp_path):
    """The same rule the opponent page obeys: position is relative to the
    blinds, so a hand at another ring size is a different spot."""
    conn = _load(tmp_path)
    conn.execute("UPDATE table_sessions SET max_seats = 6 "
                 "WHERE table_session_id = 'sess_a'")
    conn.commit()

    rep = hero.report(conn)
    assert rep["dealt"] == 3
    assert rep["excluded"]["other_table_size"] == 4
    assert {t["max_seats"]: t["dealt"] for t in rep["table_sizes"]} == {9: 3, 6: 4}


def test_the_positional_split_is_keyed_on_the_hero_too(tmp_path):
    """Whatever the battery splits by, it must split the hero's rows and not
    everybody's: the positional buckets have to partition the same 7 rows."""
    conn = _load(tmp_path)
    conn.execute("UPDATE hand_player_stats SET position = 0 "
                 "WHERE hand_id = 'a0' AND seat = 1")
    conn.commit()

    pos = hero.report(conn)["positions"]
    dealt = sum(b["dealt"] for b in pos["buckets"]) + pos["unpositioned"]
    assert dealt == 7, (dealt, pos["buckets"])
    assert [b["label"] for b in pos["buckets"]] == ["BTN"]
    assert pos["buckets"][0]["dealt"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
