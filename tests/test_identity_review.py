"""Manual identity verdicts: what they overrule, and what they cannot.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.]

Identity is the one subsystem with no ground truth to check against, so the
person gets the last word on a pair of names. These pin down which way that
word travels and where it stops.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import identity
from railbird.db.load import (connect, load_hands, load_players,
                              purge_orphan_players)
from railbird.model import Hand, Seat, TableId
from railbird.registry import Decisions, link, observe, resolve

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(hid, session, seats, *, video="vid_a", t0=0):
    return Hand(hand_id=hid, video_id=video, table_session_id=session,
                table=TABLE, frame_start=t0, frame_end=t0 + 9,
                t_start_ms=t0 * 1000, t_end_ms=(t0 + 9) * 1000,
                validity="ok", hero_seat=1, max_seats=9, seats=seats)


def _seat(n, name, *, hero=False):
    return Seat(seat=n, name_raw=name, name_confidence=0.9, stack=100.0,
                stack_confidence=1.0, is_hero=hero, dealt_in=True,
                has_cards=True)


def _named(players):
    return {p.name: sorted(p.hand_ids) for p in players}


# ---------------------------------------------------------------- apart

def _two_alike_names():
    """Two names the clustering merges on sight, at different tables."""
    return [
        _hand(f"a{i}", "sess_a", [_seat(1, "Zayveapoker_777", hero=True),
                                  _seat(3, "RiverRat_9")], t0=i * 30)
        for i in range(3)
    ] + [
        _hand(f"b{i}", "sess_b", [_seat(1, "Zayveapoker_777", hero=True),
                                  _seat(4, "RiverRat_8")], t0=300 + i * 30)
        for i in range(3)
    ]


def test_two_names_the_clustering_merges_are_merged():
    """The baseline the verdict is overruling."""
    names = _named(link(_two_alike_names()))
    assert len(names) == 2, names       # the hero, and one opponent


def test_a_not_same_verdict_splits_them():
    hands = _two_alike_names()
    d = Decisions([("RiverRat_9", "RiverRat_8", 0)])
    players = resolve(observe(hands), decisions=d)
    names = _named(players)
    assert len(names) == 3, names
    assert {"RiverRat_9", "RiverRat_8"} <= set(names)


def test_the_verdict_is_read_whichever_way_round_it_is_stored():
    hands = _two_alike_names()
    d = Decisions([("RiverRat_8", "RiverRat_9", 0)])
    assert len(_named(resolve(observe(hands), decisions=d))) == 3


def test_an_unrelated_verdict_changes_nothing():
    hands = _two_alike_names()
    d = Decisions([("nit_4_life", "donk_bot", 0)])
    assert _named(resolve(observe(hands), decisions=d)) == _named(link(hands))


# -------------------------------------------------------------- together

def _two_unlike_names():
    """A rename: no edit distance joins these, and they are one person."""
    return [
        _hand(f"a{i}", "sess_a", [_seat(1, "Zayveapoker_777", hero=True),
                                  _seat(3, "donk_bot")], t0=i * 30)
        for i in range(3)
    ] + [
        _hand(f"b{i}", "sess_b", [_seat(1, "Zayveapoker_777", hero=True),
                                  _seat(4, "TightIsRight")], t0=300 + i * 30)
        for i in range(3)
    ]


def test_two_names_nothing_joins_stay_apart():
    assert len(_named(link(_two_unlike_names()))) == 3


def test_a_same_verdict_joins_them_and_carries_every_hand():
    hands = _two_unlike_names()
    d = Decisions([("donk_bot", "TightIsRight", 1)])
    players = resolve(observe(hands), decisions=d)
    assert len(players) == 2, _named(players)
    joined = [p for p in players if not p.is_hero][0]
    assert sorted(joined.hand_ids) == ["a0", "a1", "a2", "b0", "b1", "b2"]


def test_a_same_verdict_cannot_seat_one_player_twice_in_one_hand():
    """The one thing a person may not overrule: both chairs were occupied."""
    hands = [_hand(f"a{i}", "sess_a", [_seat(1, "Zayveapoker_777", hero=True),
                                       _seat(3, "donk_bot"),
                                       _seat(5, "TightIsRight")], t0=i * 30)
             for i in range(3)]
    d = Decisions([("donk_bot", "TightIsRight", 1)])
    players = resolve(observe(hands), decisions=d)
    assert len(players) == 3, _named(players)


# ------------------------------------------------------------------ store

@pytest.fixture()
def conn(tmp_path):
    c = connect(str(tmp_path / "db.sqlite"))
    yield c
    c.close()


def test_a_verdict_is_stored_once_whichever_order_it_is_given(conn):
    identity.record(conn, "RiverRat_9", "RiverRat_8", same=False)
    identity.record(conn, "RiverRat_8", "RiverRat_9", same=True)
    rows = identity.rows(conn)
    assert len(rows) == 1
    assert rows[0]["same"] == 1
    assert rows[0]["source"] == "manual"


def test_a_stored_verdict_reaches_resolution(conn):
    identity.record(conn, "RiverRat_9", "RiverRat_8", same=False)
    players = resolve(observe(_two_alike_names()),
                      decisions=identity.decisions(conn))
    assert len(players) == 3


def test_forgetting_a_verdict_puts_the_pair_back(conn):
    identity.record(conn, "RiverRat_9", "RiverRat_8", same=False)
    assert identity.forget(conn, "RiverRat_8", "RiverRat_9") == 1
    assert identity.rows(conn) == []
    assert len(resolve(observe(_two_alike_names()),
                       decisions=identity.decisions(conn))) == 2


def test_a_verdict_needs_two_different_names(conn):
    with pytest.raises(ValueError):
        identity.record(conn, "RiverRat_9", "RiverRat_9", same=True)


def test_a_player_holding_two_seats_in_one_session_is_suspect(conn):
    """The only identity fault the records prove by themselves."""
    hands = [_hand("a0", "sess_a", [_seat(1, "Zayveapoker_777", hero=True),
                                    _seat(3, "RiverRat_9")]),
             _hand("a1", "sess_a", [_seat(1, "Zayveapoker_777", hero=True),
                                    _seat(4, "RiverRat_9")], t0=30)]
    players = link(hands)
    load_hands(conn, hands)
    load_players(conn, players)
    purge_orphan_players(conn)

    suspect = identity.suspect_merges(conn)
    assert [s["display_name"] for s in suspect] == ["RiverRat_9"]
    assert suspect[0]["n_seats"] == 2
    assert suspect[0]["table_name"] == "Purple 08"
