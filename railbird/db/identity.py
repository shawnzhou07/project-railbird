"""Manual identity verdicts: the one table in this database nothing derives.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.]

Opponent identity is the only part of railbird built on OCR of 30px text with
no ground truth to check it against, so it gets something the rest of the
system does not: a way for a person to overrule it. A verdict says two NAMES
are, or are not, the same player. Names rather than player ids, because an id
is derived from the cluster it came out of and a new resolution mints a new
one -- a verdict keyed on an id would expire the moment it mattered.

Nothing here is rebuilt from the artifacts, and `rebuild()` must never clear
it. It takes effect at the next resolution pass: `registry.resolve` reads
these through `registry.Decisions`.
"""

from __future__ import annotations

import sqlite3

from ..registry import MERGE_THRESHOLD, Decisions, similarity


def _pair(name_a: str, name_b: str) -> tuple[str, str]:
    """Ordered, so one verdict is stored once rather than once each way."""
    a, b = name_a.strip(), name_b.strip()
    return (a, b) if a <= b else (b, a)


def record(conn: sqlite3.Connection, name_a: str, name_b: str,
           same: bool) -> None:
    """Pin two names together, or apart. Replaces any earlier verdict."""
    a, b = _pair(name_a, name_b)
    if not a or not b or a == b:
        raise ValueError("a verdict needs two different names")
    conn.execute(
        """INSERT INTO identity_decisions (name_a, name_b, same, source)
           VALUES (?,?,?,'manual')
           ON CONFLICT(name_a, name_b) DO UPDATE
             SET same = excluded.same, decided_at = datetime('now')""",
        (a, b, 1 if same else 0))
    conn.commit()


def forget(conn: sqlite3.Connection, name_a: str, name_b: str) -> int:
    """Drop a verdict, putting the pair back under the clustering."""
    a, b = _pair(name_a, name_b)
    cur = conn.execute(
        "DELETE FROM identity_decisions WHERE name_a = ? AND name_b = ?",
        (a, b))
    conn.commit()
    return cur.rowcount


def rows(conn: sqlite3.Connection) -> list[dict]:
    """Every verdict, newest first, for the review page."""
    return [dict(r) for r in conn.execute(
        """SELECT name_a, name_b, same, source, decided_at
             FROM identity_decisions
         ORDER BY decided_at DESC, name_a""")]


def decisions(conn: sqlite3.Connection) -> Decisions:
    """The verdicts as resolution reads them."""
    return Decisions((r["name_a"], r["name_b"], r["same"])
                     for r in conn.execute(
                         "SELECT name_a, name_b, same FROM identity_decisions"))


def suspect_merges(conn: sqlite3.Connection, limit: int = 50) -> list[dict]:
    """Players holding two different seats in one table session.

    Not a heuristic: a seat is fixed for the length of a session, so one
    player sitting in two of them is either a bad merge or a renumbered seat
    ring, and both are wrong. This is the only identity fault the records can
    prove by themselves, which is why the page leads with it.
    """
    out = []
    for r in conn.execute("""
        SELECT hp.player_id                       AS player_id,
               p.display_name                     AS display_name,
               h.table_session_id                 AS table_session_id,
               ts.pool || ' ' || ts.table_no      AS table_name,
               COUNT(DISTINCT hp.seat)            AS n_seats,
               GROUP_CONCAT(DISTINCT hp.seat)     AS seats,
               COUNT(*)                           AS hands
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
          JOIN players p ON p.player_id = hp.player_id
          JOIN table_sessions ts
            ON ts.table_session_id = h.table_session_id
      GROUP BY hp.player_id, h.table_session_id
        HAVING n_seats > 1
      ORDER BY n_seats DESC, hands DESC
         LIMIT ?""", (limit,)):
        row = dict(r)
        row["names"] = [dict(a) for a in conn.execute(
            """SELECT name, source FROM player_aliases
                WHERE player_id = ? ORDER BY name""", (row["player_id"],))]
        out.append(row)
    return out


def alias_names(conn: sqlite3.Connection) -> list[str]:
    """Every name resolution has seen, for the pair form to choose from."""
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT name FROM player_aliases ORDER BY name")]


# A pair this close is already merged by the clustering; a pair this far
# apart is not worth a person's time. What is left is the band the ladder in
# railbird/CLAUDE.md calls manual review.
REVIEW_FLOOR = 0.45


def near_misses(conn: sqlite3.Connection, limit: int = 40,
                players: int = 300) -> list[dict]:
    """Pairs of players whose names nearly matched: candidate SPLITS.

    The clustering refused these, so they are two people unless a person
    says otherwise -- the opposite direction from `suspect_merges`, and the
    other half of "is this one player or two".

    Sorted by hands, not by similarity: resolving the handful of regulars who
    make up most of the volume is the job, and the long tail can stay
    unresolved without hurting anything.
    """
    people = [dict(r) for r in conn.execute("""
        SELECT p.player_id, p.display_name,
               COUNT(DISTINCT hp.hand_id) AS hands
          FROM players p
          JOIN hand_players hp ON hp.player_id = p.player_id
      GROUP BY p.player_id
      ORDER BY hands DESC
         LIMIT ?""", (players,))]
    decided = {(r["name_a"], r["name_b"]) for r in rows(conn)}
    out = []
    for i, a in enumerate(people):
        for b in people[i + 1:]:
            if not a["display_name"] or not b["display_name"]:
                continue
            if _pair(a["display_name"], b["display_name"]) in decided:
                continue
            score = similarity(a["display_name"], b["display_name"])
            if not REVIEW_FLOOR <= score < MERGE_THRESHOLD:
                continue
            out.append({"a": a, "b": b, "similarity": round(score, 3),
                        "hands": a["hands"] + b["hands"]})
    out.sort(key=lambda r: (-r["hands"], -r["similarity"]))
    return out[:limit]
