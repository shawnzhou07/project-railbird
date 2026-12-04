"""Build the SQLite query layer by replaying the JSONL.

The database is derived and disposable: rebuild() drops and recreates
everything EXCEPT the user-authored tables, which are preserved across
rebuilds because they cannot be regenerated from any parse.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..export import read_hands
from ..model import Hand

SCHEMA = Path(__file__).with_name("schema.sql")

# Rebuilt from JSONL. Anything not listed here is user data and is kept.
DERIVED_TABLES = [
    "evidence", "occlusions", "actions", "hand_players",
    "player_observations", "hands", "table_sessions", "videos",
]


def connect(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text())
    return conn


def rebuild(conn: sqlite3.Connection) -> None:
    """Clear derived data, keeping identity_decisions, notes, players and
    aliases -- those are user-authored or user-confirmed."""
    conn.execute("PRAGMA foreign_keys = OFF")
    for table in DERIVED_TABLES:
        conn.execute(f"DELETE FROM {table}")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.commit()


def load_jsonl(conn: sqlite3.Connection, path: str | Path, video_id: str | None = None) -> int:
    """Load one JSONL artifact. Returns the number of hands loaded."""
    return load_hands(conn, read_hands(path))


def load_hands(conn: sqlite3.Connection, hands) -> int:
    """Load hand records. Returns the number loaded.

    Takes the records rather than a path so a caller can re-run identity
    resolution over the artifact and load the result, which CLAUDE.md calls a
    separate, re-runnable step. Loading straight from the file instead would
    pin the database to whichever resolution happened to be in force when the
    artifact was written.
    """
    n = 0
    seen_sessions: set[str] = set()
    seen_videos: set[str] = set()
    # One transaction: a load that fails halfway must leave nothing behind
    # rather than a partial video that reads as a short session.
    try:
        for hand in hands:
            _load_hand(conn, hand, seen_videos, seen_sessions)
            n += 1
    except Exception:
        conn.rollback()
        raise
    conn.commit()
    return n


def load_video(conn: sqlite3.Connection, info, *, status: str,
               progress: float, parser_version: str | None = None,
               path: str | None = None) -> None:
    """Record what was parsed onto the `videos` row.

    The JSONL carries a video_id and nothing else about the source, so loading
    an artifact leaves the row bare -- which is how a CLI-built database came
    to show a video as "None x None, 0s". CLAUDE.md asks for the hash,
    resolution, fps and duration to be stored because source videos are
    discarded after parsing: once the file is gone this row is the only thing a
    parse can be attributed to.

    Upserts rather than INSERT OR REPLACE so that re-loading keeps created_at.
    """
    conn.execute(
        """INSERT INTO videos (video_id, path, sha256, width, height, fps,
                               duration_s, status, progress, error,
                               parser_version)
           VALUES (?,?,?,?,?,?,?,?,?,NULL,?)
           ON CONFLICT(video_id) DO UPDATE SET
               path = excluded.path, sha256 = excluded.sha256,
               width = excluded.width, height = excluded.height,
               fps = excluded.fps, duration_s = excluded.duration_s,
               status = excluded.status, progress = excluded.progress,
               error = NULL, parser_version = excluded.parser_version""",
        (info.video_id, path or info.path, info.sha256, info.width,
         info.height, info.fps, info.duration, status, progress,
         parser_version),
    )
    conn.commit()


def load_players(conn: sqlite3.Connection, players, video_id: str) -> int:
    """Write the auto-resolved identities for ONE video.

    Only ever writes `source = 'consensus'` rows. A manual alias or a verdict
    in identity_decisions is user data and is never overwritten here -- it
    survives every rebuild, or a re-parse would re-ask questions the user has
    already answered.

    Scoped to `video_id`, and that scope is the whole point. This clears stale
    consensus rows before rewriting them, and the clear used to be global while
    the function is called once per video -- so loading a second recording
    deleted the first one's aliases outright. Identities resolve within a video
    in v1 (across videos is v2), so each recording owns its own rows.
    """
    conn.execute(
        "DELETE FROM player_aliases WHERE source = 'consensus' AND video_id = ?",
        (video_id,))
    n = 0
    for p in players:
        conn.execute(
            "INSERT OR REPLACE INTO players (player_id, display_name) VALUES (?, ?)",
            (p.player_id, p.name),
        )
        for name, _count in p.variants:
            taken = conn.execute(
                "SELECT source FROM player_aliases WHERE video_id = ? AND name = ?",
                (video_id, name)).fetchone()
            if taken and taken["source"] != "consensus":
                continue        # a person decided this one; leave it alone
            conn.execute(
                """INSERT OR REPLACE INTO player_aliases
                   (video_id, name, player_id, source, confidence)
                   VALUES (?,?,?,'consensus',?)""",
                (video_id, name, p.player_id, p.confidence),
            )
        n += 1
    conn.commit()
    return n


def _load_hand(conn, hand: Hand, seen_videos: set[str], seen_sessions: set[str]) -> None:
    if hand.video_id not in seen_videos:
        conn.execute(
            "INSERT OR IGNORE INTO videos (video_id, parser_version, status) VALUES (?, ?, 'done')",
            (hand.video_id, hand.parser_version),
        )
        seen_videos.add(hand.video_id)

    if hand.table_session_id not in seen_sessions:
        t = hand.table
        conn.execute(
            """INSERT OR IGNORE INTO table_sessions
               (table_session_id, video_id, game, pool, table_no, sb, bb, ante,
                max_seats, frame_start, frame_end)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (hand.table_session_id, hand.video_id, t.game, t.pool, t.table_no,
             t.sb, t.bb, t.ante, hand.max_seats, hand.frame_start, hand.frame_end),
        )
        seen_sessions.add(hand.table_session_id)
    else:
        # A session spans its hands; widen as later hands arrive.
        conn.execute(
            "UPDATE table_sessions SET frame_end = MAX(frame_end, ?) WHERE table_session_id = ?",
            (hand.frame_end, hand.table_session_id),
        )

    conn.execute(
        """INSERT OR REPLACE INTO hands
           (hand_id, video_id, table_session_id, frame_start, frame_end,
            validity, confidence, hero_seat, button_seat, board, pot)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (hand.hand_id, hand.video_id, hand.table_session_id, hand.frame_start,
         hand.frame_end, hand.validity, hand.confidence, hand.hero_seat,
         hand.button_seat, " ".join(hand.board) if hand.board else None, hand.pot),
    )

    for s in hand.seats:
        if s.player_id:
            # The JSONL is the source of truth, and it carries player_id but
            # not the resolved display name -- that belongs to the player, not
            # the seat. A bare row keeps the foreign key satisfied so the
            # database is loadable from the artifact ALONE; load_players fills
            # in the name afterwards, in whichever order they are called.
            conn.execute(
                "INSERT OR IGNORE INTO players (player_id) VALUES (?)",
                (s.player_id,))
        conn.execute(
            """INSERT OR REPLACE INTO hand_players
               (hand_id, seat, player_id, stack, stack_confidence, hole_cards,
                is_hero, dealt_in, has_cards, is_dealer)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (hand.hand_id, s.seat, s.player_id, s.stack, s.stack_confidence,
             " ".join(s.hole_cards) if s.hole_cards else None,
             int(s.is_hero),
             None if s.dealt_in is None else int(s.dealt_in),
             int(s.has_cards), int(s.is_dealer)),
        )
        # Raw OCR goes to its own table, uncleaned. Stats never join on it.
        if s.name_raw is not None:
            conn.execute(
                """INSERT OR REPLACE INTO player_observations
                   (hand_id, seat, name_raw, name_confidence) VALUES (?,?,?,?)""",
                (hand.hand_id, s.seat, s.name_raw, s.name_confidence),
            )

    for a in hand.actions:
        conn.execute(
            """INSERT OR REPLACE INTO actions
               (hand_id, street, seq, seat, kind, amount, frame, t_ms,
                t_uncertainty_ms, confidence) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (hand.hand_id, a.street, a.seq, a.seat, a.kind, a.amount, a.frame,
             a.t_ms, a.t_uncertainty_ms, a.confidence),
        )

    for o in hand.occlusions:
        conn.execute(
            """INSERT INTO occlusions (hand_id, frame_start, frame_end, region, cause, cost)
               VALUES (?,?,?,?,?,?)""",
            (hand.hand_id, o.frame_start, o.frame_end, o.region, o.cause, o.cost),
        )

    for e in hand.evidence:
        conn.execute(
            "INSERT INTO evidence (hand_id, path, frame, region, field) VALUES (?,?,?,?,?)",
            (hand.hand_id, e.path, e.frame, e.region, e.field),
        )
