"""Build the SQLite query layer by replaying the JSONL.

The database is derived and disposable: rebuild() drops and recreates
everything EXCEPT the user-authored tables, which are preserved across
rebuilds because they cannot be regenerated from any parse.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

from ..export import read_hands
from ..model import Hand
from . import potshape
from . import stats as stats_mod

SCHEMA = Path(__file__).with_name("schema.sql")

# Rebuilt from JSONL. Anything not listed here is user data and is kept.
DERIVED_TABLES = [
    "evidence", "occlusions", "actions", "hand_player_stats", "hand_shape",
    "hand_players", "player_observations", "hands", "table_sessions", "videos",
]

# The same list without `videos`. A corpus reload replays every artifact, but
# the videos row holds what only the ingest knew -- source path, sha256,
# status, progress, the error of a failed run -- and no JSONL carries any of
# it. Clearing it would blank the ingest page on the next successful parse.
HAND_TABLES = [t for t in DERIVED_TABLES if t != "videos"]


def connect(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text())
    _drop_drifted_derived(conn)
    conn.executescript(SCHEMA.read_text())      # recreate whatever was dropped
    _ensure_video_columns(conn)
    return conn


def _schema_columns() -> dict[str, set[str]]:
    """Column names schema.sql declares, per table, read from the schema
    itself rather than parsed out of it."""
    probe = sqlite3.connect(":memory:")
    try:
        probe.executescript(SCHEMA.read_text())
        names = [r[0] for r in probe.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        return {n: {r[1] for r in probe.execute(f"PRAGMA table_info({n})")}
                for n in names}
    finally:
        probe.close()


def _drop_drifted_derived(conn: sqlite3.Connection) -> None:
    """Drop derived tables whose columns no longer match the schema.

    `CREATE TABLE IF NOT EXISTS` is silent about a table that already exists
    with the wrong columns, so a database built before a column was added
    keeps the old shape and every INSERT naming the new column fails.

    The videos table is upgraded in place by _ensure_video_columns, because
    it holds ingest bookkeeping no artifact carries. Everything else here is
    replayed from JSONL, so it is DROPPED rather than altered -- CLAUDE.md is
    explicit that a migration to preserve parsed data is the wrong move, and
    dropping is how "rebuild from JSONL instead" is actually carried out.

    User-authored tables -- notes, identity_decisions -- are never touched,
    and neither are players or player_aliases, which `rebuild` deliberately
    keeps. A schema change to any of those is a real migration and has to be
    written as one.
    """
    want = _schema_columns()
    for table in DERIVED_TABLES:
        if table == "videos" or table not in want:
            continue
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if have and have != want[table]:
            conn.execute(f"DROP TABLE {table}")
    conn.commit()


# Ingest bookkeeping that no artifact carries: which file was parsed, how far
# it got, what went wrong. Every other table is rebuilt from JSONL whenever the
# schema moves -- CLAUDE.md is explicit that a migration to preserve parsed
# data is a mistake -- but `videos` cannot be, so a column added here has to
# reach databases that already exist. This is schema convergence, not a data
# migration: it adds empty columns and never rewrites a row.
_VIDEO_COLUMNS = {
    "heartbeat_at": "TEXT",
    "sample_fps": "REAL",
    "run_started_at": "TEXT",
    "phase": "TEXT",
}


def _ensure_video_columns(conn: sqlite3.Connection) -> None:
    have = {r["name"] for r in conn.execute("PRAGMA table_info(videos)")}
    for name, decl in _VIDEO_COLUMNS.items():
        if name not in have:
            conn.execute(f"ALTER TABLE videos ADD COLUMN {name} {decl}")
    conn.commit()


def rebuild(conn: sqlite3.Connection, tables=None) -> None:
    """Clear derived data, keeping identity_decisions, notes, players and
    aliases -- those are user-authored or user-confirmed.

    `tables` defaults to everything derived; pass HAND_TABLES to keep the
    videos rows, which is what reloading the corpus after one new ingest
    wants.
    """
    conn.execute("PRAGMA foreign_keys = OFF")
    for table in (DERIVED_TABLES if tables is None else tables):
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
    # Count the ROWS written, not the records offered. `hands` is upserted on
    # its primary key, so two records carrying one hand_id leave one row, and
    # counting the records reported a total the table does not hold -- 23,773
    # against 23,416 on the corpus, for a year, with nothing to say where the
    # 357 went. A tracker bug put two hands on one id (see
    # `tracker._one_per_frame`); it was fixed there, and this is why it was
    # invisible from here.
    seen_hands: set[str] = set()
    seen_sessions: set[str] = set()
    seen_videos: set[str] = set()
    # One transaction: a load that fails halfway must leave nothing behind
    # rather than a partial video that reads as a short session.
    try:
        for hand in hands:
            _load_hand(conn, hand, seen_videos, seen_sessions)
            seen_hands.add(hand.hand_id)
    except Exception:
        conn.rollback()
        raise
    conn.commit()
    return len(seen_hands)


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
                               duration_s, started_at, status, progress,
                               error, parser_version)
           VALUES (?,?,?,?,?,?,?,?,?,?,NULL,?)
           ON CONFLICT(video_id) DO UPDATE SET
               path = excluded.path, sha256 = excluded.sha256,
               width = excluded.width, height = excluded.height,
               fps = excluded.fps, duration_s = excluded.duration_s,
               started_at = excluded.started_at,
               status = excluded.status, progress = excluded.progress,
               error = NULL, parser_version = excluded.parser_version""",
        (info.video_id, path or info.path, info.sha256, info.width,
         info.height, info.fps, info.duration,
         getattr(info, "started_at", None), status, progress,
         parser_version),
    )
    conn.commit()


def load_players(conn: sqlite3.Connection, players, *,
                 replace_aliases: bool = True) -> int:
    """Write the auto-resolved identities for the WHOLE corpus.

    Only ever writes `source = 'consensus'` rows. A manual alias or a verdict
    in identity_decisions is user data and is never overwritten here -- it
    survives every rebuild, or a re-parse would re-ask questions the user has
    already answered.

    Takes every player in one call, and that is now the only correct way to
    call it. It used to be per video, with the clear scoped to that video, so
    that two recordings did not overwrite each other's rows. Identity is
    resolved across the corpus now (pipeline.relink), so `players` already
    spans every video and the clear is global again -- a partial call would
    delete the identities it was not given.

    `replace_aliases=False` is the one exception, and exists for exactly one
    caller: a BATCH ingest, which parses each recording in turn and resolves
    the corpus once at the end instead of once per file. Mid-batch the seats
    of the recording just parsed still need a `players` row to point at, or
    the foreign key refuses them -- but clearing the aliases there would
    delete the identities of every recording not in this call. So mid-batch
    loads add, and the relink at the end of the batch clears and rewrites.
    """
    if replace_aliases:
        conn.execute("DELETE FROM player_aliases WHERE source = 'consensus'")
    n = 0
    for p in players:
        # UPSERT, not INSERT OR REPLACE. REPLACE deletes the conflicting row
        # before reinserting it, and hand_players references players without
        # ON DELETE CASCADE -- so replacing a player that already has seats
        # loaded raises a foreign key error. Which of load_hands and
        # load_players runs first is a caller's choice, so neither order may
        # be the broken one.
        conn.execute(
            """INSERT INTO players (player_id, display_name) VALUES (?, ?)
               ON CONFLICT(player_id) DO UPDATE SET display_name = excluded.display_name""",
            (p.player_id, p.name),
        )
        for name, _count in p.variants:
            taken = conn.execute(
                "SELECT source FROM player_aliases WHERE name = ?",
                (name,)).fetchone()
            if taken and taken["source"] != "consensus":
                continue        # a person decided this one; leave it alone
            conn.execute(
                """INSERT OR REPLACE INTO player_aliases
                   (name, player_id, source, confidence)
                   VALUES (?,?,'consensus',?)""",
                (name, p.player_id, p.confidence),
            )
        n += 1
    conn.commit()
    return n


def purge_orphan_players(conn: sqlite3.Connection) -> int:
    """Drop players nothing points at any more. Returns how many went.

    Player ids are derived from the cluster they came out of, so re-resolving
    the corpus mints new ones and abandons the old. They are invisible in the
    UI (every opponent query joins through hand_players) but they accumulate
    across every reload, so they are swept once the load is finished -- after
    the seats exist, never before, or this deletes rows that hand_players is
    still pointing at.

    Anything a note or a non-consensus alias refers to is kept: that is user
    data, and the user decided it.
    """
    cur = conn.execute(
        """DELETE FROM players WHERE player_id NOT IN
             (SELECT player_id FROM hand_players WHERE player_id IS NOT NULL)
           AND player_id NOT IN (SELECT player_id FROM player_aliases)
           AND player_id NOT IN (SELECT player_id FROM notes)""")
    conn.commit()
    return cur.rowcount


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
            t_start_ms, t_end_ms, hand_no, validity, confidence, hero_seat,
            button_seat, board, pot)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (hand.hand_id, hand.video_id, hand.table_session_id, hand.frame_start,
         hand.frame_end, hand.t_start_ms, hand.t_end_ms, hand.hand_no,
         hand.validity, hand.confidence, hand.hero_seat,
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
             None if s.has_cards is None else int(s.has_cards),
             int(s.is_dealer)),
        )
        # Raw OCR goes to its own table, uncleaned. Stats never join on it.
        if s.name_raw is not None:
            conn.execute(
                """INSERT OR REPLACE INTO player_observations
                   (hand_id, seat, name_raw, name_confidence) VALUES (?,?,?,?)""",
                (hand.hand_id, s.seat, s.name_raw, s.name_confidence),
            )

    # The stat flags, computed once per hand per player (docs/stats.md 2).
    # Derived from the record that was just written, in the same pass, so the
    # numerator and denominator of every rate come from the same hand.
    cols = ",".join(stats_mod.COLUMNS)
    marks = ",".join("?" * len(stats_mod.COLUMNS))
    for r in stats_mod.rows(hand):
        conn.execute(
            f"INSERT OR REPLACE INTO hand_player_stats ({cols}) VALUES ({marks})",
            tuple(r[c] for c in stats_mod.COLUMNS),
        )

    # Pot shape: one row per hand, no player involved. Written here rather
    # than queried on demand for the same reason the flags are -- it is
    # derived from the record in the same pass that wrote it.
    shape = potshape.row(hand)
    scols = ",".join(potshape.COLUMNS)
    conn.execute(
        f"INSERT OR REPLACE INTO hand_shape ({scols}) "
        f"VALUES ({','.join('?' * len(potshape.COLUMNS))})",
        tuple(shape[c] for c in potshape.COLUMNS),
    )

    for a in hand.actions:
        conn.execute(
            """INSERT OR REPLACE INTO actions
               (hand_id, street, seq, seat, kind, amount, frame, t_ms,
                t_uncertainty_ms, confidence, "order")
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (hand.hand_id, a.street, a.seq, a.seat, a.kind, a.amount, a.frame,
             a.t_ms, a.t_uncertainty_ms, a.confidence, a.order),
        )

    for o in hand.occlusions:
        conn.execute(
            """INSERT INTO occlusions
               (hand_id, frame_start, frame_end, region, breaks, cause, cost)
               VALUES (?,?,?,?,?,?,?)""",
            (hand.hand_id, o.frame_start, o.frame_end, o.region, o.breaks,
             o.cause, o.cost),
        )

    for e in hand.evidence:
        conn.execute(
            "INSERT INTO evidence (hand_id, path, frame, region, field) VALUES (?,?,?,?,?)",
            (hand.hand_id, e.path, e.frame, e.region, e.field),
        )


def recordings(conn: sqlite3.Connection, out_dir) -> list:
    """Every notes file in `out_dir`, with the clock off its `videos` row.

    Stitching a table across a recording that stopped and restarted needs to
    know when each file was made (railbird/stitch.py), and the only clock this
    project trusts is the container's creation_time -- which `probe` reads at
    ingest and nothing writes into the notes. So it is read back from the
    database here.

    That is the derived layer feeding the canonical one, which is the wrong
    direction, and it is bounded deliberately: `started_at` is a fact about
    the FILE, not about the parse, nothing is inferred from it that the notes
    could have carried, and a recording whose row is missing simply gets no
    clock and is never joined to anything. Writing it into the notes header
    would be better and would also mean no existing recording could be
    stitched without a re-parse -- which is the one thing this must not need.
    """
    from pathlib import Path

    from ..stitch import Recording

    rows = {r["video_id"]: r for r in conn.execute(
        "SELECT video_id, started_at, duration_s FROM videos")}
    out = []
    for notes in sorted(Path(out_dir).glob("*.notes.jsonl.gz")):
        video_id = notes.name.split(".")[0]
        row = rows.get(video_id)
        started = None
        if row is not None and row["started_at"]:
            try:
                started = dt.datetime.fromisoformat(
                    str(row["started_at"]).replace("Z", "+00:00"))
            except ValueError:
                started = None
        out.append(Recording(
            video_id=video_id, notes=notes, started_at=started,
            duration_s=float((row["duration_s"] if row else 0.0) or 0.0)))
    return out
