"""Opponent search and per-opponent aggregates, over the derived database.

[REGISTRY SEAM -- see the scope note in CLAUDE.md.] Everything here reads
`players` / `player_aliases`, so it goes dark with identity resolution off
rather than returning anything wrong: no players, no rows, empty pages.

What is NOT in here, and why
---------------------------
The battery CLAUDE.md lists for v2 -- WTSD%, 3bet%, per-street aggregates --
is not computed, and not because it was forgotten. Every one of those is a
function of WHO ACTED AND IN WHAT ORDER, and at the sampling rates this parses
at, turn order is not recoverable: 13-27% of turns last under a second, so a
sampled frame lands between them. `actions` is a lower bound on what happened,
never a transcript, and it is usually empty. A 3bet% computed from it would be
a number with no defensible denominator, which is worse than no number.

So this reports only what the records actually witness: how often an opponent
was seen, where, at what stakes, how deep, and how often they were still
holding cards when the hand ended. Those are observations, not inferences.
When v1.5 lands burst sampling and `actions` becomes a transcript, the rest
of the battery belongs here beside them.

Every count comes with the denominator it used and how many hands were
excluded, which CLAUDE.md requires of any stat: occlusion is not random -- it
clusters by table and seat -- so a rate quoted without its exclusions is
quietly biased exactly where it matters most.
"""

from __future__ import annotations

import sqlite3

# Flagged hands are excluded from rates by default and COUNTED while excluded.
# `WHERE validity = 'ok'` is reversible; dropping them was never the plan.
OK = "h.validity = 'ok'"


def _rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def search_players(conn: sqlite3.Connection, q: str = "",
                   limit: int = 200) -> list[dict]:
    """Opponents matching `q`, most-faced first.

    The query is matched against the RESOLVED name and against every raw
    alias, which is the whole point of having aliases: an opponent whose plate
    read `Fish_S1ayer88` on one table is findable by the name they actually
    use. Matching only the display name would hide them behind their own OCR
    errors.
    """
    like = f"%{q.strip()}%"
    sql = f"""
        SELECT p.player_id,
               p.display_name,
               MAX(hp.is_hero)                        AS is_hero,
               COUNT(DISTINCT hp.hand_id)             AS hands,
               SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)  AS hands_ok,
               COUNT(DISTINCT h.table_session_id)     AS sessions,
               COUNT(DISTINCT h.video_id)             AS videos,
               MAX(v.created_at)                      AS last_seen,
               MIN(v.created_at)                      AS first_seen
          FROM players p
          JOIN hand_players hp ON hp.player_id = p.player_id
          JOIN hands   h ON h.hand_id  = hp.hand_id
          JOIN videos  v ON v.video_id = h.video_id
         WHERE (:q = '' OR p.display_name LIKE :like OR p.player_id IN (
                   SELECT player_id FROM player_aliases WHERE name LIKE :like))
      GROUP BY p.player_id
      ORDER BY is_hero DESC, hands DESC, p.display_name
         LIMIT :limit"""
    rows = _rows(conn.execute(sql, {"q": q.strip(), "like": like,
                                    "limit": limit}))
    for r in rows:
        r["flagged"] = (r["hands"] or 0) - (r["hands_ok"] or 0)
    return rows


def player(conn: sqlite3.Connection, player_id: str) -> dict | None:
    """One opponent's profile: who they are, and the shape of the evidence."""
    row = conn.execute(
        "SELECT player_id, display_name FROM players WHERE player_id = ?",
        (player_id,)).fetchone()
    if row is None:
        return None
    out = dict(row)

    totals = conn.execute(f"""
        SELECT COUNT(DISTINCT hp.hand_id)                        AS hands,
               SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)             AS hands_ok,
               COUNT(DISTINCT h.table_session_id)                AS sessions,
               COUNT(DISTINCT h.video_id)                        AS videos,
               MAX(hp.is_hero)                                   AS is_hero,
               -- Dealt in, folded, still holding cards at the end: three
               -- states, and `dealt_in IS NULL` is a fourth that must not be
               -- silently folded into any of them (model.Seat).
               SUM(CASE WHEN {OK} AND hp.dealt_in = 1 THEN 1 ELSE 0 END)
                                                                 AS dealt_in,
               SUM(CASE WHEN {OK} AND hp.dealt_in IS NULL THEN 1 ELSE 0 END)
                                                                 AS dealt_unknown,
               SUM(CASE WHEN {OK} AND hp.dealt_in = 1 AND hp.has_cards = 1
                        THEN 1 ELSE 0 END)                       AS still_in,
               SUM(CASE WHEN {OK} AND hp.hole_cards IS NOT NULL THEN 1 ELSE 0 END)
                                                                 AS cards_seen
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
         WHERE hp.player_id = ?""", (player_id,)).fetchone()
    out.update(dict(totals))
    out["flagged"] = (out["hands"] or 0) - (out["hands_ok"] or 0)

    # Stacks are already in big blinds (the "BB" suffix is the read anchor), so
    # they compare directly across stakes without converting anything.
    stacks = conn.execute(f"""
        SELECT COUNT(hp.stack) AS n, AVG(hp.stack) AS mean,
               MIN(hp.stack) AS lo, MAX(hp.stack) AS hi
          FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
         WHERE hp.player_id = ? AND {OK} AND hp.stack IS NOT NULL""",
        (player_id,)).fetchone()
    out["stack"] = dict(stacks)

    out["stakes"] = _rows(conn.execute("""
        SELECT ts.sb, ts.bb, ts.ante, ts.pool,
               COUNT(DISTINCT hp.hand_id) AS hands
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
          JOIN table_sessions ts USING (table_session_id)
         WHERE hp.player_id = ?
      GROUP BY ts.pool, ts.sb, ts.bb, ts.ante
      ORDER BY hands DESC""", (player_id,)))

    # The aliases are the audit trail for the identity itself: this is the
    # cluster of raw reads that became one person, and it is what a manual
    # same/not-same decision would be made on.
    out["aliases"] = _rows(conn.execute("""
        SELECT a.name, a.source, a.confidence,
               (SELECT COUNT(*) FROM player_observations o
                 WHERE o.name_raw = a.name) AS reads
          FROM player_aliases a
         WHERE a.player_id = ?
      ORDER BY reads DESC, a.name""", (player_id,)))
    return out


# ---------------------------------------------------------------------
# Opponent statistics  [REGISTRY SEAM]
# ---------------------------------------------------------------------
#
# Only two rates are computed, and both carry an interval. The battery in
# docs/stats.md is NOT built here, because `actions` is a lower bound on what
# happened rather than a transcript, and most of PT3's stats are ratios whose
# denominators that silently biases. What IS here was checked against the
# corpus first; what is not, was left out for a measured reason:
#
#   VPIP, PFR      computed, with a stated systematic floor (below)
#   WTSD, W$SD     need per-street presence; `has_cards` is end-of-hand only
#   3bet, CBet,    need action ORDER within a street, which 1 fps does not
#   steal, donk    witness for every hand
#   anything in $  there is no per-player amount-won anywhere in the schema
#
# The systematic floor is real and measured, so it is reported rather than
# hidden: 43% of seat-hands with a flop action have no voluntary preflop
# action recorded. Most are the big blind, who checks for free and correctly
# scores VPIP 0 -- but the ones in middle and late position could not have
# seen a flop without acting, so each is an action the CV missed. On the
# corpus that is at least 9 seat-hands, which understates VPIP by >= 2.1
# points. It is a FLOOR, not an estimate: a player who called preflop and
# then folded to a flop bet without a detected flop action never enters the
# check at all.

# Below this, a rate is noise rendered as precision. At p~0.25, +/-10 points
# still needs ~72 hands, so this is a floor on absurdity, not on usefulness;
# the interval is what the reader should actually look at.
MIN_HANDS_FOR_A_RATE = 25

VOLUNTARY = ("call", "bet", "raise", "allin")
AGGRESSIVE = ("bet", "raise", "allin")


def _wilson(k: int, n: int) -> tuple[float, float, float] | None:
    """Point estimate and 95% Wilson interval, as percentages.

    Wilson rather than the normal approximation because n here is tens, not
    thousands: at n=15 the textbook interval runs past 0 and 100 and implies
    a precision that is not there.
    """
    if not n:
        return None
    z = 1.959963985
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (100 * p, 100 * max(0.0, centre - half), 100 * min(1.0, centre + half))


def _rate(k: int, n: int, name: str, label: str, note: str) -> dict:
    ci = _wilson(k, n)
    return {
        "key": name, "label": label, "note": note,
        "n": n, "k": k,
        "value": None if ci is None else round(ci[0], 1),
        "lo": None if ci is None else round(ci[1], 1),
        "hi": None if ci is None else round(ci[2], 1),
        # Readable is about the denominator, not the value: a rate over 8
        # hands is not wrong, it just says nothing.
        "readable": n >= MIN_HANDS_FOR_A_RATE,
    }


def player_stats(conn: sqlite3.Connection, player_id: str) -> dict:
    """What the records WITNESS about how an opponent played.

    Every rate is over hands that are `ok` AND where the player was dealt in,
    because a flagged hand's action list is exactly the thing not to trust,
    and a seat waiting for the blinds was never asked to act.
    """
    row = conn.execute(f"""
        SELECT
          COUNT(*)                                              AS dealt,
          SUM(CASE WHEN EXISTS(SELECT 1 FROM actions a
                WHERE a.hand_id = hp.hand_id AND a.seat = hp.seat
                  AND a.street = 'preflop' AND a.kind IN {VOLUNTARY})
              THEN 1 ELSE 0 END)                                AS vpip,
          SUM(CASE WHEN EXISTS(SELECT 1 FROM actions a
                WHERE a.hand_id = hp.hand_id AND a.seat = hp.seat
                  AND a.street = 'preflop' AND a.kind IN {AGGRESSIVE})
              THEN 1 ELSE 0 END)                                AS pfr,
          SUM(CASE WHEN EXISTS(SELECT 1 FROM actions a
                WHERE a.hand_id = hp.hand_id AND a.seat = hp.seat
                  AND a.street = 'flop')
              THEN 1 ELSE 0 END)                                AS flop_acted
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
         WHERE hp.player_id = ? AND {OK} AND hp.dealt_in = 1""",
        (player_id,)).fetchone()

    dealt = row["dealt"] or 0
    # How many hands were set aside, and why -- a rate with no denominator
    # beside it is the thing docs/stats.md exists to prevent.
    excluded = conn.execute("""
        SELECT SUM(CASE WHEN h.validity <> 'ok' THEN 1 ELSE 0 END) AS flagged,
               SUM(CASE WHEN h.validity = 'ok' AND hp.dealt_in IS NOT 1
                        THEN 1 ELSE 0 END)                         AS not_dealt
          FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
         WHERE hp.player_id = ?""", (player_id,)).fetchone()

    return {
        "dealt": dealt,
        "excluded": {"flagged": excluded["flagged"] or 0,
                     "not_dealt": excluded["not_dealt"] or 0},
        "min_hands": MIN_HANDS_FOR_A_RATE,
        "rates": [
            _rate(row["vpip"] or 0, dealt, "vpip", "VPIP",
                  "Put money in preflop by choice. Blinds and antes do not "
                  "count, so a big blind who checks is correctly 0."),
            _rate(row["pfr"] or 0, dealt, "pfr", "PFR",
                  "Raised preflop, in any spot."),
            _rate(row["flop_acted"] or 0, dealt, "flop", "Acted on the flop",
                  "Seen taking an action on the flop. A LOWER BOUND on "
                  "seeing the flop, not the same stat: a player who saw it "
                  "and was never caught acting is not counted."),
        ],
        # Stated on the page, not buried here. See the comment above.
        "caveat": (
            "VPIP and PFR are understated. Of the seat-hands with a flop "
            "action in this corpus, 43% have no voluntary preflop action "
            "recorded; most are the big blind checking for free, but those "
            "in middle and late position could not have seen a flop without "
            "acting. That is at least 9 missed actions, or 2.1 points of "
            "VPIP, and it is a floor rather than an estimate."),
    }


def player_sessions(conn: sqlite3.Connection, player_id: str,
                    limit: int = 50) -> list[dict]:
    """The sessions this opponent was faced in, most recent first.

    Ordered by when the RECORDING was ingested and then by position within it,
    which is the best "when" available: a screen recording carries no wall
    clock, so the only honest ordering is the one the corpus itself gives.
    `t_start_ms` is the offset into the video, so a session is findable again
    by scrubbing there.
    """
    return _rows(conn.execute(f"""
        SELECT h.table_session_id,
               h.video_id,
               v.created_at,
               v.path,
               ts.game, ts.pool, ts.table_no, ts.sb, ts.bb, ts.ante,
               ts.max_seats,
               COUNT(DISTINCT hp.hand_id)                       AS hands,
               SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)            AS hands_ok,
               MIN(h.t_start_ms)                                AS t_from,
               MAX(h.t_end_ms)                                  AS t_to,
               MIN(h.frame_start)                               AS frame_from,
               MAX(h.frame_end)                                 AS frame_to,
               AVG(CASE WHEN {OK} THEN hp.stack END)            AS mean_stack,
               -- Which seats they were read in. More than one in a session is
               -- a warning, not a fact: a seat number comes from geometry, so
               -- it is also how a bad merge shows itself.
               GROUP_CONCAT(DISTINCT hp.seat)                   AS seats
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
          JOIN table_sessions ts USING (table_session_id)
          JOIN videos v ON v.video_id = h.video_id
         WHERE hp.player_id = ?
      GROUP BY h.table_session_id
      ORDER BY v.created_at DESC, t_from DESC
         LIMIT ?""", (player_id, limit)))


def player_hands(conn: sqlite3.Connection, player_id: str,
                 limit: int = 200) -> list[dict]:
    """Every hand this opponent was in, most recent first, flagged ones kept."""
    return _rows(conn.execute("""
        SELECT h.hand_id, h.video_id, h.validity, h.board, h.pot,
               h.t_start_ms, h.frame_start,
               ts.pool, ts.table_no, ts.bb,
               hp.seat, hp.stack, hp.dealt_in, hp.has_cards, hp.hole_cards
          FROM hand_players hp
          JOIN hands h ON h.hand_id = hp.hand_id
          JOIN table_sessions ts USING (table_session_id)
          JOIN videos v ON v.video_id = h.video_id
         WHERE hp.player_id = ?
      ORDER BY v.created_at DESC, h.t_start_ms DESC
         LIMIT ?""", (player_id, limit)))


# ---------------------------------------------------------------------
# Sessions. NOT the registry seam -- these work with identity switched off.
# ---------------------------------------------------------------------

# A parse writes progress every 0.4s, but the reload phase that follows writes
# none, so a live job can legitimately go quiet. This is set well past that: it
# is meant to catch a worker that is gone, not one that is busy.
STALL_AFTER_S = 120


def _tables_at_once(spans: list[tuple[int, int]]) -> int | None:
    """How many tables were open AT THE SAME TIME, as a modal count.

    Not the number of distinct tables played: leaving one table and sitting at
    another makes two tables over a session that was only ever four-handed on
    screen, and "5 tables" would be a lie about how the session was played.
    Not the maximum either -- a handover where the new table opens a frame
    before the old one closes would report one too many for ever after.

    So it is the count held for the LONGEST, measured over a sweep of the
    spans. Frame indices are only comparable inside one video, which is all
    this is used for.
    """
    events: list[tuple[int, int]] = []
    for start, end in spans:
        if start is None or end is None:
            continue
        events.append((start, 1))
        events.append((end + 1, -1))     # frame_end is inclusive
    if not events:
        return None
    events.sort()
    held: dict[int, int] = {}
    live = 0
    prev = events[0][0]
    for pos, delta in events:
        if pos > prev and live > 0:
            held[live] = held.get(live, 0) + (pos - prev)
        live += delta
        prev = pos
    return max(held, key=lambda k: held[k]) if held else None


def _ingest_state(r: dict) -> None:
    """Describe an in-flight ingest: how long, how much longer, and whether
    it is still breathing.

    `status` alone cannot answer "why is this taking so long" -- it reads
    'running' for a job that is working and for one whose process pool died
    underneath it. The heartbeat separates them, and the estimate is only
    offered once there is enough progress for it to mean anything.
    """
    if r.get("status") not in ("running", "pending"):
        r["stalled"] = False
        r["eta_s"] = None
        return
    beat = r.get("since_beat_s")
    r["stalled"] = beat is not None and beat > STALL_AFTER_S
    # Frame reading is one stage of five, and it is the only one `progress`
    # covers. The rest -- tracking, identity, the evidence pass that re-decodes
    # the whole video, the corpus reload -- leave the bar at 100%, so the phase
    # is the only thing that distinguishes working from hung.
    r["phase"] = r.get("phase") or None
    done, elapsed = r.get("progress") or 0.0, r.get("elapsed_s") or 0
    # Below a few percent the extrapolation is dominated by startup and would
    # show a wild number that the next poll contradicts. A stalled job gets no
    # estimate at all: extrapolating from a worker that is not working makes
    # the time remaining GROW with every poll, which reads as progress.
    r["eta_s"] = (None if r["stalled"] or done <= 0.03
                  else round(elapsed * (1 - done) / done))


def sessions(conn: sqlite3.Connection) -> list[dict]:
    """One row per recording, described as a SESSION rather than as a file.

    A filename says nothing a player cares about. What identifies a session is
    when it was played, at what stakes, across how many tables, for how long --
    so that is what is selected, and the name is kept only as a fallback for a
    file whose container carried no start time.

    Stakes are aggregated from the table sessions rather than stored: a
    recording is normally all one stake, but nothing stops it being mixed, and
    a row that silently showed one of two would be a lie. `stakes` is the
    distinct set, so the view can say "two stakes" when that is the truth.
    """
    rows = _rows(conn.execute(f"""
        SELECT v.*,
               (SELECT COUNT(*) FROM hands h WHERE h.video_id = v.video_id)
                   AS hands,
               (SELECT COUNT(*) FROM hands h WHERE h.video_id = v.video_id
                  AND h.validity = 'ok') AS hands_ok,
               (SELECT COUNT(DISTINCT ts.table_session_id)
                  FROM table_sessions ts WHERE ts.video_id = v.video_id)
                   AS table_sessions,
               -- Tables PLAYED, not table sessions: leaving a table and
               -- rejoining it is two sessions at one table, and "4 tables" is
               -- what a person means.
               (SELECT COUNT(DISTINCT ts.pool || '/' || ts.table_no)
                  FROM table_sessions ts WHERE ts.video_id = v.video_id)
                   AS tables,
               (SELECT COUNT(DISTINCT hp.player_id)
                  FROM hand_players hp JOIN hands h ON h.hand_id = hp.hand_id
                 WHERE h.video_id = v.video_id AND hp.player_id IS NOT NULL
                   AND hp.is_hero = 0) AS opponents,
               -- Both clocks are SQLite's own UTC, so these are computed here
               -- rather than in the browser: created_at carries no zone and
               -- subtracting it from a local Date is off by the offset.
               -- Measured from the CURRENT run, not from when the file was
               -- first registered. Re-ingest resets run_started_at; using
               -- created_at counted from the original upload, so a re-ingest
               -- of an hours-old recording opened at "1h 10m elapsed" and
               -- extrapolated an ETA from time that was never spent parsing.
               CAST(strftime('%s','now')
                    - strftime('%s', COALESCE(v.run_started_at, v.created_at))
                    AS INTEGER) AS elapsed_s,
               CASE WHEN v.heartbeat_at IS NULL THEN NULL ELSE
                    CAST(strftime('%s','now') - strftime('%s', v.heartbeat_at)
                         AS INTEGER) END AS since_beat_s
          FROM videos v
      ORDER BY COALESCE(v.started_at, v.created_at) DESC, v.rowid DESC"""))
    for r in rows:
        _ingest_state(r)
        total = r["hands"] or 0
        r["flagged"] = total - (r["hands_ok"] or 0)
        r["flagged_pct"] = (100.0 * r["flagged"] / total) if total else None
        r["stakes"] = _rows(conn.execute(
            """SELECT DISTINCT sb, bb, ante FROM table_sessions
                WHERE video_id = ? AND bb IS NOT NULL
             ORDER BY bb, sb""", (r["video_id"],)))
        spans = conn.execute(
            """SELECT frame_start, frame_end FROM table_sessions
                WHERE video_id = ?""", (r["video_id"],)).fetchall()
        r["tables_at_once"] = _tables_at_once([tuple(x) for x in spans])
        seats = [x[0] for x in conn.execute(
            """SELECT DISTINCT max_seats FROM table_sessions
                WHERE video_id = ? AND max_seats IS NOT NULL
             ORDER BY max_seats""", (r["video_id"],))]
        # Normally one value. Keep the list rather than picking, so a mixed
        # session says so instead of quietly reporting one of two.
        r["max_seats"] = seats
    return rows


def session(conn: sqlite3.Connection, video_id: str) -> dict | None:
    rows = [r for r in sessions(conn) if r["video_id"] == video_id]
    return rows[0] if rows else None


def session_tables(conn: sqlite3.Connection, video_id: str) -> list[dict]:
    """The tables played in one session, in the order they were first seen."""
    return _rows(conn.execute(f"""
        SELECT ts.*,
               COUNT(h.hand_id)                                AS hands,
               SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)           AS hands_ok,
               MIN(h.t_start_ms)                               AS t_from,
               MAX(h.t_end_ms)                                 AS t_to
          FROM table_sessions ts
          LEFT JOIN hands h USING (table_session_id)
         WHERE ts.video_id = ?
      GROUP BY ts.table_session_id
      ORDER BY ts.frame_start""", (video_id,)))
