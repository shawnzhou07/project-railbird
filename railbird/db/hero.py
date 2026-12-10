"""The hero's own statistics, keyed on the seat rather than on an identity.

NOT behind the registry seam, and nothing here touches `players`,
`player_aliases` or `player_observations`. That is the only reason this module
exists instead of a call to `queries.player_stats`:

- The battery was reachable at `/api/opponents/{player_id}` alone, so the
  user's own numbers existed only once identity resolution had clustered their
  own name plate -- i.e. only with the OPTIONAL half of the system switched on
  (`--no-link` turned them off), and only as well as a 30px OCR read of their
  own username happened to go.
- A `player_id` is derived from the cluster, so re-resolving the corpus mints
  a new one and abandons the old (CLAUDE.md, Player identity resolution). The
  hero's stats page therefore moved every time a new recording was ingested.

`hands.hero_seat` has neither problem. GG renders the hero's own name in
orange, so the hero's seat is found by colour and then voted on across the
frames of the hand (`tracker._hero_seat`); no string is read, nothing is
clustered, and the answer does not change when another video is parsed.

What this module adds on top of `battery.hero_battery` is the same thing
`queries.player_stats` adds on top of `player_battery`: the denominators and
the exclusions, because a rate quoted without what it set aside is biased
exactly where occlusion clusters (CLAUDE.md).
"""

from __future__ import annotations

import sqlite3

from . import battery

OK = "h.validity = 'ok'"

SUBJECT_NOTE = (
    "The subject of this page is the seat, not a name. GG draws the hero's "
    "own name plate in orange, so the hero's seat is detected by colour and "
    "voted on across the frames of each hand -- no username is read and "
    "nothing is clustered, so these numbers are the only ones in the project "
    "that do not inherit an OCR error rate on WHO the player was. They are "
    "also the only per-player numbers that survive `--no-link`, and they do "
    "not move when a new recording is ingested and identity resolution "
    "re-mints its ids.")

MISSING_NOTE = (
    "A hand whose hero seat was never established is excluded and counted "
    "here rather than attributed to a guess. Exactly one seat can be the "
    "hero and the detector fires sporadically on others, so the seat is taken "
    "by majority of its own reads within the hand and refused when no seat "
    "wins one -- which is also what flags the hand, so most of these are "
    "already outside the clean set.")


def report(conn: sqlite3.Connection, max_seats: int = 9,
           video_id: str | None = None) -> dict:
    """The hero's battery at one table size, plus what it rests on.

    `video_id` restricts it to one recording. That is a session filter rather
    than a stat: the hero is the one player whose hands all belong to the
    person reading the page, so "how did I play in THIS session" is the
    question this page gets asked that an opponent page never does.
    """
    out = battery.hero_battery(conn, max_seats, video_id=video_id)

    scope, args = ("WHERE 1=1", [])
    if video_id:
        scope, args = ("WHERE h.video_id = ?", [video_id])

    counts = conn.execute(f"""
        SELECT COUNT(*)                                            AS hands,
               SUM(CASE WHEN {OK} THEN 1 ELSE 0 END)               AS hands_ok,
               SUM(CASE WHEN {OK} AND h.hero_seat IS NOT NULL
                        THEN 1 ELSE 0 END)                         AS located,
               COUNT(DISTINCT h.video_id)                          AS videos,
               COUNT(DISTINCT h.table_session_id)                  AS sessions
          FROM hands h {scope}""", args).fetchone()

    # What the battery itself excluded, in the same three buckets the opponent
    # page uses, so the two pages can be read against each other.
    excluded = conn.execute(f"""
        SELECT SUM(CASE WHEN h.validity <> 'ok' THEN 1 ELSE 0 END) AS flagged,
               SUM(CASE WHEN {OK} AND h.hero_seat IS NULL
                        THEN 1 ELSE 0 END)                         AS no_hero,
               SUM(CASE WHEN {OK} AND h.hero_seat IS NOT NULL
                         AND (ts.max_seats IS NULL OR ts.max_seats <> ?)
                        THEN 1 ELSE 0 END)                         AS other_size
          FROM hands h
          LEFT JOIN table_sessions ts USING (table_session_id)
          {scope}""", [max_seats, *args]).fetchone()

    sizes = [dict(r) for r in conn.execute(f"""
        SELECT ts.max_seats AS max_seats, COUNT(*) AS dealt
          FROM hands h
          JOIN hand_player_stats s
            ON s.hand_id = h.hand_id AND s.seat = h.hero_seat
          LEFT JOIN table_sessions ts USING (table_session_id)
          {scope} AND {OK} AND s.vpip_opp = 1
         GROUP BY ts.max_seats
         ORDER BY dealt DESC""", args)]

    out.update({
        "video_id": video_id,
        "subject_note": SUBJECT_NOTE,
        "missing_note": MISSING_NOTE,
        "hands": {"total": counts["hands"] or 0,
                  "ok": counts["hands_ok"] or 0,
                  "hero_located": counts["located"] or 0,
                  "videos": counts["videos"] or 0,
                  "sessions": counts["sessions"] or 0},
        "excluded": {"flagged": excluded["flagged"] or 0,
                     "no_hero": excluded["no_hero"] or 0,
                     "other_table_size": excluded["other_size"] or 0},
        "table_sizes": sizes,
        "size_note": (
            f"Rates cover {max_seats}-max tables only, for the same reason "
            "they do on an opponent: position is relative to the blinds and "
            "the number of players still to act behind you is what VPIP and "
            "PFR are a judgement about, so both change with table size and a "
            "pooled number describes neither. 9-max is the only ring this "
            "parser has calibrated."),
        "caveat": (
            "Everything that gates an opponent's numbers gates these too -- "
            "the bet label is unreadable on roughly 60% of lit seat-frames, "
            "so PFR is a lower bound, and every money stat needs the "
            "commitments to reconcile with the pot caption. What is NOT in "
            "the way any more is who the player was."),
    })
    return out


def sessions(conn: sqlite3.Connection) -> list[dict]:
    """Recordings the hero was seated in, most recent first, for the filter.

    Deliberately not `queries.sessions`: that lists every recording with its
    ingest state, and what this page needs is the hand count the filter would
    actually select, which is a different number on a recording where the
    hero's seat was never found.
    """
    return [dict(r) for r in conn.execute(f"""
        SELECT h.video_id, v.created_at, v.path,
               COUNT(*)                                         AS hands,
               SUM(CASE WHEN {OK} AND h.hero_seat IS NOT NULL
                        THEN 1 ELSE 0 END)                      AS hero_hands
          FROM hands h JOIN videos v USING (video_id)
      GROUP BY h.video_id
      HAVING hero_hands > 0
      ORDER BY v.created_at DESC""")]
