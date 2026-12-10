"""What the hero's own statistics cover, and what the identity route costs.

Reads the existing database -- no re-parse, no footage, no video:

    python scripts/hero_census.py [path/to/railbird.db]

The default is the database the server uses -- `$RAILBIRD_DATA/out/railbird.db`,
or `~/railbird-data/out/railbird.db` -- because the footage and the derived
database live outside the repo (server/app.py).

Three numbers, and the third is the point of the page it measures:

1. Coverage. Clean hands, how many of them established a hero seat, and how
   many of those are dealt in at the one calibrated ring size -- which is the
   sample every rate on /me rests on.
2. The rates themselves, so the page can be checked against a number someone
   wrote down rather than against itself.
3. The identity route, for comparison. `hand_players.is_hero` carries a
   `player_id` once resolution has clustered the hero's own name plate, and
   how many DISTINCT ids it carries is the cost this page removes: one id
   means the old /api/opponents/{player_id} route would have found the same
   hands, two or more means the hero's stats were split across that many
   pages, and none means they did not exist at all.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from railbird.db import hero, queries
from railbird.db.load import connect

DATA = Path(os.environ.get("RAILBIRD_DATA", Path.home() / "railbird-data"))

KEYS = ("vpip", "pfr", "rfi", "p_3bet", "saw_flop", "wtsd", "won_hand",
        "won_sd", "bb_100")

db = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "out" / "railbird.db"
if not db.exists():
    sys.exit("no database at %s -- pass one as an argument" % db)
conn = connect(db)
rep = hero.report(conn)
flat = {s["key"]: s for t in rep["tabs"] for s in t["stats"]}

h = rep["hands"]
print("hands            %5d total, %d clean, over %d recording(s), %d session(s)"
      % (h["total"], h["ok"], h["videos"], h["sessions"]))
print("hero seat found  %5d of %d clean (%.1f%%)"
      % (h["hero_located"], h["ok"],
         100 * h["hero_located"] / h["ok"] if h["ok"] else 0))
print("dealt in, %-6s %5d  <- the sample every rate below rests on"
      % (rep["table_size_label"], rep["dealt"]))
print("excluded         flagged %d, no hero seat %d, other table size %d"
      % (rep["excluded"]["flagged"], rep["excluded"]["no_hero"],
         rep["excluded"]["other_table_size"]))

print()
for k in KEYS:
    s = flat.get(k)
    if s is None:
        continue
    if s["value"] is None:
        print("  %-14s     --  (%s)" % (s["label"], "no opportunities"))
    else:
        print("  %-14s %6.1f  %s/%s%s"
              % (s["label"], s["value"], s["k"], s["n"],
                 "" if s["readable"] else "   (under min sample %d)" % s["min_n"]))

print()
ids = conn.execute("""SELECT hp.player_id, COUNT(*) AS seat_hands
                        FROM hand_players hp
                       WHERE hp.is_hero = 1 AND hp.player_id IS NOT NULL
                    GROUP BY hp.player_id
                    ORDER BY seat_hands DESC""").fetchall()
print("identity route   %d player_id(s) carry the hero's seat" % len(ids))
if not ids:
    print("                 -> the old route had no page for the hero at all")
for r in ids:
    st = queries.player_stats(conn, r["player_id"])
    name = conn.execute("SELECT display_name FROM players WHERE player_id = ?",
                        (r["player_id"],)).fetchone()
    print("  %-16s %4d seat-hands, battery would show %d  (%s)"
          % (r["player_id"][:16], r["seat_hands"], st["dealt"],
             (name["display_name"] if name else None) or "unnamed"))
conn.close()
