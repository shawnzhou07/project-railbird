"""Put the join rule itself in front of real reads, with the clock taken away.

`stitch_census.py` measures the seams. This asks the question one level down:
if the time limit were not there, what would `stitch.continues` SAY about each
seam -- would the roster and the money let it through?

It matters because on this corpus the join is unreachable: every seam between
two recordings is longer than `CAPTURE_GAP_S`, so no pair is ever even loaded
together and a "nothing changed" rebuild would read the same whether the rule
were right or broken. Here the rule is called directly, with `max_gap_s`
raised out of the way, so the roster and stack tests are exercised against
real OCR rather than against synthetic seats.

Nothing is written and no artifact is touched.

    python scripts/stitch_probe.py [--data ~/railbird-data]
"""

from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from railbird import replay                      # noqa: E402
from railbird.stitch import Recording, continues  # noqa: E402
from railbird.tracker import table_sessions      # noqa: E402
from railbird.video import INGEST_FPS            # noqa: E402

EDGE = 12          # as many observations as stitch._edge reads


def _when(s):
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/railbird-data")
    ap.add_argument("--fps", type=float, default=INGEST_FPS)
    args = ap.parse_args()
    out = Path(args.data).expanduser() / "out"

    conn = sqlite3.connect(out / "railbird.db")
    conn.row_factory = sqlite3.Row
    vids = {r["video_id"]: r for r in conn.execute(
        "SELECT video_id, started_at, duration_s FROM videos")}

    # Only the edges are kept: `continues` reads the last twelve observations
    # of the early span and the first twelve of the late one, and the whole
    # corpus does not fit in memory at once.
    heads: dict[str, dict[str, object]] = {}
    tails: dict[str, dict[str, object]] = {}
    recs: dict[str, Recording] = {}
    for notes in sorted(out.glob("*.notes.jsonl.gz")):
        vid = notes.name.split(".")[0]
        row = vids.get(vid)
        recs[vid] = Recording(
            video_id=vid, notes=notes,
            started_at=_when(row["started_at"] if row else None),
            duration_s=float((row["duration_s"] if row else 0.0) or 0.0))
        states, _ = replay.load(notes)
        if not states:
            continue
        heads[vid], tails[vid] = {}, {}
        for s in table_sessions(states, vid, fps=args.fps):
            key = s.table.key()
            if key not in heads[vid]:
                heads[vid][key] = replace(s, observations=s.observations[:EDGE])
            tails[vid][key] = replace(s, observations=s.observations[-EDGE:])
        print(f"{vid}: {len(heads[vid])} tables", flush=True)
        del states

    order = sorted((v for v in recs if recs[v].started_at),
                   key=lambda v: recs[v].started_at)
    print("\n=== what the rule says, with the time limit taken away ===")
    verdicts = {"joined": 0, "refused": 0}
    for a, b in zip(order, order[1:]):
        for key in sorted(set(tails.get(a, {})) & set(heads.get(b, {}))):
            ok, why = continues(tails[a][key], heads[b][key], recs[a], recs[b],
                                max_gap_s=float("inf"))
            verdicts["joined" if ok else "refused"] += 1
            print(f"{'JOIN  ' if ok else 'refuse'} {a[:8]}->{b[:8]} "
                  f"{key:<36} {why}")
    print(f"\n{verdicts['joined']} would join, {verdicts['refused']} refused "
          f"-- and with the real limit in place, every one of these pairs is "
          f"refused before the rule is reached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
