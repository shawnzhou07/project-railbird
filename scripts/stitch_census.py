"""Which recordings are segments of ONE playing session, and how tight the seam is.

Reads the stored notes (`out/*.notes.jsonl.gz`) and the `videos` rows -- no
video is decoded. For every pair of recordings adjacent in wall clock it
prints the gap between them and, for each table seen on both sides of it,
whether the seam corroborates: same table id, the same names in the same
seats, and stacks that have not moved.

The point of the measurement is the GAP. A seam of a few seconds means no
hand completed unobserved, so the two spans really are one contiguous table
session; a seam of minutes means hands were played off camera and joining
them would invent an adjacency that does not exist.

    python scripts/stitch_census.py [--data ~/railbird-data]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from railbird import replay                      # noqa: E402
from railbird.tracker import table_sessions      # noqa: E402
from railbird.video import INGEST_FPS            # noqa: E402


def _when(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _edge(obs, which: str) -> dict[int, tuple[str | None, float | None]]:
    """The seats at one end of a span: seat -> (name, stack).

    Taken from the last few observations rather than one, since a single frame
    is an OCR sample: a name is the modal read and a stack the modal read too.
    """
    window = obs[-12:] if which == "end" else obs[:12]
    names: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    stacks: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for o in window:
        for st in o.table.seats:
            if st.name:
                names[st.seat][st.name] += 1
            if st.stack is not None:
                stacks[st.seat][round(st.stack, 2)] += 1
    seats = set(names) | set(stacks)
    return {s: (names[s].most_common(1)[0][0] if names.get(s) else None,
                stacks[s].most_common(1)[0][0] if stacks.get(s) else None)
            for s in sorted(seats)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/railbird-data")
    ap.add_argument("--fps", type=float, default=INGEST_FPS)
    args = ap.parse_args()
    root = Path(args.data).expanduser()
    out = root / "out"

    conn = sqlite3.connect(out / "railbird.db")
    conn.row_factory = sqlite3.Row
    vids = {r["video_id"]: r for r in conn.execute(
        "SELECT video_id, path, started_at, duration_s FROM videos")}

    # video_id -> {table key: (t_start_ms, t_end_ms, start edge, end edge)}
    spans: dict[str, dict[str, tuple]] = {}
    for notes in sorted(out.glob("*.notes.jsonl.gz")):
        vid = notes.name.split(".")[0]
        states, _report = replay.load(notes)
        if not states:
            continue
        per: dict[str, tuple] = {}
        for s in table_sessions(states, vid, fps=args.fps):
            ts = [o.t_ms for o in s.observations if o.t_ms is not None]
            if not ts:
                continue
            key = s.table.key()
            prior = per.get(key)
            lo, hi = min(ts), max(ts)
            # One table may open twice in a recording; the seam only cares
            # about the outermost span and its own edges.
            if prior:
                lo, hi = min(lo, prior[0]), max(hi, prior[1])
            per[key] = (lo, hi, prior[2] if prior else _edge(s.observations, "start"),
                        _edge(s.observations, "end"))
        spans[vid] = per
        print(f"{vid}  {Path(vids[vid]['path']).name if vid in vids else '?'}  "
              f"started={vids.get(vid, {})['started_at'] if vid in vids else None}  "
              f"dur={vids.get(vid, {})['duration_s'] if vid in vids else None}  "
              f"tables={len(per)}", flush=True)
        del states

    order = sorted((v for v in spans if _when(vids.get(v, {}).get("started_at"))),
                   key=lambda v: _when(vids[v]["started_at"]))
    print(f"\n{len(order)} of {len(spans)} parsed recordings carry a start time\n")

    print("=== seams between recordings adjacent in wall clock ===")
    for a, b in zip(order, order[1:]):
        ta, tb = _when(vids[a]["started_at"]), _when(vids[b]["started_at"])
        dur_a = float(vids[a]["duration_s"] or 0.0)
        seam = (tb - ta).total_seconds() - dur_a
        shared = sorted(set(spans[a]) & set(spans[b]))
        print(f"\n{a} -> {b}   seam {seam:+.0f}s   "
              f"({ta:%Y-%m-%d %H:%M:%S} + {dur_a:.0f}s -> {tb:%H:%M:%S})   "
              f"tables both sides: {len(shared)}")
        for key in shared:
            a_end_ms = spans[a][key][1]
            b_start_ms = spans[b][key][0]
            # How far the seam really is for THIS table: the table may have
            # closed before the recording ended, or opened after it began.
            tail = dur_a * 1000 - a_end_ms
            gap = seam + tail / 1000 + b_start_ms / 1000
            left, right = spans[a][key][3], spans[b][key][2]
            common = sorted(set(left) & set(right))
            same = [s for s in common if left[s][0] and left[s][0] == right[s][0]]
            diff = [s for s in common if left[s][0] and right[s][0]
                    and left[s][0] != right[s][0]]
            moved = [(s, left[s][1], right[s][1]) for s in same
                     if left[s][1] is not None and right[s][1] is not None]
            still = [m for m in moved if abs(m[1] - m[2]) < 0.01]
            print(f"  {key:<40} gap {gap:7.1f}s  seats {len(common):2d}  "
                  f"same-name {len(same):2d}  different {len(diff):2d}  "
                  f"stacks unmoved {len(still)}/{len(moved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
