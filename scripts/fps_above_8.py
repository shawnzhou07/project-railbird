"""Does sampling faster than 8 fps buy anything? The unanswered half of the rate.

`video.INGEST_FPS` carries a measured table for 2, 4 and 8 fps (2026-12-07):
the whole gain arrives between 4 and 8, and it arrives through hand
SEGMENTATION rather than through reading more actions -- 2 fps cut the same
footage into 178 hands where 8 found 112, and the spurious ones broke the
button-advance chain that gates every positional statistic.

Nothing above 8 has ever been measured, and that gap is expensive in one
specific way: a rebuild replays the stored notes, but it REFUSES a different
rate, by design -- the notes hold the frames that were sampled, at the rate
they were sampled. So the sampling rate is the one decision that can force a
re-parse of the whole corpus later. Measuring it once, deliberately, is
cheaper than discovering it at 50 recordings.

This parses THE SAME SLICE of one recording at each rate and reports what a
reader of the 2/4/8 table would want in the same shape, plus the thing that
actually matters now: how many seat-hands carry a preflop statistic at all.

    python scripts/fps_above_8.py ~/railbird-data/uploads/rec.mov \
        --start 600 --duration 900 --rates 8 12 16

A slice, not a whole recording: three rates over three hours of footage is
most of a day, and the question is comparative. Pick a slice with hands in
it -- the script says so when it finds none rather than reporting zeros as a
result.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db.load import connect, load_hands                  # noqa: E402
from railbird.pipeline import parse                               # noqa: E402


def measure(video: Path, rate: float, start: float, duration: float,
            workers: int | None) -> dict:
    out = Path(tempfile.mkdtemp(prefix=f"fps{rate:g}-"))
    t0 = time.monotonic()
    # link_players=False: identity resolution is corpus-wide and has nothing
    # to say about the sampling rate, and it is not free.
    result = parse(video, out=out / "hands.jsonl", fps=rate, start=start,
                   duration=duration, workers=workers, link_players=False)
    wall = time.monotonic() - t0

    hands = result.hands
    clean = [h for h in hands if h.validity == "ok"]
    preflop = [a for h in hands for a in h.actions if a.street == "preflop"]
    ambiguous = [a for a in preflop if getattr(a, "order", None) == "ambiguous"]

    conn = connect(out / "railbird.db")
    try:
        load_hands(conn, hands)
        row = conn.execute(
            "SELECT COUNT(*) AS rows_,"
            "       SUM(CASE WHEN vpip_opp = 1 THEN 1 ELSE 0 END) AS vpip,"
            "       SUM(CASE WHEN pfr_opp = 1 THEN 1 ELSE 0 END) AS pfr"
            "  FROM hand_player_stats").fetchone()
    finally:
        conn.close()

    return {
        "fps": rate,
        "wall_s": wall,
        "realtime": duration / wall if wall else 0.0,
        "frames": result.frames_read,
        "hands": len(hands),
        "clean": len(clean),
        "preflop_actions": len(preflop),
        "ambiguous": len(ambiguous),
        "trusted_money": sum(
            1 for h in hands if h.commitments and h.commitments.trusted),
        "buttons": sum(1 for h in hands if h.button_seat is not None),
        "vpip_opportunities": row["vpip"] or 0,
        "pfr_opportunities": row["pfr"] or 0,
        "out": str(out),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0,
                    help="seconds into the recording")
    ap.add_argument("--duration", type=float, default=900.0,
                    help="seconds of footage per rate (default 900)")
    ap.add_argument("--rates", type=float, nargs="+", default=[8.0, 12.0],
                    help="sampling rates to compare (default 8 12)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    rows = []
    for rate in args.rates:
        print(f"parsing {args.duration:g}s at {rate:g} fps ...", flush=True)
        rows.append(measure(Path(args.video).expanduser(), rate, args.start,
                            args.duration, args.workers))

    keys = ["fps", "wall_s", "realtime", "frames", "hands", "clean",
            "preflop_actions", "ambiguous", "trusted_money", "buttons",
            "vpip_opportunities", "pfr_opportunities"]
    width = max(len(k) for k in keys)
    print()
    print(" " * width + "".join(f"{r['fps']:>12g}" for r in rows))
    for k in keys[1:]:
        vals = "".join(f"{r[k]:>12.2f}" if isinstance(r[k], float)
                       else f"{r[k]:>12}" for r in rows)
        print(f"{k:<{width}}{vals}")
    print()
    if not any(r["hands"] for r in rows):
        print("NO HANDS in this slice at any rate -- pick a slice with play "
              "in it; zeros here are not a result.")
        return 1

    base, *rest = rows
    for r in rest:
        d_clean = r["clean"] - base["clean"]
        d_pfr = r["pfr_opportunities"] - base["pfr_opportunities"]
        cost = (r["wall_s"] / base["wall_s"]) if base["wall_s"] else 0.0
        print(f"{r['fps']:g} vs {base['fps']:g} fps: "
              f"{d_clean:+d} clean hands, {d_pfr:+d} seat-hands with a PFR "
              f"opportunity, for {cost:.2f}x the parse time.")
    print("\nA rate only earns a corpus-wide re-parse if it moves the clean "
          "hand count or the opportunity counts, not merely the frame count.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
