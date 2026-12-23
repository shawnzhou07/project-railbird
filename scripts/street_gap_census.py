"""The two board-shaped reasons a street is lost, split by cause.

After the buttonless read (docs/stats.md 49) the ranked cost of a street is

    money refused                          421
    fewer than two seats seen              395
    street played, no money channel        376

and the bottom two together outrank the money. Both are about what the
frames showed rather than about arithmetic, and neither has ever been split
by cause. This splits them.

    python scripts/street_gap_census.py ~/railbird-data/out/*.notes.jsonl.gz

Replays the stored frame reads -- no video, no re-parse. Per file, so a table
joined across two recordings is not seen (same limit as clean_census.py); the
ranking is what this is for, not the absolute level.

NO MONEY CHANNEL. `commitments.street_spans` cuts the streets by how many
board cards are showing, so a street with no span has no money. Two ways
that happens, and they want different repairs:

  length never read   the board went straight from 2 cards to 4, say, so the
                      flop plateau was never seen. A card-detector miss.
  board went back     the span existed, then a later frame read FEWER cards
                      than an earlier one, and `street_spans` stops dead
                      rather than stitch across it -- so every street after
                      the flicker is lost too, however long its own run was.

FEWER THAN TWO SEATS SEEN. The street is read but `saw_<street>` is True for
at most one seat. Split by what the others were: False (folded, so the street
genuinely had one player left and nothing was lost) or None (never read,
which is a presence-read miss and IS a loss).
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db import post                                 # noqa: E402

STREETS = ("flop", "turn", "river")
NEED = {"flop": 3, "turn": 4, "river": 5}


def _by_frame(session) -> dict[int, object]:
    return {o.frame: o.table for o in session.observations}


def _flicker(c, boards: list[int]) -> None:
    """Where `street_spans` stops, and what stopped it.

    It walks the board lengths and breaks the moment a street it has already
    seen comes round again. 1 and 2 cards are skipped as unreadable, but ZERO
    is `preflop`, so a single frame whose board read came back empty ends
    every street after it. This counts how long the backwards run actually
    lasts, which is what says whether a flicker can be told from a real
    second hand inside the record.
    """
    seen: list[str] = []
    cur = None
    for i, n in enumerate(boards):
        street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(n)
        if street is None:
            continue
        if street != cur:
            if street in seen:
                c["breaks"] += 1
                c[f"break: back to {'nothing' if n == 0 else n}"] += 1
                run = 0
                for m in boards[i:]:
                    if m != n:
                        break
                    run += 1
                c[f"break: run of {run if run < 4 else '4+'}"] += 1
                c["break: board returns higher"] += int(
                    any(m > n for m in boards[i + run:]))
                c["break: frames lost"] += len(boards) - i
                return
            seen.append(street)
            cur = street


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv[1:] if ".notes." in Path(a).name]
    if not files:
        print(__doc__)
        return 2

    from railbird.replay import load as load_notes
    from railbird.tracker import track

    c: collections.Counter[str] = collections.Counter()
    for f in files:
        states, _report = load_notes(str(f))
        sessions, hands = track(states, video_id="census", fps=8.0)
        tables = {s.table_session_id: _by_frame(s) for s in sessions}
        for h in hands:
            if h.validity != "ok":
                continue
            seen = tables.get(h.table_session_id, {})
            boards = [len(t.board) for fr, t in sorted(seen.items())
                      if h.frame_start <= fr <= h.frame_end]
            if not boards:
                continue
            _flicker(c, boards)
            for street in STREETS:
                n = NEED[street]
                played = any(getattr(s, post.SAW[street]) is True
                             for s in h.seats)
                sc = post._street(h, street)
                if sc is None:
                    if not played:
                        continue
                    c[f"{street}: no channel"] += 1
                    if n not in boards:
                        c[f"{street}: no channel, length never read"] += 1
                    else:
                        c[f"{street}: no channel, board went back"] += 1
                    continue
                if not sc.trusted:
                    continue
                live = [s.seat for s in h.seats
                        if getattr(s, post.SAW[street]) is True]
                if len(live) >= 2:
                    continue
                c[f"{street}: under two seats"] += 1
                unread = sum(1 for s in h.seats
                             if s.dealt_in is True
                             and getattr(s, post.SAW[street]) is None)
                c[f"{street}: under two seats, "
                  f"{'seats never read' if unread else 'everyone else folded'}"
                  ] += 1

    for street in STREETS:
        print(f"\n{street.upper()}")
        for k in (f"{street}: no channel",
                  f"{street}: no channel, length never read",
                  f"{street}: no channel, board went back",
                  f"{street}: under two seats",
                  f"{street}: under two seats, seats never read",
                  f"{street}: under two seats, everyone else folded"):
            print(f"  {k.split(': ', 1)[1]:38} {c[k]:6}")
    print("\nWHERE street_spans STOPS")
    for k, v in sorted(c.items()):
        if k.startswith("break"):
            print(f"  {k.split('break: ')[-1]:38} {v:6}")

    print("\n'length never read' is the card detector; 'board went back' is "
          "street_spans refusing to\nstitch across a flicker, which costs "
          "every later street too. 'everyone else folded' is\nnot a loss.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
