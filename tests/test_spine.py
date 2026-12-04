"""End-to-end check of the deterministic spine, with no CV involved:
fixture hands -> JSONL -> SQLite -> query -> text render."""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird.db.load import connect, load_jsonl, rebuild
from railbird.export import read_hands, write_hands
from railbird.model import (Action, Hand, Occlusion, Seat, TableId, hand_id,
                            table_session_id)

# bracket_n is the title's "[N]" -- an observation, not the capacity and
# not part of table identity. Capacity lives on the hand, from seat geometry.
TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)


def _hand(video, frame_start, frame_end, validity="ok", occl=None):
    ts = table_session_id(video, TABLE, 12)
    return Hand(
        hand_id=hand_id(video, ts, frame_start),
        video_id=video, table_session_id=ts, table=TABLE,
        frame_start=frame_start, frame_end=frame_end,
        validity=validity, confidence=0.93, max_seats=9, hero_seat=4, button_seat=2,
        seats=[
            Seat(seat=2, name_raw="Fish_Slayer88", name_confidence=0.91, stack=52.25, is_dealer=True),
            Seat(seat=4, name_raw="Hero", name_confidence=0.99, stack=48.0,
                 hole_cards=["As", "Kd"], is_hero=True),
            Seat(seat=7, name_raw="mrn_boat", name_confidence=0.62, stack=97.5),
        ],
        board=["Ah", "7c", "2d", "Ts"],
        pot=18.5,
        actions=[
            Action("preflop", 0, 2, "raise", 1.5, frame=frame_start + 1, t_ms=1000, t_uncertainty_ms=500),
            Action("preflop", 1, 4, "call", 1.5, frame=frame_start + 2, t_ms=2000, t_uncertainty_ms=500),
            Action("preflop", 2, 7, "fold", frame=frame_start + 2),
            Action("flop", 0, 4, "check", frame=frame_start + 5),
            Action("flop", 1, 2, "bet", 2.0, frame=frame_start + 6),
            Action("flop", 2, 4, "call", 2.0, frame=frame_start + 7),
            Action("turn", 0, 4, "check", frame=frame_start + 9),
        ],
        occlusions=occl or [],
        parser_version="0.1.0",
    )


def main():
    out = Path("/tmp/claude-0/s/862527098075/scratchpad/spine")
    out.mkdir(parents=True, exist_ok=True)
    jsonl, db = out / "hands.jsonl", out / "railbird.db"
    db.unlink(missing_ok=True)

    hands = [
        _hand("vid1", 12, 48),
        _hand("vid1", 60, 96),
        _hand("vid1", 110, 140, validity="partial",
              occl=[Occlusion(115, 120, "seat:7", "window-overlap", "stack size")]),
    ]
    assert write_hands(jsonl, hands) == 3

    # 1. JSONL roundtrip is lossless.
    assert list(read_hands(jsonl)) == hands, "JSONL roundtrip lost data"

    # 2. Deterministic ids: re-parsing the same video gives the same ids.
    assert [h.hand_id for h in _rebuild_hands()] == [h.hand_id for h in hands]

    # 3. Load into SQLite.
    conn = connect(db)
    rebuild(conn)
    assert load_jsonl(conn, jsonl) == 3

    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("videos", "table_sessions", "hands", "hand_players",
                        "actions", "occlusions", "player_observations")}
    assert counts == {"videos": 1, "table_sessions": 1, "hands": 3,
                      "hand_players": 9, "actions": 21, "occlusions": 1,
                      "player_observations": 9}, counts

    # 4. The validity rule: stats exclude non-ok hands, but can state the
    #    denominator they dropped.
    ok = conn.execute("SELECT COUNT(*) FROM hands WHERE validity='ok'").fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM hands").fetchone()[0]
    assert (ok, total) == (2, 3), (ok, total)

    # 5. Session frame span widened across its hands.
    span = conn.execute("SELECT frame_start, frame_end FROM table_sessions").fetchone()
    assert tuple(span) == (12, 140), tuple(span)

    # 6. A rebuild keeps user data and drops derived data.
    conn.execute("INSERT INTO players (player_id, display_name) VALUES ('p1','Fish_Slayer88')")
    conn.execute("""INSERT INTO identity_decisions (name_a, name_b, same, source)
                    VALUES ('Fish_Slayer88','Fish_S1ayer88',1,'manual')""")
    conn.commit()
    rebuild(conn)
    assert conn.execute("SELECT COUNT(*) FROM hands").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM identity_decisions").fetchone()[0] == 1, \
        "manual identity decisions must survive a rebuild"
    assert conn.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 1

    print("spine: all checks passed")
    print(f"counts: {counts}")
    print("\n--- render.py output -------------------------------------")
    from railbird.render import render
    print(render(hands[2]))


def _rebuild_hands():
    return [_hand("vid1", 12, 48), _hand("vid1", 60, 96), _hand("vid1", 110, 140)]


if __name__ == "__main__":
    main()
