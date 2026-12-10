"""The manual review API, end to end against a temporary data directory.

This is the one surface in the app that writes USER data, so the tests it
needs are the ones about not losing it: a save keeps a backup, a re-check
replaces rather than duplicates, and an untouched hand records no name
claims.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_TMP = tempfile.mkdtemp(prefix="railbird-verify-")
os.environ["RAILBIRD_DATA"] = _TMP      # before server.app imports

from fastapi.testclient import TestClient  # noqa: E402

from railbird import truth  # noqa: E402
from railbird.db.load import connect, load_jsonl  # noqa: E402
from railbird.export import write_hands  # noqa: E402
from railbird.model import Action, Hand, Seat, TableId  # noqa: E402
from server import app as appmod  # noqa: E402

TABLE = TableId("NLHA", "Purple", "08", 0.25, 0.50, 0.10, bracket_n=9)
VIDEO = "verifyvideo0001"


def _seed():
    hands = [Hand(
        hand_id=f"vhand{i:011d}", video_id=VIDEO, table_session_id="sess-1",
        table=TABLE, frame_start=i * 10, frame_end=i * 10 + 9,
        t_start_ms=1385500 + i * 30_000, t_end_ms=1400000 + i * 30_000,
        validity="ok" if i == 0 else "partial", max_seats=9, hero_seat=1,
        button_seat=2, board=["Jh", "4d", "Qs"], pot=22.0,
        seats=[Seat(seat=1, name_raw="AAONETWO", is_hero=True, stack=100.0,
                    name_confidence=0.95),
               Seat(seat=7, name_raw="SlyShark_1BB", stack=200.0,
                    name_confidence=0.41)],
        actions=[Action("preflop", 0, 7, "raise", 3.0),
                 Action("preflop", 1, 1, "raise", 11.0),
                 Action("flop", 2, 7, "check")],
    ) for i in range(2)]
    artifact = appmod.paths.out / f"{VIDEO}.jsonl"
    write_hands(artifact, hands)
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s, status,
            progress) VALUES (?,?,?,?,?,?,?,'done',1.0)""",
        (VIDEO, "/tmp/seed.mov", "abc", 2376, 1698, 57.6, 1800.0))
    conn.commit()
    load_jsonl(conn, artifact)
    conn.close()
    return hands


def test_review_round_trip():
    hands = _seed()
    client = TestClient(appmod.app)
    hid = hands[0].hand_id

    q = client.get(f"/api/verify/{VIDEO}").json()
    assert len(q["hands"]) == 2 and q["checked"] == 0
    # Flagged hands are offered too: a wrong flag is caught by looking.
    assert {h["validity"] for h in q["hands"]} == {"ok", "partial"}

    one = client.get(f"/api/verify/{VIDEO}/{hid}").json()
    assert one["truth"] is None
    assert one["prefill"]["names"] == {}          # the parse claims nothing
    assert one["prefill"]["board"] == ["Jh", "4d", "Qs"]
    assert len(one["prefill"]["actions"]) == 3
    assert one["hand"]["seats"][1]["name_confidence"] == 0.41
    assert "AAONETWO" in one["hand"]["text"]

    # Save the prefill with one name corrected -- the low-confidence read.
    body = dict(one["prefill"])
    body["names"] = {"7": "SlyShark_188"}
    r = client.post(f"/api/verify/{VIDEO}/{hid}", json=body)
    assert r.status_code == 200, r.text
    saved = r.json()
    assert saved["backup"] is None                # nothing to back up yet
    path = Path(saved["truth_file"])
    assert path.parent == appmod.paths.truth

    tf = truth.parse_file(path)
    assert len(tf.hands) == 1
    got = tf.hands[0]
    assert (got.pool, got.table_no, got.t_ms) == ("Purple", "08", 1385500)
    assert got.names == {7: "SlyShark_188"}
    # The comment carries the corrected name, not the OCR read.
    assert got.label_for(7) == "SlyShark_188"
    assert "# SlyShark_188" in path.read_text()

    q = client.get(f"/api/verify/{VIDEO}").json()
    row = next(h for h in q["hands"] if h["hand_id"] == hid)
    assert row["checked"] and row["corrections"] == 1
    assert q["checked"] == 1 and q["orphans"] == []
    print("review round trip        prefill, correct, save, show as checked")


def test_second_save_backs_the_file_up_and_keeps_the_other_hand():
    """The behaviour the old page did not have.

    Its header said it rewrote the file on every save, and the hand-checked
    hands are the only ground truth in the project.
    """
    hands = _seed()
    client = TestClient(appmod.app)
    first, second = hands[0].hand_id, hands[1].hand_id

    one = client.get(f"/api/verify/{VIDEO}/{first}").json()["prefill"]
    client.post(f"/api/verify/{VIDEO}/{first}",
                json=dict(one, names={"7": "SlyShark_188"}))
    before = Path(client.get(f"/api/verify/{VIDEO}/file/raw").json()["path"])
    bytes_before = before.read_bytes()

    two = client.get(f"/api/verify/{VIDEO}/{second}").json()["prefill"]
    r = client.post(f"/api/verify/{VIDEO}/{second}",
                    json=dict(two, names={"1": "AAONETWO"})).json()
    assert Path(r["backup"]).read_bytes() == bytes_before
    tf = truth.parse_file(before)
    assert len(tf.hands) == 2
    assert tf.find("Purple", "08", 1385500).names == {7: "SlyShark_188"}

    # Re-checking corrects rather than duplicating.
    client.post(f"/api/verify/{VIDEO}/{first}",
                json=dict(one, names={"7": "SlyShark_18B"}))
    tf = truth.parse_file(before)
    assert len(tf.hands) == 2
    assert tf.find("Purple", "08", 1385500).names == {7: "SlyShark_18B"}
    print("second save              backs up, merges, re-check replaces")


def test_unreadable_truth_file_stops_a_save_rather_than_overwriting_it():
    hands = _seed()
    client = TestClient(appmod.app)
    path = appmod.paths.truth / f"{VIDEO}.txt"
    path.write_text("video v\nhand Purple 08 at WHEN?\n")

    assert client.get(f"/api/verify/{VIDEO}").status_code == 409
    one = {"board": [], "actions": [], "names": {}}
    assert client.post(f"/api/verify/{VIDEO}/{hands[0].hand_id}",
                       json=one).status_code == 409
    assert "WHEN?" in path.read_text()
    path.unlink()
    print("unreadable file          409, left alone")


def test_unknown_things_404():
    _seed()
    client = TestClient(appmod.app)
    assert client.get("/api/verify/nosuchvideo").status_code == 404
    assert client.get(f"/api/verify/{VIDEO}/nosuchhand").status_code == 404
    assert client.delete(
        f"/api/verify/{VIDEO}/nosuchhand").status_code == 404
    print("unknown ids              404")
