"""Web app routes and the upload boundary.

No network and no video: the app is exercised through TestClient against a
temporary data directory, with hand records loaded straight into the database.
The ingest pipeline itself is covered by the CV and tracker suites.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_TMP = tempfile.mkdtemp(prefix="railbird-test-")
os.environ["RAILBIRD_DATA"] = _TMP      # must be set before server.app imports

from fastapi.testclient import TestClient  # noqa: E402

from railbird.db.load import connect, load_jsonl, load_players  # noqa: E402
from railbird.export import write_hands  # noqa: E402
from railbird.model import Evidence, Hand, Seat, TableId  # noqa: E402
from railbird.registry import link  # noqa: E402
from server import app as appmod  # noqa: E402

TABLE = TableId("NLHA", "Purple", "17", 0.25, 0.50, 0.10, bracket_n=9)
VIDEO = "testvideo000001"


def _seed():
    hands = []
    for i, (validity, board) in enumerate(
            [("ok", ["3c", "Kc", "8d"]), ("partial", []), ("partial", ["Ah"])]):
        hands.append(Hand(
            hand_id=f"hand{i:012d}", video_id=VIDEO,
            table_session_id="sess-1", table=TABLE,
            frame_start=i * 10, frame_end=i * 10 + 9, validity=validity,
            max_seats=9, hero_seat=0, button_seat=1, board=board, pot=10.0 + i,
            seats=[Seat(seat=0, name_raw="Zayveapoker_777", is_hero=True,
                        stack=100.0, name_confidence=0.6),
                   Seat(seat=1, name_raw="G Stepanyan", stack=200.0, is_dealer=True)],
            evidence=[Evidence(path=f"hand{i:012d}_seat-0_name_f{i}.png",
                               frame=i, region="seat:0", field="name")],
        ))
    players = link(hands)
    artifact = appmod.paths.out / f"{VIDEO}.jsonl"
    write_hands(artifact, hands)
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s, status, progress)
           VALUES (?,?,?,?,?,?,?,'done',1.0)""",
        (VIDEO, "/tmp/seed.mov", "abc", 2346, 1736, 57.6, 45.0))
    conn.commit()
    load_jsonl(conn, artifact)
    load_players(conn, players)
    conn.close()


def test_upload_name_is_sanitised():
    """A filename is the only attacker-controlled input this app takes."""
    from fastapi import HTTPException
    from server.app import resolve_under, safe_upload_name

    assert safe_upload_name("../../etc/passwd.mov") == "passwd.mov"
    assert safe_upload_name("/abs/path/clip.mov") == "clip.mov"
    assert safe_upload_name("....//x.mp4") == "x.mp4"
    assert "/" not in safe_upload_name("a/b/c.mov")
    for bad in ("notes.txt", "run.sh", "noextension", ""):
        try:
            safe_upload_name(bad)
            raise AssertionError(f"accepted {bad!r}")
        except HTTPException as e:
            assert e.status_code == 400

    assert resolve_under(appmod.paths.uploads, "ok.mov").parent \
        == appmod.paths.uploads.resolve()
    try:
        resolve_under(appmod.paths.uploads, "../escape.mov")
        raise AssertionError("escaped the uploads directory")
    except HTTPException as e:
        assert e.status_code == 400
    print("upload boundary          ok (traversal, extensions)")


def test_pages_and_filters():
    _seed()
    client = TestClient(appmod.app)

    r = client.get("/")
    assert r.status_code == 200 and VIDEO in r.text

    r = client.get("/api/videos")
    row = r.json()["videos"][0]
    assert row["hands"] == 3 and row["flagged"] == 2
    assert abs(row["flagged_pct"] - 200 / 3) < 0.01

    r = client.get(f"/video/{VIDEO}")
    assert r.status_code == 200
    assert "3c Kc 8d" in r.text
    assert "Zayveapoker_777" in r.text      # resolved identity reaches the page

    # The validity filter is the reversible exclusion the architecture asks
    # for: flagged hands are hidden, never deleted.
    assert client.get(f"/video/{VIDEO}?validity=ok").text.count("hand00000") == 1
    assert client.get(f"/video/{VIDEO}?validity=partial").text.count("hand00000") == 2
    assert client.get(f"/video/{VIDEO}?validity=all").text.count("hand00000") == 3

    r = client.get("/hand/hand000000000000")
    assert r.status_code == 200
    assert "NLHA Purple 17" in r.text and "9-max" in r.text

    assert client.get("/hand/nope").status_code == 404
    assert client.get("/video/nope").status_code == 404
    print("routes                   ok (index, video, hand, filters, 404s)")


def main():
    test_upload_name_is_sanitised()
    test_pages_and_filters()
    print("\nall server checks passed")


if __name__ == "__main__":
    main()


def test_pages_render_for_a_cli_loaded_video():
    """A video row built by `railbird load` has no path -- _load_hand knows
    only the video_id. The pages must still render, or parsing on the CLI and
    browsing in the web app cannot be combined.
    """
    conn = connect(appmod.paths.db)
    conn.execute("INSERT OR REPLACE INTO videos (video_id, status, parser_version)"
                 " VALUES ('novideo', 'done', 'v1-0')")
    conn.commit()
    conn.close()

    client = TestClient(appmod.app)
    assert client.get("/").status_code == 200
    page = client.get("/video/novideo")
    assert page.status_code == 200, page.text[:400]
    assert "novideo" in page.text


def test_evidence_crops_are_reachable_and_contained():
    """The crops are the only surviving answer to "why did it read that?" once
    a source video is gone, so they have to be visible from the hand page --
    they were written and indexed but unreachable from the browser before.

    The filename comes from the artifact rather than the user, but it is still
    proved to be inside the evidence folder: CLAUDE.md asks for traversal to be
    designed out rather than argued about.
    """
    _seed()
    client = TestClient(appmod.app)
    ev_dir = appmod.paths.out / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    name = "hand000000000000_seat-0_name_f0.png"
    # A 1x1 PNG is enough; the route serves bytes, it does not decode them.
    (ev_dir / name).write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000a49444154789c6300010000050001"
        "0d0a2db40000000049454e44ae426082"))

    page = client.get("/hand/hand000000000000")
    assert page.status_code == 200
    assert f"/evidence/{name}" in page.text, "crop not linked from the hand page"
    assert "Zayveapoker_777" in page.text, "read value not shown beside the crop"

    got = client.get(f"/evidence/{name}")
    assert got.status_code == 200 and got.headers["content-type"] == "image/png"

    # Only the basename is honoured, and the result must sit under evidence/.
    for bad in ("../railbird.db", "..%2f..%2frailbird.db", "/etc/passwd"):
        r = client.get(f"/evidence/{bad}")
        assert r.status_code in (400, 404), (bad, r.status_code)
    assert client.get("/evidence/nope.png").status_code == 404
    print("evidence crops           ok (linked, served, contained)")


def test_opponent_pages():
    """Search and profile render, and the profile is reachable from the search.

    [REGISTRY SEAM.] Also pins the honest disclaimer onto the page: the
    profile must not look like it is reporting WTSD% when it cannot.
    """
    import re

    _seed()
    client = TestClient(appmod.app)
    r = client.get("/opponents")
    assert r.status_code == 200
    ids = re.findall(r'/opponent/([0-9a-f]{16})', r.text)
    assert len(ids) == 2, ids               # hero and one opponent

    # Findable by a raw read as well as by the resolved name.
    assert client.get("/opponents?q=Stepanyan").text.count("/opponent/") >= 1
    assert "No opponent matches" in client.get("/opponents?q=zzzznope").text

    body = client.get(f"/opponent/{ids[0]}").text
    assert body.count("<h2") >= 4           # stats, sessions, aliases, hands
    assert "Most recent sessions" in body
    assert "WTSD" in body and "not recoverable at the rates" in body
    # The flagged hands are shown as excluded, not dropped: 1 of 3 is clean.
    assert "hands faced" in body
    assert client.get("/opponent/0000000000000000").status_code == 404
    print("opponent pages           ok (search, profile, honest disclaimer)")
