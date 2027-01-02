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
from railbird.video import INGEST_FPS  # noqa: E402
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


def test_api_sessions_and_filters():
    """The UI is a React app now, so the server is checked as an API.

    What it must get right is the same as before: a session described by what
    it was rather than by its filename, and a validity filter that HIDES
    flagged hands rather than deleting them.
    """
    _seed()
    client = TestClient(appmod.app)

    rows = client.get("/api/sessions").json()["sessions"]
    row = next(r for r in rows if r["video_id"] == VIDEO)
    assert row["hands"] == 3 and row["flagged"] == 2
    assert abs(row["flagged_pct"] - 200 / 3) < 0.01
    # Named by stakes and tables -- the fields the UI titles a session with.
    assert row["stakes"] == [{"sb": 0.25, "bb": 0.5, "ante": 0.1}]
    assert row["tables"] == 1 and row["table_sessions"] == 1

    body = client.get(f"/api/sessions/{VIDEO}").json()
    assert body["total"] == 3
    assert any(h["board"] == "3c Kc 8d" for h in body["hands"])
    assert body["tables"][0]["table_no"] == "17"
    # Hero is excluded from the session's opponent list; it is not an opponent.
    assert all(p["display_name"] != "Zayveapoker_777" for p in body["players"])

    n = lambda v: len(client.get(f"/api/sessions/{VIDEO}?validity={v}").json()["hands"])
    assert (n("ok"), n("partial"), n("all")) == (1, 2, 3)

    hand = client.get("/api/hands/hand000000000000").json()
    assert "NLHA Purple 17" in hand["text"] and "9-max" in hand["text"]

    assert client.get("/api/hands/nope").status_code == 404
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.get("/api/nope").status_code == 404
    print("api                      ok (sessions, hands, filters, 404s)")


def test_the_spa_serves_its_own_routes():
    """A reload on /opponents must not 404: the router is in the browser, so
    any non-API path has to come back as the app itself."""
    client = TestClient(appmod.app)
    for path in ("/", "/opponents", "/me", "/settings", "/session/whatever",
                 "/opponent/abc"):
        r = client.get(path)
        assert r.status_code == 200, (path, r.status_code)
        assert "text/html" in r.headers["content-type"], path
    print("spa routing              ok (deep links come back as the app)")


def test_a_session_from_the_cli_has_no_recording_and_still_lists():
    """A video row built by `railbird load` has no path -- _load_hand knows
    only the video_id. It must still appear, or parsing on the CLI and
    browsing in the web app cannot be combined.
    """
    conn = connect(appmod.paths.db)
    conn.execute("INSERT OR REPLACE INTO videos (video_id, status, parser_version)"
                 " VALUES ('novideo', 'done', 'v1-0')")
    conn.commit()
    conn.close()

    client = TestClient(appmod.app)
    rows = client.get("/api/sessions").json()["sessions"]
    row = next(r for r in rows if r["video_id"] == "novideo")
    # No start time and no recording: the UI falls back to the ingest time
    # rather than inventing a date.
    assert row["started_at"] is None and row["created_at"]
    assert client.get("/api/sessions/novideo").status_code == 200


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

    body = client.get("/api/hands/hand000000000000").json()
    crops = {e["path"] for e in body["evidence"]}
    assert name in crops, "crop not listed on the hand"
    assert any(e["read"] == "Zayveapoker_777" for e in body["evidence"]), \
        "read value not returned beside the crop"

    got = client.get(f"/evidence/{name}")
    assert got.status_code == 200 and got.headers["content-type"] == "image/png"

    # Only the basename is honoured, and the result must sit under evidence/.
    # Some of these the HTTP client normalises away before they reach the
    # route, so the status alone proves nothing -- what matters is that no
    # response ever carries the database. SQLite files start with a known
    # magic string, which is a cheap way to assert exactly that.
    for bad in ("../railbird.db", "..%2f..%2frailbird.db", "/etc/passwd",
                "....//railbird.db", "%2e%2e%2frailbird.db"):
        r = client.get(f"/evidence/{bad}")
        assert not r.content.startswith(b"SQLite format"), bad
        assert b"root:" not in r.content[:200], bad
    assert client.get("/evidence/nope.png").status_code == 404
    print("evidence crops           ok (linked, served, contained)")


def test_the_spa_catch_all_cannot_serve_files_outside_the_build():
    """The catch-all hands back index.html for unknown paths, which means it
    is reachable with any path at all -- so it has to prove each candidate is
    inside web/dist before serving it, exactly as the evidence route does."""
    client = TestClient(appmod.app)
    for bad in ("../../railbird/db/schema.sql", "..%2f..%2fpyproject.toml",
                "%2e%2e%2f%2e%2e%2fCLAUDE.md", "../../../etc/passwd"):
        r = client.get(f"/{bad}")
        assert r.status_code == 200          # the app itself, or the no-build page
        assert b"CREATE TABLE" not in r.content, bad
        assert b"[project]" not in r.content, bad
        assert b"root:" not in r.content[:200], bad
    print("spa containment          ok (never serves outside web/dist)")


def test_upload_always_links_opponents():
    """There is no way to ingest without identity resolution any more.

    The UI used to carry a checkbox for it. It was decorative when off -- a
    browser omits an unchecked checkbox, so the field arrived missing and the
    server default (True) applied -- and even once that was fixed the promise
    did not hold, because linking is corpus-wide: the NEXT ingest re-resolves
    every artifact and relinks the recording anyway.

    So the form field is gone rather than fixed, and this pins that the upload
    path links regardless of what a caller tries to send.
    """
    seen = {}
    real_start, real_register = appmod.start, appmod.register
    appmod.start = lambda paths, vid, path, **kw: seen.update(kw)
    appmod.register = lambda paths, p: "vid"
    try:
        client = TestClient(appmod.app)
        blob = ("clip.mov", b"not really a video", "video/quicktime")
        for extra in ({}, {"link_players": "false"}, {"link_players": "true"}):
            seen.clear()
            r = client.post("/api/upload", files={"files": blob},
                            data={"fps": "1", **extra})
            # Pinned, because the field name is the whole test: posted under
            # the old singular "file" this 422s, `seen` stays empty and the
            # assertion below passes without the handler ever running.
            assert r.status_code == 200, (r.status_code, r.text)
            assert "link_players" not in seen, \
                f"upload still forwards a link setting: {seen}"
        # The seam is still reachable where it belongs: the library default.
        import inspect
        from railbird.pipeline import parse
        assert inspect.signature(parse).parameters["link_players"].default is True
        from railbird.cli import build_parser
        assert build_parser().parse_args(
            ["parse", "x.mov"]).no_link is False
        assert build_parser().parse_args(
            ["parse", "x.mov", "--no-link"]).no_link is True
    finally:
        appmod.start, appmod.register = real_start, real_register
    print("link toggle              ok (gone from the UI, kept in the library)")


def test_opponent_api():
    """[REGISTRY SEAM.] Search by a raw read, and a profile that carries its
    own denominators."""
    _seed()
    client = TestClient(appmod.app)
    found = client.get("/api/opponents").json()
    assert found["linked"] == 2             # hero and one opponent
    assert len(found["players"]) == 2

    # Findable by a raw read as well as by the resolved name.
    assert len(client.get("/api/opponents?q=Stepanyan").json()["players"]) == 1
    assert client.get("/api/opponents?q=zzzznope").json()["players"] == []

    pid = next(p["player_id"] for p in found["players"] if not p["is_hero"])
    body = client.get(f"/api/opponents/{pid}").json()
    assert body["player"]["hands"] == 3
    assert body["player"]["hands_ok"] == 1   # flagged counted, not dropped
    assert body["player"]["flagged"] == 2
    assert body["sessions"] and body["player"]["aliases"]
    assert client.get("/api/opponents/0000000000000000").status_code == 404
    print("opponent api             ok (alias search, denominators)")


def test_hero_api():
    """NOT the seam: the hero's battery is keyed on `hands.hero_seat`, so it
    answers without a player_id anywhere in the request."""
    _seed()
    client = TestClient(appmod.app)
    body = client.get("/api/hero").json()
    st = body["stats"]
    assert st["hands"]["total"] == 3 and st["hands"]["ok"] == 1
    assert st["excluded"]["flagged"] == 2   # counted, not dropped
    # The seeded seats carry no `dealt_in`, so nothing is dealt in as far as
    # the flags are concerned and the battery correctly scores nobody. That is
    # the point of asserting it: `dealt` is 0 and the hands are still
    # accounted for above rather than missing.
    assert st["dealt"] == 0
    assert st["hands"]["hero_located"] == 1
    assert [v["video_id"] for v in body["sessions"]] == [VIDEO]
    # One recording's worth on its own, and a size the corpus does not hold.
    one = client.get(f"/api/hero?video_id={VIDEO}").json()["stats"]
    assert one["hands"]["total"] == 3 and one["video_id"] == VIDEO
    assert client.get("/api/hero?video_id=nope").status_code == 404
    assert client.get("/api/hero?max_seats=99").status_code == 400
    print("hero api                 ok (no player_id in the request)")


def test_a_running_job_reports_elapsed_and_a_stall():
    """"Running" alone cannot answer "why is this taking so long".

    The worker is a daemon thread driving a process pool, so a job can stop
    dead -- the pool breaks, or the server exits -- while the row still says
    'running'. In the browser that is indistinguishable from a slow parse.
    The heartbeat is what separates them, so it is pinned here.
    """
    from railbird.db.queries import STALL_AFTER_S, sessions

    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, status, progress, created_at, heartbeat_at)
           VALUES ('livejob', 'running', 0.25,
                   datetime('now', '-100 seconds'),
                   datetime('now', '-2 seconds'))""")
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, status, progress, created_at, heartbeat_at)
           VALUES ('deadjob', 'running', 0.25,
                   datetime('now', ?), datetime('now', ?))""",
        (f"-{STALL_AFTER_S * 4} seconds", f"-{STALL_AFTER_S * 3} seconds"))
    conn.commit()
    rows = {r["video_id"]: r for r in sessions(conn)}
    conn.close()

    live = rows["livejob"]
    assert live["stalled"] is False
    assert 90 <= live["elapsed_s"] <= 130, live["elapsed_s"]
    # A quarter done after ~100s has about 300s left; the estimate is
    # extrapolated, not stored, so it only has to be in the right place.
    assert 240 <= live["eta_s"] <= 380, live["eta_s"]

    dead = rows["deadjob"]
    assert dead["stalled"] is True, "a job with no heartbeat still looks healthy"
    assert dead["eta_s"] is None, "a stalled job must not promise a finish time"

    # A finished job is never described as stalled, however old it is.
    done = next(r for r in rows.values() if r["status"] == "done")
    assert done["stalled"] is False and done["eta_s"] is None
    print("ingest liveness          ok (elapsed, eta, stall)")


def test_the_orphan_sweep_takes_the_dead_and_leaves_the_living():
    """A daemon thread cannot survive the server exiting, so nothing will ever
    update its row again; left alone it shows a progress bar for ever. But the
    sweep used to fail EVERY running and pending row at import of server.app,
    and that cost real work on the user's machine:

      * `railbird ingest` runs in its own process and does not watch the web
        server, so starting the server under a live batch marked the batch
        failed with "the server stopped while this was parsing" -- false, and
        the parse carried on and finished anyway;
      * queuing 23 recordings from the ingest page and restarting the server
        failed all 23 at 0% with "nothing was kept", when none had started.

    The heartbeat tells the three cases apart, and it was already being
    written on every progress tick.
    """
    from railbird.db.queries import STALL_AFTER_S
    from server.jobs import abandon_orphans

    conn = connect(appmod.paths.db)
    # Dead: started, and silent for longer than a job is allowed to be.
    conn.execute(
        "INSERT OR REPLACE INTO videos (video_id, status, progress,"
        " run_started_at, heartbeat_at) VALUES ('orphan','running',0.4,"
        " datetime('now','-1 hour'), datetime('now',?))",
        (f"-{STALL_AFTER_S + 60} seconds",))
    # Alive: another process is parsing this right now. Not ours to fail.
    conn.execute(
        "INSERT OR REPLACE INTO videos (video_id, status, progress,"
        " run_started_at, heartbeat_at) VALUES ('live','running',0.4,"
        " datetime('now','-1 hour'), datetime('now'))")
    # Queued and never started: waiting, not lost.
    conn.execute("INSERT OR REPLACE INTO videos (video_id, status, progress)"
                 " VALUES ('queued', 'pending', 0.0)")
    conn.commit(); conn.close()

    abandon_orphans(appmod.paths)
    conn = connect(appmod.paths.db)
    rows = dict(conn.execute(
        "SELECT video_id, status FROM videos"
        " WHERE video_id IN ('orphan','live','queued')"))
    err = conn.execute(
        "SELECT error FROM videos WHERE video_id='orphan'").fetchone()[0]
    conn.execute("DELETE FROM videos WHERE video_id IN"
                 " ('orphan','live','queued')")
    conn.commit(); conn.close()
    assert rows == {"orphan": "failed", "live": "running",
                    "queued": "pending"}, rows
    assert "again" in err, "the row must say what to do about it"
    print("orphan sweep             ok (dead only; a live batch survives)")


def test_reingest_reparses_in_place_at_the_one_rate():
    """Re-parsing is the normal path, not a recovery step: the CV keeps
    improving and the artifact is regenerated from scratch each time.

    It must overwrite the SAME session -- video_id is content-addressed, so a
    recording that is parsed five times is one session, not five -- and it
    must offer no rate to choose. A frame index counts SAMPLED frames, so one
    rate everywhere is what makes two parses of one recording comparable; a
    request naming a rate is ignored rather than honoured.
    """
    _seed()
    seen = {}
    real_start = appmod.start
    appmod.start = lambda paths, vid, path, **kw: seen.update(kw, video_id=vid,
                                                              path=str(path))
    try:
        client = TestClient(appmod.app)
        movie = appmod.paths.uploads / "reparse.mov"
        movie.write_bytes(b"not really a video")
        conn = connect(appmod.paths.db)
        conn.execute("UPDATE videos SET path=?, status='done', sample_fps=2.0"
                     " WHERE video_id=?", (str(movie), VIDEO))
        conn.commit(); conn.close()

        body = client.post(f"/api/sessions/{VIDEO}/reingest").json()
        assert body["video_id"] == VIDEO, "re-ingest must not mint a new session"
        assert "fps" not in seen, f"re-ingest must not pass a rate: {seen}"
        assert body["fps"] == INGEST_FPS, body
        assert seen["path"] == str(movie)

        seen.clear()
        client.post(f"/api/sessions/{VIDEO}/reingest", data={"fps": "4"})
        assert "fps" not in seen, "a rate in the request must be ignored"

        # Re-parsing reads the pixels again, so it needs the recording. The
        # artifact alone cannot stand in for it.
        conn = connect(appmod.paths.db)
        conn.execute("UPDATE videos SET path=NULL WHERE video_id=?", (VIDEO,))
        conn.commit(); conn.close()
        r = client.post(f"/api/sessions/{VIDEO}/reingest")
        assert r.status_code == 409 and "CLI" in r.json()["detail"]

        conn = connect(appmod.paths.db)
        conn.execute("UPDATE videos SET path=?, status='running' WHERE video_id=?",
                     (str(movie), VIDEO))
        conn.commit(); conn.close()
        assert client.post(f"/api/sessions/{VIDEO}/reingest").status_code == 409
        assert client.post("/api/sessions/nope/reingest").status_code == 404
    finally:
        appmod.start = real_start
    print("re-ingest                ok (same session, same rate)")


def test_reset_refuses_while_a_parse_is_running():
    """Reset deletes the database and the recordings. A worker holds its own
    handles, so doing that underneath it does not stop it -- it goes on
    writing into an unlinked inode and the job neither finishes nor fails.
    A thread cannot be interrupted from here, so the only safe answer is to
    refuse to start.
    """
    client = TestClient(appmod.app)
    conn = connect(appmod.paths.db)
    conn.execute("INSERT OR REPLACE INTO videos (video_id, status) "
                 "VALUES ('inflight', 'running')")
    conn.commit(); conn.close()

    r = client.post("/api/settings/reset", data={"confirm": "RESET"})
    assert r.status_code == 409, "reset deleted files out from under a parse"
    assert "parsing" in r.json()["detail"]
    assert appmod.paths.db.is_file(), "the database was deleted anyway"

    # Clear EVERY in-flight row, not just this one: an earlier test may have
    # left its own, and the guard counts all of them.
    conn = connect(appmod.paths.db)
    conn.execute("UPDATE videos SET status='done' "
                 "WHERE status IN ('running','pending')")
    conn.commit(); conn.close()
    assert client.post("/api/settings/reset",
                       data={"confirm": "RESET"}).status_code == 200
    print("reset guard              ok (never deletes under a live parse)")


def test_tables_counts_what_was_open_at_once_not_what_was_played():
    """"5 tables" for a session only ever four-handed on screen is a lie.

    Distinct tables and table sessions are both real and both bigger than the
    number of windows open: changing tables adds a distinct table, and leaving
    one and rejoining it adds a table session. Neither is what multi-tabling
    means, so the headline is the count held for the LONGEST.

    Max would be wrong too, and this is the case that forces it: when a table
    is changed, the new one can open a frame before the old one closes, and a
    maximum would report one too many for ever after.
    """
    from railbird.db.queries import _tables_at_once

    # Four steady tables; the fifth replaces one, overlapping by two frames.
    steady = [(0, 999), (0, 999), (0, 999), (0, 500)]
    handover = steady + [(499, 999)]
    assert _tables_at_once(handover) == 4, "a handover must not read as five"
    assert _tables_at_once(steady) == 4

    # A table left and rejoined is two spans and still one table on screen.
    assert _tables_at_once([(0, 100), (200, 300)]) == 1
    assert _tables_at_once([]) is None
    assert _tables_at_once([(None, None)]) is None

    # Genuinely six-tabling reads as six.
    assert _tables_at_once([(0, 900)] * 6) == 6
    print("tables at once           ok (handover is not a fifth table)")


def test_a_parse_that_never_saw_a_table_is_a_failure_not_an_empty_success():
    """Zero windows across a whole recording must not report `done`.

    This is the exact shape of a bug that shipped: two 1440x1050 recordings
    parsed end to end without error, wrote empty artifacts and showed a green
    `done` pill against zero hands. Every layer agreed it had worked. The only
    way to tell was to notice that a 28-minute session had no hands in it.
    """
    import railbird.video as videomod
    from railbird import pipeline
    from server import jobs

    sha = "notables00000001" + "0" * 48
    vid = sha[:16]                       # video_id is content-addressed
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s, status, progress)
           VALUES (?,?,?,?,?,?,?,'pending',0.0)""",
        (vid, "/tmp/blank.mov", sha, 1440, 1050, 55.5, 1689.0))
    conn.commit()
    conn.close()

    info = videomod.VideoInfo(
        path="/tmp/blank.mov", sha256=sha, width=1440, height=1050,
        fps=55.5, duration=1689.0)
    empty = pipeline.ParseResult(video=info, sessions=[], hands=[],
                                 frames_read=1689, frames_with_tables=0)
    assert empty.saw_no_tables, "1689 frames, no tables: that is a failed parse"

    real_parse = jobs.parse
    jobs.parse = lambda *a, **kw: empty
    try:
        jobs.run(appmod.paths, vid, Path("/tmp/blank.mov"))
    finally:
        jobs.parse = real_parse

    conn = connect(appmod.paths.db)
    status, error = conn.execute(
        "SELECT status, error FROM videos WHERE video_id=?", (vid,)).fetchone()
    conn.execute("DELETE FROM videos WHERE video_id=?", (vid,))
    conn.commit()
    conn.close()
    assert status == "failed", f"tableless parse reported {status!r}"
    # A person reads this in a browser, so it says what happened, not a stack.
    assert "Traceback" not in error, error
    assert "1689" in error and "1440x1050" in error, error
    assert "traffic-light" in error, error

    # And a parse that DID see tables is untouched by the new check.
    ok = pipeline.ParseResult(video=info, sessions=[], hands=[],
                              frames_read=1689, frames_with_tables=1200)
    assert not ok.saw_no_tables
    print("tableless parse          ok (fails loudly, readable reason)")


def test_a_long_tail_phase_is_named_and_not_called_a_stall():
    """Frame reading is one stage of five; the rest must still report life.

    What shipped: the bar reached 100%, then the evidence pass re-decoded the
    whole video for minutes with no heartbeat, and the UI called a working job
    `stalled`. The elapsed clock was wrong too -- it ran from created_at, so a
    re-ingest of an hours-old upload opened at "1h 10m elapsed" and
    extrapolated an ETA from time never spent parsing.
    """
    import time

    from railbird import pipeline
    from railbird.db import queries
    from server import jobs

    sha = "phases0000000001" + "0" * 48
    vid = sha[:16]
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s,
            status, progress, created_at)
           VALUES (?,?,?,?,?,?,?,'pending',0.0,datetime('now','-3 hours'))""",
        (vid, "/tmp/p.mov", sha, 2346, 1736, 57.6, 60.0))
    conn.commit()
    conn.close()

    info = __import__("railbird.video", fromlist=["x"]).VideoInfo(
        path="/tmp/p.mov", sha256=sha, width=2346, height=1736,
        fps=57.6, duration=60.0)
    seen, snap = [], {}

    def fake_parse(*a, on_phase=None, **kw):
        for name in ("reading frames", "tracking hands",
                     "saving evidence crops (3/9)"):
            on_phase(name)
            seen.append(name)
            time.sleep(0.01)
        # Mid-parse the row must name the phase and look alive, not stalled.
        c = connect(appmod.paths.db)
        snap.update(dict(c.execute(
            "SELECT phase, run_started_at, created_at FROM videos"
            " WHERE video_id=?", (vid,)).fetchone()))
        row = [r for r in queries.sessions(c) if r["video_id"] == vid][0]
        snap["elapsed_s"], snap["stalled"] = row["elapsed_s"], row["stalled"]
        c.close()
        return pipeline.ParseResult(video=info, sessions=[], hands=[],
                                    frames_read=60, frames_with_tables=60)

    real = jobs.parse
    jobs.parse = fake_parse
    try:
        jobs.run(appmod.paths, vid, Path("/tmp/p.mov"))
    finally:
        jobs.parse = real

    conn = connect(appmod.paths.db)
    final = dict(conn.execute(
        "SELECT status, phase FROM videos WHERE video_id=?", (vid,)).fetchone())
    conn.execute("DELETE FROM videos WHERE video_id=?", (vid,))
    conn.commit()
    conn.close()

    assert seen, "parse was never handed an on_phase callback"
    # The phase reached the row, and the row did not read as dead.
    assert snap["phase"] == "saving evidence crops (3/9)", snap
    assert snap["stalled"] is False, snap
    # Elapsed is measured from THIS run, not from the three-hour-old upload.
    assert snap["run_started_at"] is not None
    assert snap["elapsed_s"] < 60, \
        f"elapsed {snap['elapsed_s']}s counts from created_at, not the run"
    # A finished job carries no phase.
    assert final["status"] == "done" and final["phase"] is None, final
    print("ingest phase reporting  ok (named, alive, run-relative clock)")


def test_ingests_run_one_at_a_time():
    """Two parses at once oversubscribe the box and fight over one SQLite file.

    Measured at load average 26 with two running, both re-decoding their video
    for the evidence pass. The work is already parallel inside a single parse,
    so serialising costs no throughput.
    """
    import threading
    import time

    from server import jobs

    order, running = [], []
    gate = threading.Event()

    def fake_run(paths, video_id, video_path, **kw):
        running.append(video_id)
        order.append(("enter", video_id))
        assert len(running) == 1, f"two parses ran at once: {running}"
        gate.wait(2.0)
        running.remove(video_id)
        order.append(("exit", video_id))

    conn = connect(appmod.paths.db)
    for vid in ("aaaa", "bbbb"):
        conn.execute(
            "INSERT OR REPLACE INTO videos (video_id, status, progress)"
            " VALUES (?, 'done', 1.0)", (vid,))
    conn.commit()
    conn.close()

    real = jobs.run
    jobs.run = fake_run
    try:
        a = jobs.start(appmod.paths, "aaaa", Path("/tmp/a.mov"))
        b = jobs.start(appmod.paths, "bbbb", Path("/tmp/b.mov"))
        time.sleep(0.25)
        assert len(running) == 1, f"both started: {running}"
        # The one still waiting must not advertise its PREVIOUS run's success.
        conn = connect(appmod.paths.db)
        states = dict(conn.execute(
            "SELECT video_id, status FROM videos WHERE video_id IN ('aaaa','bbbb')"
        ).fetchall())
        conn.close()
        assert set(states.values()) <= {"pending"}, \
            f"a queued re-ingest still reads as its old run: {states}"
        gate.set()
        a.join(3.0)
        b.join(3.0)
    finally:
        jobs.run = real
    assert len(order) == 4, order
    # Whichever went first, it finished before the other began.
    assert order[1][0] == "exit" and order[1][1] == order[0][1], order
    conn = connect(appmod.paths.db)
    conn.execute("DELETE FROM videos WHERE video_id IN ('aaaa','bbbb')")
    conn.commit(); conn.close()
    print("ingest serialisation     ok (second waits for the first)")


def test_several_recordings_can_be_ingested_at_once():
    """A sitting is several QuickTime files, and they should queue together.

    `jobs.start` already serialises, so the only thing missing was being able
    to hand it more than one -- uploading singly meant waiting out each parse
    before starting the next.
    """
    queued = []
    real_start, real_register = appmod.start, appmod.register
    appmod.start = lambda paths, vid, path, **kw: queued.append(vid)
    appmod.register = lambda paths, p: f"vid-{p.name}"
    try:
        client = TestClient(appmod.app)
        r = client.post("/api/upload", files=[
            ("files", ("a.mov", b"x", "video/quicktime")),
            ("files", ("b.mov", b"y", "video/quicktime")),
            ("files", ("c.mov", b"z", "video/quicktime")),
        ])
        assert r.status_code == 200, r.text
        body = r.json()
        assert [v["filename"] for v in body["videos"]] == ["a.mov", "b.mov", "c.mov"]
        assert queued == ["vid-a.mov", "vid-b.mov", "vid-c.mov"], queued
        # A single-file caller still reads its id where it always did.
        assert body["video_id"] == "vid-a.mov"
    finally:
        appmod.start, appmod.register = real_start, real_register
    print("multi-upload             ok (3 queued in one request)")


def test_one_unreadable_recording_does_not_sink_the_batch():
    """A batch that fails whole on one bad file is worse than no batch: the
    caller cannot tell which file was bad, and loses the good ones too."""
    from railbird.video import VideoError

    queued = []
    real_start, real_register = appmod.start, appmod.register

    def fake_register(paths, p):
        if p.name == "bad.mov":
            raise VideoError("moov atom not found")
        return f"vid-{p.name}"

    appmod.start = lambda paths, vid, path, **kw: queued.append(vid)
    appmod.register = fake_register
    try:
        client = TestClient(appmod.app)
        r = client.post("/api/upload", files=[
            ("files", ("good.mov", b"x", "video/quicktime")),
            ("files", ("bad.mov", b"y", "video/quicktime")),
        ])
        assert r.status_code == 200, r.text
        body = r.json()
        assert queued == ["vid-good.mov"], queued
        assert [x["filename"] for x in body["rejected"]] == ["bad.mov"]
        assert "moov atom" in body["rejected"][0]["error"]
        # The rejected upload must not be left lying in the uploads directory.
        assert not (appmod.paths.uploads / "bad.mov").exists()

        # But a batch where NOTHING queued is a failed request, not a 200
        # with an empty list -- that would read as success to a caller.
        queued.clear()
        r = client.post("/api/upload", files=[
            ("files", ("bad.mov", b"y", "video/quicktime"))])
        assert r.status_code == 400, (r.status_code, r.text)
    finally:
        appmod.start, appmod.register = real_start, real_register
    print("partial batch failure    ok (good queued, bad reported)")


def test_a_derived_table_that_drifted_is_rebuilt_not_migrated():
    """CREATE TABLE IF NOT EXISTS is silent about a table that already exists
    with the wrong columns, so an older database keeps the old shape and every
    INSERT naming a new column fails.

    Derived tables are dropped and recreated rather than altered, which is how
    CLAUDE.md's "rebuild from JSONL instead" is actually carried out. User data
    must survive it untouched.
    """
    import sqlite3, tempfile
    from pathlib import Path
    from railbird.db.load import connect

    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "t.db"
        conn = connect(db)
        conn.execute("INSERT INTO players (player_id) VALUES ('p')")
        conn.execute("INSERT INTO notes (player_id, body) VALUES ('p','keep me')")
        conn.commit()
        # Drop a column the way an older build would have had it.
        conn.execute("DROP TABLE occlusions")
        conn.execute("""CREATE TABLE occlusions (
            hand_id TEXT, frame_start INTEGER, frame_end INTEGER,
            region TEXT, cause TEXT, cost TEXT)""")
        conn.commit()
        conn.close()

        conn = connect(db)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(occlusions)")}
        assert "breaks" in cols, cols
        kept = conn.execute("SELECT body FROM notes").fetchall()
        assert [r["body"] for r in kept] == ["keep me"], \
            "user-authored notes must survive a derived-table rebuild"
        conn.close()
    print("schema drift             ok (derived dropped, user data kept)")


def test_api_shape_is_not_behind_the_registry_seam():
    """Pot shape over hands rather than players, so no player_id appears in
    it and it answers with identity resolution off.

    The seed's hands have no commitments, which is the point of the second
    assertion: the endpoint reports the hands it could not shape under the
    gate that refused them instead of returning a shorter list of shapes.
    """
    _seed()
    client = TestClient(appmod.app)

    body = client.get("/api/shape").json()
    s = body["shape"]
    # One clean hand in the seed; the two flagged ones are excluded, as
    # everywhere else in the battery.
    assert s["hands"]["ok"] == 1
    assert s["hands"]["shaped"] == 0
    assert s["hands"]["unshaped"] == [
        {"reason": "the stack channel could not run on this hand", "n": 1}]
    # The board columns are gated on nothing, so they are filled anyway.
    flop = next(x for x in s["streets"]["stats"] if x["key"] == "reached_flop")
    assert (flop["k"], flop["n"]) == (1, 1)
    assert s["pot"]["overall"]["median"] == 10.0
    assert "player_id" not in client.get("/api/shape").text

    assert client.get(f"/api/shape?video_id={VIDEO}").json()["shape"]["hands"]["ok"] == 1
    assert client.get("/api/shape?video_id=nope").status_code == 404
    print("api shape                ok (hand-level, no registry, gates counted)")


def test_an_upload_too_big_to_parse_says_what_to_do_instead():
    """Twenty-three recordings chosen at once came back as "There was an
    error parsing the body" and ingested nothing: the multipart parser gives
    up before the handler runs, so none of its per-file reporting happens.
    The answer is not a smaller batch -- the files are already on the disk
    the data directory is on -- so the error has to say so.

    Driven through the real request path on purpose. The first attempt at
    this registered a MultiPartException handler and asserted it existed,
    which proved nothing: FastAPI catches everything raised while it parses a
    body and re-raises HTTPException(400, "There was an error parsing the
    body"), so that handler never ran and the opaque message survived.
    """
    client = TestClient(appmod.app)
    # A body the multipart parser refuses outright. Any failure while the
    # body is read lands in the same place, whatever the cause -- what
    # matters is that the person reading the browser is told what to do.
    r = client.post("/api/upload", content=b"not a multipart body",
                    headers={"Content-Type": "multipart/form-data"})
    assert r.status_code != 200, r.text
    detail = r.json()["detail"]
    assert "parsing the body" not in detail, \
        f"the opaque message reached the browser: {detail!r}"
    assert "railbird ingest" in detail and "Already on this machine" in detail
    print("upload too large         ok (says what to do, through the stack)")


def test_an_ordinary_error_still_reads_as_itself():
    """Catching the body-parse 400 means owning every HTTPException, so the
    rest of the API's messages must come through untouched."""
    client = TestClient(appmod.app)
    r = client.post("/api/settings/reset", data={"confirm": "no"})
    assert r.status_code == 400
    assert r.json()["detail"] == "type RESET to confirm"
    assert client.get("/api/sessions/nope").json()["detail"] == "no such session"
    print("error passthrough        ok (only the body-parse 400 is rewritten)")


def test_recordings_already_on_disk_ingest_without_being_copied():
    """The fix for a sitting: a path, not a browser copy.

    An upload moves tens of gigabytes from one folder to another on the same
    machine before the first frame is read. Here nothing is copied -- the
    files are registered where they sit -- so the uploads directory stays
    empty and the parses queue immediately.
    """
    queued = []
    real_start, real_register = appmod.start, appmod.register
    appmod.start = lambda paths, vid, path, **kw: queued.append((vid, kw))
    appmod.register = lambda paths, p: f"vid-{p.name}"
    before = sorted(x.name for x in appmod.paths.uploads.iterdir())
    try:
        client = TestClient(appmod.app)
        folder = Path(tempfile.mkdtemp(prefix="railbird-footage-"))
        for name in ("b.mov", "a.mov", "notes.txt"):
            (folder / name).write_bytes(b"x")

        r = client.post("/api/ingest-path", data={"path": str(folder)})
        assert r.status_code == 200, r.text
        # Sorted, and the .txt is not a recording.
        assert [v["filename"] for v in r.json()["videos"]] == ["a.mov", "b.mov"]
        assert [v for v, _ in queued] == ["vid-a.mov", "vid-b.mov"], queued
        # Resumable, as the CLI is: a parse killed partway costs the
        # remainder rather than the whole recording.
        assert all(kw.get("resume") for _, kw in queued), queued
        # The point of the whole endpoint: nothing was copied.
        assert sorted(x.name for x in appmod.paths.uploads.iterdir()) == before
        # Registered where it sits, not under the data directory.
        assert r.json()["videos"][0]["path"] == str(folder / "a.mov")

        queued.clear()
        r = client.post("/api/ingest-path", data={"path": str(folder / "a.mov")})
        assert r.status_code == 200 and len(r.json()["videos"]) == 1

        for bad, code in ((str(folder / "nope.mov"), 404),
                          ("Movies/footage", 400),   # relative to what?
                          ("   ", 400)):
            assert client.post("/api/ingest-path",
                               data={"path": bad}).status_code == code, bad
        # A folder with no recordings in it is a mistake worth naming.
        empty = Path(tempfile.mkdtemp(prefix="railbird-empty-"))
        r = client.post("/api/ingest-path", data={"path": str(empty)})
        assert r.status_code == 400 and "no recordings" in r.json()["detail"]
    finally:
        appmod.start, appmod.register = real_start, real_register
    print("ingest in place          ok (queued, nothing copied, resumable)")


def test_one_unreadable_recording_does_not_sink_an_in_place_batch():
    """Same contract as the upload route: the readable ones still go."""
    from railbird.video import VideoError

    queued = []
    real_start, real_register = appmod.start, appmod.register

    def fake_register(paths, p):
        if p.name == "bad.mov":
            raise VideoError("moov atom not found")
        return f"vid-{p.name}"

    appmod.start = lambda paths, vid, path, **kw: queued.append(vid)
    appmod.register = fake_register
    try:
        client = TestClient(appmod.app)
        folder = Path(tempfile.mkdtemp(prefix="railbird-mixed-"))
        for name in ("bad.mov", "good.mov"):
            (folder / name).write_bytes(b"x")
        r = client.post("/api/ingest-path", data={"path": str(folder)})
        assert r.status_code == 200, r.text
        assert queued == ["vid-good.mov"], queued
        assert [x["filename"] for x in r.json()["rejected"]] == ["bad.mov"]

        # Nothing readable at all is a failed request, not an empty success.
        only_bad = Path(tempfile.mkdtemp(prefix="railbird-bad-"))
        (only_bad / "bad.mov").write_bytes(b"x")
        r = client.post("/api/ingest-path", data={"path": str(only_bad)})
        assert r.status_code == 400 and "moov atom" in r.json()["detail"]
    finally:
        appmod.start, appmod.register = real_start, real_register
    print("in-place partial failure ok (good queued, bad reported)")


def test_a_terminal_ingest_is_told_about_progress_the_row_throttles():
    """Why `railbird ingest` looked hung.

    Progress lives on the `videos` row, which is where the web page reads it
    and is invisible to a terminal. So the CLI printed one heading per
    recording and then nothing for the three hours per hour of footage the
    parse takes -- identical to a hang, which is what the user reported. The
    row is written at most once per PROGRESS_EVERY; the echo must not inherit
    that limit, or the bar would stutter.
    """
    from railbird import pipeline
    from server import jobs

    sha = "echoes0000000001" + "0" * 48
    vid = sha[:16]
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s,
            status, progress, created_at)
           VALUES (?,?,?,?,?,?,?,'pending',0.0,datetime('now'))""",
        (vid, "/tmp/e.mov", sha, 2346, 1736, 57.6, 60.0))
    conn.commit()
    conn.close()

    info = __import__("railbird.video", fromlist=["x"]).VideoInfo(
        path="/tmp/e.mov", sha256=sha, width=2346, height=1736,
        fps=57.6, duration=60.0)
    ticks, phases = [], []

    def fake_parse(*a, on_progress=None, on_phase=None, **kw):
        on_phase("reading frames")
        on_phase("reading frames")          # unchanged: echoed once
        for n in range(1, 6):
            on_progress(pipeline.ParseProgress(
                frames_done=n, frames_total=5, t_ms=n * 1000, tables_seen=1))
        on_phase("tracking hands")
        return pipeline.ParseResult(video=info, sessions=[], hands=[],
                                    frames_read=5, frames_with_tables=5)

    real = jobs.parse
    jobs.parse = fake_parse
    try:
        jobs.run(appmod.paths, vid, Path("/tmp/e.mov"),
                 echo_progress=ticks.append, echo_phase=phases.append)
    finally:
        jobs.parse = real
    conn = connect(appmod.paths.db)
    conn.execute("DELETE FROM videos WHERE video_id=?", (vid,))
    conn.commit()
    conn.close()

    assert [t.frames_done for t in ticks] == [1, 2, 3, 4, 5], ticks
    # The run's own post-parse phases come through too, which is the point:
    # the bar reaching 100% is not the end of the work.
    assert phases[:2] == ["reading frames", "tracking hands"], phases
    assert "reloading the corpus" in phases, phases
    assert len(phases) == len(set(phases)), phases
    print("ingest echo              ok (every tick, phases deduped)")


def test_a_queued_batch_pays_for_the_corpus_once(monkeypatch):
    """Not once per file, which is what made the Ingest page quadratic.

    `railbird ingest` says `reload_corpus=False` because it knows its own
    length; a batch queued from the browser has no such owner, so the default
    asks the queue. A job with others still pending defers and the last one
    standing pays -- the only pass whose answer survives, since it reads every
    artifact in out/ and supersedes each earlier one.
    """
    from railbird import pipeline
    from server import jobs
    import railbird.video as videomod

    passes = []
    ids = []
    conn = connect(appmod.paths.db)
    for n in range(3):
        sha = f"queue{n}" + "0" * 57
        ids.append(sha[:16])
        conn.execute(
            """INSERT OR REPLACE INTO videos
               (video_id, path, sha256, width, height, fps, duration_s,
                status, progress)
               VALUES (?,?,?,?,?,?,?,'pending',0.0)""",
            (sha[:16], f"/tmp/q{n}.mov", sha, 2346, 1736, 57.6, 60.0))
    conn.commit()
    conn.close()

    info = videomod.VideoInfo(path="/tmp/q.mov", sha256="q" * 64,
                              width=2346, height=1736, fps=57.6, duration=60.0)
    result = pipeline.ParseResult(video=info, sessions=[], hands=[],
                                  frames_read=60, frames_with_tables=60,
                                  players=[])
    monkeypatch.setattr(jobs, "parse", lambda *a, **kw: result)
    monkeypatch.setattr(jobs, "reload_whole_corpus",
                        lambda paths, conn, on_phase=None: passes.append(1))
    try:
        jobs.run(appmod.paths, ids[0], Path("/tmp/q0.mov"))
        assert passes == [], "two still queued, so this one must defer"
        jobs.run(appmod.paths, ids[1], Path("/tmp/q1.mov"))
        assert passes == [], "one still queued, so this one must defer"
        jobs.run(appmod.paths, ids[2], Path("/tmp/q2.mov"))
        assert len(passes) == 1, passes

        # An explicit batch runner says False and calls it itself, so no job
        # in its batch pays -- not even the last, whose queue is empty.
        passes.clear()
        for n, vid in enumerate(ids):
            jobs.run(appmod.paths, vid, Path(f"/tmp/q{n}.mov"),
                     reload_corpus=False)
        assert passes == [], passes
    finally:
        conn = connect(appmod.paths.db)
        for vid in ids:
            conn.execute("DELETE FROM videos WHERE video_id=?", (vid,))
        conn.commit()
        conn.close()
    print("queued batch             ok (3 recordings, 1 corpus pass)")


def test_a_failed_last_recording_still_links_what_the_queue_parsed(monkeypatch):
    """The corpus pass has to happen even when the job that owed it failed.

    Otherwise a queue whose final recording dies leaves every identity at the
    per-video scope -- the state corpus-wide resolution exists to replace --
    and nothing would ever revisit it.
    """
    from server import jobs

    passes = []
    sha = "lastfail" + "0" * 56
    vid = sha[:16]
    conn = connect(appmod.paths.db)
    conn.execute(
        """INSERT OR REPLACE INTO videos
           (video_id, path, sha256, width, height, fps, duration_s,
            status, progress)
           VALUES (?,?,?,?,?,?,?,'pending',0.0)""",
        (vid, "/tmp/lf.mov", sha, 2346, 1736, 57.6, 60.0))
    conn.commit()
    conn.close()

    def boom(*a, **kw):
        raise RuntimeError("ffmpeg died")

    monkeypatch.setattr(jobs, "parse", boom)
    monkeypatch.setattr(jobs, "reload_whole_corpus",
                        lambda paths, conn, on_phase=None: passes.append(1))
    jobs.run(appmod.paths, vid, Path("/tmp/lf.mov"))

    conn = connect(appmod.paths.db)
    status = conn.execute("SELECT status FROM videos WHERE video_id=?",
                          (vid,)).fetchone()[0]
    conn.execute("DELETE FROM videos WHERE video_id=?", (vid,))
    conn.commit()
    conn.close()
    assert status == "failed", status
    assert len(passes) == 1, passes
    print("corpus pass after a fail ok (the parse failed, the corpus linked)")


def test_rebuild_from_notes_replays_the_corpus_and_reloads_the_database():
    """The loop the user runs most: change how hands are worked out, see the
    numbers. A re-parse is hours of video; this is a gunzip, and it has only
    been reachable from the CLI.

    Driven through the route rather than the function, because the point is
    that the page can run it: the job is a thread, so what is pinned here is
    that it starts, finishes, and leaves hands in the database.
    """
    import time

    from railbird import replay
    from railbird.frame import FrameState, SeatState, TableState

    vid = "rebuildvideo01"
    seats = [SeatState(seat=i, anchor=(0.5, 0.9), name=n, name_text=n,
                       stack=100.0 - i, stack_text=f"{100 - i} BB",
                       is_hero=i == 0, is_dealer=i == 1, action=None,
                       has_cards=True)
             for i, n in enumerate(["hero", "villain", "third"])]
    states = [FrameState(frame_index=f, t_ms=f * 125, width=1436, height=1052,
                         tables=[TableState(
                             slot=0, bbox=(0, 0, 700, 500), clipped=(),
                             title_text="", table=TABLE, max_seats=9,
                             layout="", seats=seats,
                             board=["Ah", "Kd", "7c"] if f > 15 else [],
                             pot=4.5, dealer_seat=1)])
              for f in range(30)]
    replay.write_states(appmod.paths.out / f"{vid}.notes.jsonl.gz", states)
    client = TestClient(appmod.app)
    try:
        assert client.post("/api/rebuild").json()["state"] == "running"
        for _ in range(300):
            status = client.get("/api/rebuild").json()
            if status["state"] != "running":
                break
            time.sleep(0.1)
        assert status["state"] == "done", status
        assert status["total"] >= 1
        assert status["hands"] and status["hands"] > 0
        assert (appmod.paths.out / f"{vid}.jsonl").exists(), \
            "the artifact is rewritten, not only the database"
    finally:
        for p in appmod.paths.out.glob(f"{vid}.*"):
            p.unlink()


def test_the_fault_census_names_the_detector_and_lists_its_hands():
    """Which fault costs the most hands, and then those hands.

    The census existed only as `scripts/flag_census.py` over one recording's
    notes file at a time, while the app said `partial` and nothing more.
    Three things are pinned here: causes are collapsed to a KIND, so the seats
    and counts that make a cause useful on one hand stop fragmenting the
    count; a hand is counted once however many frames its fault spanned; and
    `?fault=` lists exactly the hands behind a row.
    """
    from railbird.db.load import connect
    from railbird.db.queries import fault_kind

    _seed()
    conn = connect(appmod.paths.db)
    conn.executemany(
        """INSERT INTO occlusions
           (hand_id, frame_start, frame_end, region, breaks, cause, cost)
           VALUES (?,?,?,?,?,?,?)""",
        [# Same detector, different particulars: one kind, two hands.
         ("hand000000000001", 10, 19, "hand", "identity",
          "seats present but unreadable: 3, 5", "who sat where"),
         ("hand000000000002", 20, 29, "hand", "identity",
          "seats present but unreadable: 7", "who sat where"),
         # Four hundred frames of one fault is still one hand.
         ("hand000000000002", 20, 420, "actions", "actions",
          "button seat never read", "the betting order"),
         # Reported blocked and read anyway: no tag, and it rides on the
         # clean hand without claiming to have cost it anything.
         ("hand000000000000", 0, 9, "seat:4", None, "mouse over the plate",
          None)])
    conn.commit()
    conn.close()

    client = TestClient(appmod.app)
    body = client.get(f"/api/sessions/{VIDEO}").json()
    census = {(f["kind"], f["breaks"]): f["hands"] for f in body["faults"]}
    assert census[("seats present but unreadable", "identity")] == 2
    assert census[("button seat never read", "actions")] == 1
    assert census[("mouse over the plate", "")] == 1
    assert body["hands_with_faults"] == 3
    # Worst first: that ordering is the whole point -- it says which detector
    # to fix next.
    assert body["faults"][0]["hands"] == 2
    # The full words of one hand's detector survive the collapse, so a
    # collapsed kind can still be read back as the detector wrote it.
    assert body["faults"][0]["example"].startswith(
        "seats present but unreadable: ")
    assert body["faults"][0]["cost"] == "who sat where"

    ids = lambda q: [h["hand_id"] for h in
                     client.get(f"/api/sessions/{VIDEO}?{q}").json()["hands"]]
    assert ids("fault=seats present but unreadable") == [
        "hand000000000001", "hand000000000002"]
    assert ids("fault=button seat never read") == ["hand000000000002"]
    # The two filters are independent and compose.
    assert ids("fault=button seat never read&validity=ok") == []
    assert ids("fault=no such detector") == []
    # A hand carries its own reasons, so the list says why without being
    # opened. The untagged one is not a reason the hand was flagged.
    hands = {h["hand_id"]: h for h in
             client.get(f"/api/sessions/{VIDEO}").json()["hands"]}
    assert [f["kind"] for f in hands["hand000000000000"]["faults"]] \
        == ["mouse over the plate"]
    assert all(f["breaks"] is None
               for f in hands["hand000000000000"]["faults"])

    assert fault_kind("the button settles in 2 places, so this is more than "
                      "one hand in one record") \
        == "the button settles in N places, so this is more than one hand in one record"
    assert fault_kind(None) == "unknown"
    print("fault census             ok (kinds collapse, per hand, filterable)")


def test_the_battery_payload_carries_no_prose():
    """Per-stat derivation notes do not go over the wire.

    They were ~96,000 characters over 149 rows and the page printed them
    under every number. Twice now a page without them has been reviewed as
    if they were still there, so this is the guard: the explanation lives in
    docs/stats.md, and only the tab-level note and the `blocked` reasons
    reach the client.
    """
    client = TestClient(appmod.app)
    stats = client.get("/api/hero").json()["stats"]
    for tab in stats["tabs"]:
        for s in tab["stats"]:
            assert "note" not in s, f"{s['key']} still ships its note"
        # What a reader needs to judge the number does travel with it.
        assert all({"k", "n", "readable"} <= set(s) for s in tab["stats"]
                   if s["kind"] == "rate")
    for b in stats["positions"]["buckets"]:
        for s in b["stats"]:
            assert "note" not in s
    print("battery payload          ok (no per-stat prose)")


def test_a_stale_front_end_rebuilds_itself():
    """web/dist is gitignored, so a pull leaves the served bundle behind.

    Only exercised as far as the decision: the build itself needs npm and
    an installed web/node_modules, and a checkout that has neither must get
    the instructions page rather than a multi-minute hang.
    """
    web = appmod.ROOT / "web"
    if not (web / "node_modules").is_dir():
        assert appmod.ensure_build() is None
        print("stale front end          ok (no node_modules, left alone)")
        return
    # Up to date already, or brought up to date: either way, no error, and
    # the bundle is no older than its source afterwards.
    assert appmod.ensure_build() is None
    assert (appmod.DIST / "index.html").stat().st_mtime \
        >= appmod._newest_source()
    print("stale front end          ok (rebuilt when older than web/src)")


def test_stat_hands_lists_the_hands_behind_a_number():
    """The list under a stat and the stat itself are the same query.

    They are built from one set of terms in `db/battery` for exactly this
    reason: a number whose hand list disagrees with it is worse than no
    hand list, because both look authoritative.
    """
    _seed()
    conn = connect(appmod.paths.db)
    # The seeded seats carry no dealt flag, so the battery scores nobody
    # until one row is made an observation (see test_hero_api).
    conn.execute("""UPDATE hand_player_stats
                       SET vpip_opp = 1, vpip = 1, position = 0
                     WHERE hand_id = 'hand000000000000' AND seat = 0""")
    conn.commit()
    conn.close()
    client = TestClient(appmod.app)

    body = client.get("/api/stat-hands/vpip").json()
    assert body["total"] == 1 and body["shown"] == 1
    row = body["hands"][0]
    assert row["hand_id"] == "hand000000000000" and row["k"] == 1 and row["n"] == 1
    assert row["position_label"] == "BTN"

    stats = {s["key"]: s for t in client.get("/api/hero").json()["stats"]["tabs"]
             for s in t["stats"]}
    assert stats["vpip"]["n"] == body["total"] == 1
    assert stats["vpip"]["k"] == row["k"]

    # One PT4 column, and a column this seat was never in.
    assert client.get("/api/stat-hands/vpip?position=0").json()["total"] == 1
    assert client.get("/api/stat-hands/vpip?position=8,9").json()["total"] == 0

    # The opponent at the same table has no observation, so the same stat
    # over them is empty rather than borrowing the hero's.
    pid = client.get("/api/opponents?q=Stepanyan").json()["players"][0]["player_id"]
    assert client.get(f"/api/stat-hands/vpip?player_id={pid}").json()["total"] == 0

    assert client.get("/api/stat-hands/nosuchstat").status_code == 404
    assert client.get("/api/stat-hands/vpip?position=x").status_code == 400
    print("stat hands               ok (list agrees with the number)")


def test_one_session_is_not_the_whole_list(tmp_path):
    """queries.session asks about ONE recording.

    It used to build the entire sessions list -- five correlated counts per
    recording, plus three queries each in Python -- and throw away every row
    but one, so opening a session page cost the whole corpus.
    """
    from railbird.db import load as dbload, queries

    conn = dbload.connect(str(tmp_path / "t.db"))
    for v in ("aaa", "bbb"):
        conn.execute("INSERT INTO videos (video_id, path) VALUES (?, ?)",
                     (v, f"/x/{v}.mov"))
    conn.commit()
    assert queries.session(conn, "aaa")["video_id"] == "aaa"
    assert queries.session(conn, "zzz") is None
    assert len(queries.sessions(conn)) == 2
    assert len(queries.sessions(conn, "bbb")) == 1


def test_identity_review_routes():
    """[REGISTRY SEAM.] A verdict is recorded, listed and taken back.

    The one write in this app that a rebuild does not erase, so the route
    has to store it under a stable key: names, in one order whichever way
    round they are sent.
    """
    _seed()
    client = TestClient(appmod.app)

    body = client.get("/api/identity").json()
    assert body["decisions"] == []
    assert "G Stepanyan" in body["names"]

    r = client.post("/api/identity", data={"name_a": "G Stepanyan",
                                           "name_b": "6 Stepanyan",
                                           "same": "1"})
    assert r.status_code == 200
    rows = client.get("/api/identity").json()["decisions"]
    assert len(rows) == 1 and rows[0]["same"] == 1
    assert rows[0]["source"] == "manual"

    # The same pair the other way round is the same verdict, not a second.
    client.post("/api/identity", data={"name_a": "6 Stepanyan",
                                       "name_b": "G Stepanyan", "same": "0"})
    rows = client.get("/api/identity").json()["decisions"]
    assert len(rows) == 1 and rows[0]["same"] == 0

    assert client.post("/api/identity",
                       data={"name_a": "x", "name_b": "x",
                             "same": "1"}).status_code == 400

    gone = client.delete("/api/identity",
                         params={"name_a": "G Stepanyan",
                                 "name_b": "6 Stepanyan"}).json()
    assert gone["removed"] == 1
    assert client.get("/api/identity").json()["decisions"] == []
    print("identity review          ok (verdict stored once, both ways)")


def test_the_opponent_list_carries_the_pt4_columns():
    """A list with no rates cannot be scanned for who is worth opening.

    The columns are gated exactly as the profile is -- clean, dealt in, at
    one table size -- so what the list says and what the page it links to
    says cannot disagree. That is the invariant here, not any one number:
    this seed has no read actions, so every rate is honestly empty.
    """
    _seed()
    client = TestClient(appmod.app)
    from railbird.db.battery import LIST_KEYS

    body = client.get("/api/opponents").json()
    assert body["table_size"] == 9
    assert {t["max_seats"] for t in body["table_sizes"]} == {9}
    row = next(p for p in body["players"] if p["display_name"] == "G Stepanyan")

    profile = client.get(f"/api/opponents/{row['player_id']}").json()["stats"]
    assert row["dealt"] == profile["dealt"]
    by_key = {s["key"]: s for t in profile["tabs"] for s in t["stats"]}
    for s in row["stats"]:
        assert (s["k"], s["n"]) == (by_key[s["key"]]["k"], by_key[s["key"]]["n"])
    assert [s["key"] for s in row["stats"]] in ([], list(LIST_KEYS))

    assert client.get("/api/opponents?max_seats=6").json()["table_size"] == 6
    assert client.get("/api/opponents?max_seats=99").status_code == 400
    print("opponent list columns    ok (same gate as the profile)")
