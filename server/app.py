"""Local web app: a JSON API over the parsed corpus, plus the built React UI.

Single user, on their own machine, so there is no auth and no multi-tenancy --
but uploads are still treated as untrusted input, because a filename is the one
thing here that comes from outside.

Why an API and a built front end rather than server-rendered templates: the UI
is now a Vite + React single-page app under web/. CLAUDE.md called for
templates and no SPA in v1; that was overruled deliberately (see the note
there). The practical cost is that `npm install && npm run build` is now part
of bringing the repo up on a new machine, so the app serves a plain
instructions page rather than a blank screen when the build is missing.

Everything the app needs lives under one data directory, so a clean checkout
comes up with no machine-specific config.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
from html import escape
from pathlib import Path

from fastapi import (FastAPI, File, Form, HTTPException, Request,
                     UploadFile)
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               RedirectResponse)
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from railbird.db import battery, hero, identity, queries
from railbird.db.load import connect
from railbird.export import read_hands
from railbird.render import render
from railbird.video import INGEST_FPS, VideoError

from . import verify
from .jobs import (Paths, abandon_orphans, rebuild_status, register, start,
                   start_rebuild, video_files)

ROOT = Path(__file__).resolve().parents[1]
# Footage and the derived database live OUTSIDE the repo by default.
#
# Not `<repo>/data`, which is where this pointed: the repo sits under
# ~/Desktop, which is iCloud-synced on this machine, so a few sessions of
# source video -- 13 GB and growing, and CLAUDE.md says footage is RETAINED so
# old hands can be re-parsed as the CV improves -- would be pushed to iCloud
# and counted against the user's storage. Not /tmp either, which macOS
# periodically sweeps. RAILBIRD_DATA still overrides it, and the path is
# relative to the home directory rather than absolute, so a clean checkout on
# another machine comes up with no configuration.
DATA = Path(os.environ.get("RAILBIRD_DATA",
                           Path.home() / "railbird-data")).resolve()
DIST = ROOT / "web" / "dist"
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".mkv", ".avi"}
SAFE = re.compile(r"[^A-Za-z0-9._-]+")

paths = Paths.under(DATA).ensure()
app = FastAPI(title="railbird")

# A job that was in flight when the last process exited can never finish: the
# worker is a daemon thread and died with it. Clear those once at startup so
# the browser never shows a progress bar that will not move again.
abandon_orphans(paths)


def safe_upload_name(raw: str | None) -> str:
    """Reduce an uploaded filename to something that cannot escape the folder.

    Only the basename is kept, separators and anything exotic are replaced, and
    the result is re-checked for '..' -- a name is the one piece of attacker
    controlled data this app handles, and CLAUDE.md requires path traversal be
    designed out rather than hoped away.
    """
    name = Path(raw or "").name
    name = SAFE.sub("_", name).strip("._") or "upload"
    suffix = Path(name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(400, f"unsupported file type {suffix or '(none)'}; "
                                 f"expected one of {sorted(VIDEO_SUFFIXES)}")
    return name[:120]


def resolve_under(base: Path, name: str) -> Path:
    """Join and then prove the result is really inside `base`."""
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise HTTPException(400, "invalid path")
    return target


def db() -> sqlite3.Connection:
    return connect(paths.db)


# ---------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------

@app.get("/api/sessions")
def api_sessions():
    conn = db()
    try:
        return {"sessions": queries.sessions(conn)}
    finally:
        conn.close()


@app.get("/api/sessions/{video_id}")
def api_session(video_id: str, validity: str = "all", fault: str = ""):
    """One recording: its tables, its opponents, and its hands.

    `fault` narrows the hand list to the hands one detector flagged, by the
    kind `queries.fault_kind` names. It is the whole point of the census
    beside it -- the census says which fault costs the most hands, and this
    is how those hands get opened without reading every `partial` in the
    recording to find them.
    """
    conn = db()
    try:
        s = queries.session(conn, video_id)
        if s is None:
            raise HTTPException(404, "no such session")
        where, args = "WHERE h.video_id = ?", [video_id]
        if validity in ("ok", "partial", "invalid"):
            where += " AND h.validity = ?"
            args.append(validity)
        hands = [dict(r) for r in conn.execute(
            f"""SELECT h.*, ts.pool, ts.table_no,
                       (SELECT COUNT(*) FROM hand_players p
                         WHERE p.hand_id = h.hand_id) AS n_seats
                  FROM hands h JOIN table_sessions ts USING (table_session_id)
                  {where} ORDER BY h.frame_start""", args)]
        by_hand = queries.session_faults(conn, video_id)
        for h in hands:
            h["faults"] = by_hand.get(h["hand_id"], [])
        if fault:
            hands = [h for h in hands
                     if any(f["kind"] == fault for f in h["faults"])]
        counts = dict(conn.execute(
            """SELECT validity, COUNT(*) FROM hands WHERE video_id = ?
                GROUP BY validity""", (video_id,)).fetchall())
        players = [dict(r) for r in conn.execute(
            """SELECT p.player_id, p.display_name,
                      COUNT(DISTINCT hp.hand_id) AS hands,
                      COUNT(DISTINCT h.table_session_id) AS tables
                 FROM players p
                 JOIN hand_players hp ON hp.player_id = p.player_id
                 JOIN hands h ON h.hand_id = hp.hand_id
                WHERE h.video_id = ? AND hp.is_hero = 0
             GROUP BY p.player_id
             ORDER BY tables DESC, hands DESC""", (video_id,))]
        return {"session": s, "tables": queries.session_tables(conn, video_id),
                "hands": hands, "counts": counts,
                "total": sum(counts.values()), "players": players,
                # Hands carrying at least one fault ROW, which is not the
                # same as flagged: a region reported blocked that the record
                # read anyway is written here and costs nothing, so it rides
                # on an `ok` hand with no `breaks` tag.
                "faults": queries.fault_census(by_hand),
                "hands_with_faults": len(by_hand)}
    finally:
        conn.close()


# ---------------------------------------------------------------------
# Opponents. [REGISTRY SEAM -- see the scope note in CLAUDE.md.] With
# identity resolution off these return nothing rather than anything wrong.
# ---------------------------------------------------------------------

@app.get("/api/opponents")
def api_opponents(q: str = "", max_seats: int = queries.DEFAULT_TABLE_SIZE):
    if not 2 <= max_seats <= 10:
        raise HTTPException(400, "max_seats must be between 2 and 10")
    conn = db()
    try:
        return {"players": queries.search_players(conn, q,
                                                  max_seats=max_seats),
                "table_sizes": queries.corpus_table_sizes(conn),
                "table_size": max_seats,
                "linked": conn.execute(
                    "SELECT COUNT(*) AS n FROM players").fetchone()["n"]}
    finally:
        conn.close()


@app.get("/api/opponents/{player_id}")
def api_opponent(player_id: str, max_seats: int = queries.DEFAULT_TABLE_SIZE):
    """One opponent's profile. Rates cover ONE table size -- see
    queries.DEFAULT_TABLE_SIZE for why pooling them would be wrong."""
    if not 2 <= max_seats <= 10:
        raise HTTPException(400, "max_seats must be between 2 and 10")
    conn = db()
    try:
        prof = queries.player(conn, player_id)
        if prof is None:
            raise HTTPException(404, "no such player")
        return {"player": prof,
                "stats": queries.player_stats(conn, player_id,
                                              max_seats=max_seats),
                "sessions": queries.player_sessions(conn, player_id),
                "hands": queries.player_hands(conn, player_id, limit=300)}
    finally:
        conn.close()


# ---------------------------------------------------------------------
# The hero's own statistics. NOT behind the registry seam either: keyed on
# `hands.hero_seat`, so they are there with identity resolution switched off
# and they do not move when re-resolving the corpus mints new player ids.
# ---------------------------------------------------------------------

@app.get("/api/hero")
def api_hero(max_seats: int = queries.DEFAULT_TABLE_SIZE,
             video_id: str | None = None):
    if not 2 <= max_seats <= 10:
        raise HTTPException(400, "max_seats must be between 2 and 10")
    conn = db()
    try:
        if video_id and queries.session(conn, video_id) is None:
            raise HTTPException(404, "no such session")
        return {"stats": hero.report(conn, max_seats=max_seats,
                                     video_id=video_id),
                "sessions": hero.sessions(conn)}
    finally:
        conn.close()


# ---------------------------------------------------------------------
# The hands behind one number on the stats page.
# ---------------------------------------------------------------------

@app.get("/api/stat-hands/{key}")
def api_stat_hands(key: str, player_id: str | None = None,
                   video_id: str | None = None, position: str = "",
                   max_seats: int = queries.DEFAULT_TABLE_SIZE):
    """Every seat-hand one statistic counted, for the hero or one opponent.

    `position` narrows it to the PT4 column that was clicked, as the raw
    seats-off-the-button buckets behind that column.
    """
    if not 2 <= max_seats <= 10:
        raise HTTPException(400, "max_seats must be between 2 and 10")
    try:
        positions = [int(p) for p in position.split(",") if p != ""]
    except ValueError:
        raise HTTPException(400, "position must be a list of integers")
    conn = db()
    try:
        if player_id:
            subject, args = battery.player_subject(player_id)
        else:
            if video_id and queries.session(conn, video_id) is None:
                raise HTTPException(404, "no such session")
            subject, args = battery.hero_subject(video_id)
        out = battery.stat_hands(conn, subject, args, max_seats, key,
                                 positions=positions)
        if out is None:
            raise HTTPException(404, "no such statistic")
        return out
    finally:
        conn.close()


# ---------------------------------------------------------------------
# Identity review. [REGISTRY SEAM.] The only write in this app that the
# rebuild does not erase: a verdict is user data, keyed on names so it
# outlives the player ids a re-resolution mints.
# ---------------------------------------------------------------------

@app.get("/api/identity")
def api_identity():
    conn = db()
    try:
        return {"decisions": identity.rows(conn),
                "suspects": identity.suspect_merges(conn),
                "candidates": identity.near_misses(conn),
                "names": identity.alias_names(conn)}
    finally:
        conn.close()


@app.post("/api/identity")
def api_identity_record(name_a: str = Form(...), name_b: str = Form(...),
                        same: str = Form(...)):
    """Pin two names together, or apart. Takes effect at the next rebuild."""
    conn = db()
    try:
        identity.record(conn, name_a, name_b,
                        same=same in ("1", "true", "same"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        conn.close()
    return {"ok": True}


@app.delete("/api/identity")
def api_identity_forget(name_a: str, name_b: str):
    conn = db()
    try:
        return {"removed": identity.forget(conn, name_a, name_b)}
    finally:
        conn.close()


# ---------------------------------------------------------------------
# Pot shape. NOT behind the registry seam: every figure is a property of a
# hand rather than of a player, so this is the one statistics page that still
# works with identity resolution switched off.
# ---------------------------------------------------------------------

@app.get("/api/shape")
def api_shape(video_id: str | None = None):
    conn = db()
    try:
        if video_id and queries.session(conn, video_id) is None:
            raise HTTPException(404, "no such session")
        return {"shape": battery.shape_report(conn, video_id=video_id),
                "sessions": queries.sessions(conn)}
    finally:
        conn.close()


# ---------------------------------------------------------------------
# Hands
# ---------------------------------------------------------------------

@app.get("/api/hands/{hand_id}")
def api_hand(hand_id: str):
    conn = db()
    try:
        row = conn.execute("SELECT video_id FROM hands WHERE hand_id = ?",
                           (hand_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such hand")
        video_id = row["video_id"]
    finally:
        conn.close()
    # Rendered from the JSONL, not the database: the artifact is the source of
    # truth and render.py is the same view the CLI prints.
    artifact = resolve_under(paths.out, f"{video_id}.jsonl")
    if not artifact.exists():
        raise HTTPException(404, f"artifact missing: {artifact.name}")
    for h in read_hands(artifact):
        if h.hand_id == hand_id:
            return {"hand_id": h.hand_id, "video_id": video_id,
                    "hand_no": h.hand_no,
                    "validity": h.validity, "text": render(h),
                    "evidence": _evidence_view(h)}
    raise HTTPException(404, "hand not in artifact")


def _evidence_view(hand) -> list[dict]:
    """Pair each saved crop with the value that was read from it.

    The crop alone shows the pixels; what makes it worth looking at is seeing
    them NEXT TO what the parser made of them, which is how a bad read stops
    being a mystery -- a name crop showing an action badge over the plate
    explains a low-confidence name at a glance.
    """
    by_seat = {s.seat: s for s in hand.seats}
    out = []
    for e in hand.evidence:
        seat = None
        if (e.region or "").startswith("seat:"):
            try:
                seat = int(e.region.split(":", 1)[1])
            except ValueError:
                seat = None
        st = by_seat.get(seat)
        read, conf = None, None
        if st is not None and e.field == "name":
            read, conf = st.name_raw, st.name_confidence
        elif st is not None and e.field == "stack":
            read, conf = st.stack, st.stack_confidence
        out.append({"path": e.path, "field": e.field, "frame": e.frame,
                    "region": e.region, "seat": seat,
                    "read": read, "confidence": conf})
    return sorted(out, key=lambda d: (d["seat"] is None, d["seat"] or 0,
                                      d["field"], d["frame"]))


@app.get("/evidence/{name}")
def evidence_crop(name: str):
    """Serve one saved crop.

    The filename comes out of the artifact rather than from the user, but it
    is still joined and then proved to be inside the evidence folder: CLAUDE.md
    asks for traversal to be designed out rather than reasoned about.
    """
    target = resolve_under(paths.out / "evidence", Path(name).name)
    if not target.is_file():
        raise HTTPException(404, "no such crop")
    return FileResponse(target, media_type="image/png")


# ---------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------


# A browser upload of a sitting is the one request in this app big enough to
# fail in the HTTP layer rather than in ours. Twenty-three recordings chosen
# at once came back as "There was an error parsing the body" and nothing was
# ingested: the multipart parser gave up before a single byte reached the
# handler below, so none of its per-file error reporting ran.
#
# The failure cannot be prevented here -- it happens while the request body is
# being read -- but it can stop being mysterious, and it has an answer that is
# better than a smaller batch: the recordings are already on this machine, and
# nothing about ingest needs them copied into the data directory first. That
# is what /api/ingest-path below is for.
try:
    from starlette.formparsers import MultiPartException
except ImportError:                                  # older starlette
    MultiPartException = None

UPLOAD_TOO_LARGE = (
    "The upload could not be read. A browser upload copies every file into "
    "the data directory before anything is parsed, and a whole sitting is "
    "usually too large for one request.\n\n"
    "Recordings already on this machine do not need uploading at all. Paste "
    "the folder they are in under \u201cAlready on this machine\u201d below "
    "and they are registered where they sit, or run the same thing from the "
    "repo:\n\n"
    "    railbird ingest /path/to/folder\n\n"
    "Either way they parse one after another with the code this page runs, "
    "and the progress shows up here.")


def _upload_too_large(cause: str = "") -> JSONResponse:
    """The guidance, with whatever the HTTP layer said kept underneath it.

    The cause is worth keeping: "Too many files" and "There was an error
    parsing the body" are different problems with the same answer, and only
    one of them is about size.
    """
    detail = UPLOAD_TOO_LARGE
    if cause:
        detail += f"\n\n(the upload failed with: {cause})"
    return JSONResponse(status_code=413,
                        content={"detail": detail, "upload_too_large": True})


if MultiPartException is not None:
    # Kept for a starlette that lets the parser error through raw rather than
    # converting it; on this one it is _http_error below that catches it.
    @app.exception_handler(MultiPartException)
    async def _upload_body_failed(request, exc):     # noqa: ANN001
        return _upload_too_large(str(getattr(exc, "message", "") or exc))


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    """The app's own errors, plus the ones raised before the app is reached.

    The MultiPartException handler above never ran, and could not: starlette
    turns a parser failure into HTTPException(400, ...) as soon as the body
    is read with an app in scope, and FastAPI wraps every OTHER failure
    during body reading -- a disconnect, a full disk, a timeout -- into
    HTTPException(400, "There was an error parsing the body"), which is the
    opaque message the failed 23-file upload actually showed. Both arrive
    here as ordinary HTTP errors, so this is the only place they can be
    answered properly.

    An upload error is told apart from the route's own 400s by whether the
    route ever ran: the body is parsed BEFORE the endpoint is called, so a
    failure there leaves `body_read` unset. The route's own messages -- an
    unsupported file type, a video that cannot be read -- then pass through
    untouched, as does everything else in the API.
    """
    failed_reading_upload = (
        exc.status_code == 400
        and request.url.path == "/api/upload"
        and not getattr(request.state, "body_read", False))
    if failed_reading_upload:
        return _upload_too_large(str(exc.detail or ""))
    return JSONResponse(status_code=exc.status_code,
                        content={"detail": exc.detail},
                        headers=getattr(exc, "headers", None))


@app.post("/api/ingest-path")
def ingest_path(path: str = Form(...)):
    """Parse recordings that are already on this disk, without copying them.

    The same work `railbird ingest` does, reachable from the page the person
    is already on. An upload of a sitting moves tens of gigabytes from one
    folder to another on the same machine before the first frame is read,
    which is both the slow part and the part that failed; a path moves
    nothing. The `videos` row has carried a path all along, so a recording
    registered where it sits re-parses from there too.

    Takes a file or a folder, and queues every video in it. Queueing rather
    than parsing inline is the difference from the CLI: `jobs.start`
    serialises them, so the browser gets its answer at once and the parses
    run back to back behind it.
    """
    raw = path.strip().strip('"').strip("'")
    if not raw:
        raise HTTPException(400, "give a file or a folder to ingest")
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise HTTPException(400, f"give an absolute path, not {raw!r} -- the "
                                 f"server has no idea what you are in")
    if not root.exists():
        raise HTTPException(404, f"nothing at {root}")
    videos = video_files([str(root)])
    if not videos:
        raise HTTPException(
            400, f"no recordings in {root} -- looked for "
                 f"{', '.join(sorted(VIDEO_SUFFIXES))}")
    accepted: list[dict] = []
    rejected: list[dict] = []
    for video in videos:
        try:
            video_id = register(paths, video)
        except VideoError as e:
            rejected.append({"filename": video.name,
                             "error": f"could not read that video: {e}"})
            continue
        # resume=True, as the CLI does: a parse killed by a reloading web
        # worker keeps its frames, and re-reading them costs 45 minutes an
        # hour of footage.
        start(paths, video_id, video, resume=True)
        accepted.append({"filename": video.name, "video_id": video_id,
                         "path": str(video)})
    if not accepted:
        raise HTTPException(400, rejected[0]["error"])
    return {"videos": accepted, "rejected": rejected}


@app.post("/api/upload")
async def upload(request: Request, files: list[UploadFile] = File(...)):
    """Ingest one or more recordings. A session is usually several files.

    Takes a LIST because the natural unit of work is an evening of footage,
    not a clip: QuickTime writes one file per recording and a sitting produces
    half a dozen. Uploading them one at a time meant waiting for each parse
    before starting the next, which is pure idle time -- `jobs.start` already
    queues and serialises, so the parses run back to back on their own.

    Each file is independent. One unreadable video reports its own error and
    the rest still queue, because a batch that fails whole on a bad file is
    worse than no batch at all: the caller cannot tell which one was bad.

    One sampling rate, and identity is always resolved.

    This used to take a `fps` form field behind a dropdown and a `link_players`
    field behind a checkbox. Both are gone, for different reasons.

    `link_players` could not be turned off in any way that lasted: linking is
    corpus-wide, so the next ingest re-resolves every artifact in out/ and
    would link the "unlinked" recording anyway. The seam is still there and
    still matters; it is just not a UI setting, and `railbird parse --no-link`
    is the way to run a parse without it.

    `fps` is gone because the rate is a measurement, not a preference -- see
    INGEST_FPS in video.py for the sweep behind it. Offering a dropdown made
    every artifact's frame indices incomparable with every other's for no
    gain, since a frame index counts SAMPLED frames.
    """
    # The whole body arrived and was parsed: anything that fails from here is
    # this route's own doing, and _http_error must leave its message alone.
    request.state.body_read = True
    if not files:
        raise HTTPException(400, "no file uploaded")
    accepted: list[dict] = []
    rejected: list[dict] = []
    for file in files:
        try:
            name = safe_upload_name(file.filename)
            target = resolve_under(paths.uploads, name)
        except HTTPException as e:
            rejected.append({"filename": file.filename,
                             "error": str(e.detail)})
            continue
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)   # streamed: never held in memory
        try:
            video_id = register(paths, target)
        except VideoError as e:
            target.unlink(missing_ok=True)
            rejected.append({"filename": file.filename,
                             "error": f"could not read that video: {e}"})
            continue
        start(paths, video_id, target)
        accepted.append({"filename": file.filename, "video_id": video_id})
    if not accepted:
        # Nothing queued at all is a failed request, and the reason is the
        # first file's -- with every file's reason still in the body.
        raise HTTPException(400, rejected[0]["error"] if rejected
                            else "no file uploaded")
    return {"videos": accepted, "rejected": rejected,
            # Kept so a caller that uploaded exactly one file, as every caller
            # did before this took a list, still reads the id where it was.
            "video_id": accepted[0]["video_id"]}


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

def _data_inventory() -> dict:
    uploads = sorted(p for p in paths.uploads.iterdir() if p.is_file()) \
        if paths.uploads.exists() else []
    ev = paths.out / "evidence"
    return {
        "data_dir": str(DATA),
        "uploads": len(uploads),
        "upload_bytes": sum(p.stat().st_size for p in uploads),
        "artifacts": len(sorted(paths.out.glob("*.jsonl"))),
        "crops": len(sorted(ev.glob("*.png"))) if ev.exists() else 0,
    }


@app.get("/api/settings")
def api_settings():
    conn = db()
    try:
        rows = queries.sessions(conn)
    finally:
        conn.close()
    return _data_inventory() | {
        "sessions": len(rows),
        "hands": sum(r["hands"] or 0 for r in rows),
        # Served rather than written into the pages, because the rate has
        # already moved once (2 -> 8) and left stale numbers in three places
        # of UI prose when it did.
        "ingest_fps": INGEST_FPS,
    }


@app.post("/api/sessions/{video_id}/reingest")
def api_reingest(video_id: str):
    """Parse a stored recording again, in place.

    This is the normal thing to do, not an error path: the CV keeps improving
    and the JSONL is regenerated from scratch every time, so a recording is
    expected to be re-parsed many times over its life. The video_id is
    content-addressed, so a re-parse overwrites the same artifact and the same
    rows rather than creating a second session for one recording.

    It needs the recording itself. A session ingested on the CLI, or one whose
    upload has been deleted, cannot be re-parsed from here -- the artifact is
    not enough, because re-parsing is precisely what reads the pixels again.
    """
    conn = db()
    try:
        row = conn.execute(
            "SELECT path, status FROM videos WHERE video_id = ?",
            (video_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise HTTPException(404, "no such session")
    if row["status"] in ("running", "pending"):
        raise HTTPException(409, "that session is already being parsed")
    if not row["path"]:
        raise HTTPException(
            409, "this session has no stored recording -- it was parsed on the "
                 "CLI, so re-parse it there")
    source = Path(row["path"])
    if not source.is_file():
        raise HTTPException(
            409, "the recording for this session is no longer on disk, so it "
                 "cannot be parsed again")
    # Always INGEST_FPS, which is also what every other parse used. A frame
    # index counts SAMPLED frames, so one rate is what makes two parses of one
    # recording comparable at all.
    start(paths, video_id, source)
    return {"video_id": video_id, "fps": INGEST_FPS}


@app.post("/api/rebuild")
def api_rebuild():
    """Replay every notes file in out/, then reload the database.

    No video is read. Everything downstream of the frame -- hand boundaries,
    the action and commitment channels, identity -- is a pure function of the
    FrameStates a parse already wrote down, so this applies today's code to
    recordings parsed by yesterday's for about ten seconds a recording,
    against about three hours per hour of footage for a re-parse. It is the
    right answer to "I changed a statistic, show me the numbers"; a re-parse
    is only needed when the change is inside frame reading itself.
    """
    try:
        start_rebuild(paths)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return rebuild_status()


@app.get("/api/rebuild")
def api_rebuild_status():
    return rebuild_status()


@app.post("/api/settings/reset")
def api_reset(confirm: str = Form("")):
    """Delete everything: database, artifacts, evidence crops and the stored
    recordings. Irreversible, so it needs the word typed rather than a click.

    Only paths under the app's own data directory are touched, and each one is
    re-checked with resolve_under before it is removed -- a delete is the last
    place to take a path on trust.
    """
    if confirm.strip().upper() != "RESET":
        raise HTTPException(400, "type RESET to confirm")
    # Refuse while anything is parsing. The worker holds its own handles, so
    # deleting the database and the recording underneath it does not stop it:
    # it goes on writing into an unlinked inode, its updates reach nothing,
    # and the job neither finishes nor fails. There is no way to interrupt a
    # thread from here, so the only safe answer is not to start.
    conn = db()
    try:
        busy = conn.execute(
            "SELECT COUNT(*) FROM videos WHERE status IN ('running','pending')"
        ).fetchone()[0]
    finally:
        conn.close()
    if busy:
        raise HTTPException(
            409, f"{busy} recording(s) still parsing -- wait for them to finish, "
                 "then reset. Deleting their files now would leave the parse "
                 "running with nowhere to write.")
    removed = {"uploads": 0, "artifacts": 0, "crops": 0, "database": 0}
    for key, folder, pattern in (("uploads", paths.uploads, "*"),
                                 ("artifacts", paths.out, "*.jsonl"),
                                 ("crops", paths.out / "evidence", "*.png")):
        if not folder.exists():
            continue
        for item in sorted(folder.glob(pattern)):
            if not item.is_file():
                continue
            resolve_under(folder, item.name).unlink()
            removed[key] += 1
    for suffix in ("", "-wal", "-shm"):
        f = Path(str(paths.db) + suffix)
        if f.is_file():
            f.unlink()
            removed["database"] += 1
    paths.ensure()
    db().close()            # recreate an empty schema so the app still serves
    return {"ok": True, "removed": removed}


# ---------------------------------------------------------------------
# Manual hand review. Its own module: it is the only surface here that
# writes USER data, so it is kept where it can be tested against a temp
# data directory rather than reaching the real corpus.
# ---------------------------------------------------------------------

def _session_lookup(video_id: str):
    conn = db()
    try:
        return queries.session(conn, video_id)
    finally:
        conn.close()


app.include_router(verify.build(paths, _session_lookup))


# ---------------------------------------------------------------------
# The built UI. Mounted last so it never shadows an API route.
# ---------------------------------------------------------------------

NO_BUILD = """<!doctype html><meta charset=utf-8><title>railbird</title>
<style>body{background:#12141a;color:#e6e9ef;font:15px/1.6 system-ui;
padding:3rem;max-width:40rem;margin:auto}code{background:#1a1d25;padding:
.15rem .4rem;border-radius:4px}a{color:#6ea8fe}</style>
<h1>railbird</h1><p>The front end has not been built yet. From the repo root:</p>
<pre><code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code></pre>
<p>Then reload. For development with hot reload, run
<code>npm run dev</code> in <code>web/</code> and open the port it prints —
it proxies the API to this server.</p>
<p>The API is up regardless: <a href="/api/sessions">/api/sessions</a>.</p>
<p>After that first install the server rebuilds the page itself whenever
<code>web/src</code> changes, so a pull needs no second step.</p>"""

BUILD_FAILED = """<!doctype html><title>railbird</title>
<style>body{background:#12141a;color:#e6e9ef;font:15px/1.6 system-ui;
padding:3rem;max-width:48rem;margin:auto}code{background:#1a1d25}
pre{background:#1a1d25;padding:1rem;border-radius:6px;overflow:auto}</style>
<h1>railbird</h1><p>The page is out of date and rebuilding it failed.</p>"""


# Files a change to which means the bundle in web/dist is out of date.
SOURCE_GLOBS = ("src/**/*", "index.html", "package.json", "vite.config.js")


def _newest_source() -> float:
    newest = 0.0
    for pattern in SOURCE_GLOBS:
        for f in (ROOT / "web").glob(pattern):
            if f.is_file():
                newest = max(newest, f.stat().st_mtime)
    return newest


def ensure_build() -> str | None:
    """Rebuild web/dist when it is older than web/src. Returns an error, or None.

    `web/dist` is gitignored, so a `git pull` moves the source and leaves the
    served bundle exactly where it was. There is nothing on screen to say so,
    and the page then looks like the one from several commits ago -- which has
    now twice been read as the current page and reviewed as if it were. A
    stale front end is not something a person should have to notice.

    Only when `web/node_modules` is already there: a first `npm install` takes
    minutes and is the one step that genuinely belongs to setting the repo up,
    so a clean checkout still gets the instructions page below rather than a
    silent multi-minute hang. The build itself is about a second and runs only
    when a source file is actually newer.
    """
    web = ROOT / "web"
    if not (web / "node_modules").is_dir() or not (web / "package.json").is_file():
        return None
    index = DIST / "index.html"
    if index.is_file() and index.stat().st_mtime >= _newest_source():
        return None
    npm = shutil.which("npm")
    if npm is None:
        return "npm is not on PATH, so web/ could not be rebuilt."
    try:
        done = subprocess.run([npm, "run", "build"], cwd=web, timeout=300,
                              capture_output=True, text=True)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"npm run build failed: {exc}"
    if done.returncode != 0:
        return "npm run build failed:\n" + (done.stderr or done.stdout)[-2000:]
    return None


@app.get("/{full_path:path}", response_class=HTMLResponse)
def spa(full_path: str):
    """Serve the built app, and let it do its own routing.

    Any path that is not an API route and not a real file is handed index.html,
    because the router lives in the browser -- otherwise a reload on
    /opponents/abc would 404 against a server that has no such page.
    """
    if full_path.startswith("api/"):
        raise HTTPException(404, "no such endpoint")
    # Only on a page request. An asset request is for a file the page it
    # came from already named, and the build it came from has just run.
    if not full_path or not (DIST / full_path).is_file():
        failed = ensure_build()
        if failed:
            return HTMLResponse(BUILD_FAILED + f"<pre><code>{escape(failed)}"
                                "</code></pre>", status_code=500)
    if DIST.is_dir():
        candidate = (DIST / full_path).resolve() if full_path else None
        if candidate and candidate.is_file() and \
                candidate.is_relative_to(DIST.resolve()):
            return FileResponse(candidate)
        index = DIST / "index.html"
        if index.is_file():
            return FileResponse(index)
    return HTMLResponse(NO_BUILD)


def main() -> int:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("RAILBIRD_HOST", "127.0.0.1"),
                port=int(os.environ.get("RAILBIRD_PORT", "8000")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
