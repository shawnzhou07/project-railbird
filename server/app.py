"""Local web app: upload a video, watch it ingest, read the hands back.

Server-rendered templates, no SPA (CLAUDE.md). Single user, on their own
machine, so there is no auth and no multi-tenancy -- but uploads are still
treated as untrusted input, because a filename is the one thing here that
comes from outside.

The app binds to localhost by default. Everything it needs lives under one
data directory, so a clean checkout comes up with no machine-specific config.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               RedirectResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from railbird.db import queries
from railbird.db.load import connect
from railbird.export import read_hands
from railbird.render import render
from railbird.video import VideoError

from .jobs import Paths, register, start

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("RAILBIRD_DATA", ROOT / "data")).resolve()
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".mkv", ".avi"}
SAFE = re.compile(r"[^A-Za-z0-9._-]+")

paths = Paths.under(DATA).ensure()
templates = Jinja2Templates(directory=str(ROOT / "web" / "templates"))


def hms(ms) -> str:
    """Milliseconds into the video as h:mm:ss, for scrubbing back to a hand."""
    if ms is None:
        return "?"
    total = int(ms) // 1000
    return "%d:%02d:%02d" % (total // 3600, (total // 60) % 60, total % 60)


templates.env.filters["hms"] = hms
app = FastAPI(title="railbird")
app.mount("/static", StaticFiles(directory=str(ROOT / "web" / "static")), name="static")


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


def _video_rows(conn) -> list[dict]:
    rows = conn.execute(
        """SELECT v.*,
                  (SELECT COUNT(*) FROM hands h WHERE h.video_id = v.video_id) AS hands,
                  (SELECT COUNT(*) FROM hands h WHERE h.video_id = v.video_id
                     AND h.validity = 'ok') AS hands_ok
             FROM videos v ORDER BY v.created_at DESC, v.rowid DESC"""
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        total = d["hands"] or 0
        d["flagged"] = total - (d["hands_ok"] or 0)
        d["flagged_pct"] = (100.0 * d["flagged"] / total) if total else None
        out.append(d)
    return out


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    conn = db()
    try:
        return templates.TemplateResponse(
            request, "index.html", {"videos": _video_rows(conn)})
    finally:
        conn.close()


@app.post("/upload")
async def upload(file: UploadFile, fps: float = Form(1.0),
                 link_players: bool = Form(True)):
    name = safe_upload_name(file.filename)
    target = resolve_under(paths.uploads, name)
    with target.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)       # streamed: never held in memory
    try:
        video_id = register(paths, target)
    except VideoError as e:
        target.unlink(missing_ok=True)
        raise HTTPException(400, f"could not read that video: {e}") from e
    start(paths, video_id, target, fps=max(0.1, min(fps, 8.0)),
          link_players=link_players)
    return RedirectResponse(f"/video/{video_id}", status_code=303)


@app.get("/api/videos")
def api_videos():
    """What the ingest page polls."""
    conn = db()
    try:
        return JSONResponse({"videos": _video_rows(conn)})
    finally:
        conn.close()


@app.get("/video/{video_id}", response_class=HTMLResponse)
def video(request: Request, video_id: str, validity: str = "all"):
    conn = db()
    try:
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?",
                           (video_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such video")
        where = "WHERE h.video_id = ?"
        args: list = [video_id]
        if validity in ("ok", "partial", "invalid"):
            where += " AND h.validity = ?"
            args.append(validity)
        hands = conn.execute(
            f"""SELECT h.*, ts.pool, ts.table_no,
                       (SELECT COUNT(*) FROM hand_players p WHERE p.hand_id = h.hand_id) AS n_seats
                  FROM hands h JOIN table_sessions ts USING (table_session_id)
                  {where}
                  ORDER BY h.frame_start""", args).fetchall()
        counts = dict(conn.execute(
            """SELECT validity, COUNT(*) FROM hands WHERE video_id = ?
                GROUP BY validity""", (video_id,)).fetchall())
        players = conn.execute(
            """SELECT p.player_id, p.display_name,
                      COUNT(DISTINCT hp.hand_id) AS hands,
                      COUNT(DISTINCT h.table_session_id) AS tables
                 FROM players p
                 JOIN hand_players hp ON hp.player_id = p.player_id
                 JOIN hands h ON h.hand_id = hp.hand_id
                WHERE h.video_id = ?
             GROUP BY p.player_id
             ORDER BY tables DESC, hands DESC""", (video_id,)).fetchall()
        return templates.TemplateResponse(request, "video.html", {
            "v": dict(row), "hands": [dict(h) for h in hands],
            "counts": counts, "total": sum(counts.values()),
            "players": [dict(p) for p in players], "validity": validity,
        })
    finally:
        conn.close()


@app.get("/hand/{hand_id}", response_class=HTMLResponse)
def hand(request: Request, hand_id: str):
    conn = db()
    try:
        row = conn.execute(
            """SELECT h.video_id FROM hands h WHERE h.hand_id = ?""",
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
            return templates.TemplateResponse(request, "hand.html", {
                "hand": h, "text": render(h), "video_id": video_id,
                "evidence": _evidence_view(h)})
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


@app.get("/opponents", response_class=HTMLResponse)
def opponents(request: Request, q: str = ""):
    """Search opponents. [REGISTRY SEAM -- see the scope note in CLAUDE.md.]

    With identity resolution off there are no players, so this page is empty
    rather than wrong -- which is the behaviour the seam is for.
    """
    conn = db()
    try:
        rows = queries.search_players(conn, q)
        linked = conn.execute(
            "SELECT COUNT(*) AS n FROM players").fetchone()["n"]
        return templates.TemplateResponse(request, "opponents.html", {
            "players": rows, "q": q, "linked": linked})
    finally:
        conn.close()


@app.get("/opponent/{player_id}", response_class=HTMLResponse)
def opponent(request: Request, player_id: str):
    conn = db()
    try:
        prof = queries.player(conn, player_id)
        if prof is None:
            raise HTTPException(404, "no such player")
        return templates.TemplateResponse(request, "opponent.html", {
            "p": prof,
            "sessions": queries.player_sessions(conn, player_id),
            "hands": queries.player_hands(conn, player_id, limit=300),
        })
    finally:
        conn.close()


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


def main() -> int:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("RAILBIRD_HOST", "127.0.0.1"),
                port=int(os.environ.get("RAILBIRD_PORT", "8000")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
