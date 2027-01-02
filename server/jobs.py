"""Ingest as a background job, with progress on the `videos` row.

A worker thread and a status column, as CLAUDE.md specifies -- no Celery, no
Redis. One user on one machine does not need a broker, and a job queue that
cannot outlive the process is the right size here: an interrupted parse is
simply re-run, because the JSONL is regenerated from scratch every time.

Each job gets its own SQLite connection. Connections are not shareable across
threads, and the worker writes progress while the request thread reads it.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

from railbird.db import identity
from railbird.db.queries import STALL_AFTER_S
from railbird.db.load import (HAND_TABLES, connect, load_hands,
                             load_players, purge_orphan_players,
                             rebuild)
from railbird.pipeline import (PARSER_VERSION, ParseProgress, parse,
                               relink)
from railbird.video import INGEST_FPS, check_complete, probe

# Progress is written at most this often. Without it a parse writes to
# SQLite once a frame, which is pointless contention for a bar that a human
# reads a few times a second.
PROGRESS_EVERY = 0.4


class NoTablesFound(RuntimeError):
    """A parse completed but never detected a single table window.

    Raised so the ingest row records a failure. Without it the parse looks
    like a clean success at every layer -- it finishes, writes an artifact and
    sets `done` -- and the only evidence of trouble is a session row with no
    hands on it.
    """


@dataclass
class Paths:
    uploads: Path
    out: Path
    db: Path
    # Hands a person checked by hand. Deliberately NOT under out/: that
    # folder is derived and `railbird reset` empties it, and ground truth is
    # user data that has to survive a rebuild (CLAUDE.md's layer-2
    # exception).
    truth: Path

    @classmethod
    def under(cls, root: str | Path) -> "Paths":
        root = Path(root)
        return cls(uploads=root / "uploads", out=root / "out",
                   db=root / "out" / "railbird.db", truth=root / "truth")

    def ensure(self) -> "Paths":
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.truth.mkdir(parents=True, exist_ok=True)
        return self


VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".mkv", ".avi"}


def video_files(paths: list[str]) -> list[Path]:
    """Every recording named, plus every recording inside a folder named.

    One place rather than two: the CLI's `railbird ingest` and the web app's
    /api/ingest-path both take whatever the person points at, and they must
    agree about what counts as a recording.
    """
    out: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            out += sorted(f for f in p.iterdir()
                          if f.is_file() and f.suffix.lower() in VIDEO_SUFFIXES)
        elif p.is_file():
            out.append(p)
    return out


def register(paths: Paths, video_path: Path, *,
             allow_incomplete: bool = False) -> str:
    """Record a video as pending and return its id.

    The file is checked against its own stated duration first (one ffprobe
    seek, see video.check_complete). A copy that stopped half way parses
    perfectly happily otherwise -- it reports `done` on a third of a session
    -- and it has already cost this corpus one recording.
    """
    info = probe(video_path)
    if not allow_incomplete:
        check_complete(video_path, info)
    conn = connect(paths.db)
    try:
        conn.execute(
            """INSERT OR REPLACE INTO videos
               (video_id, path, sha256, width, height, fps, duration_s,
                started_at, status, progress, error, parser_version)
               VALUES (?,?,?,?,?,?,?,?,'pending',0.0,NULL,?)""",
            (info.video_id, str(video_path), info.sha256, info.width,
             info.height, info.fps, info.duration, info.started_at,
             PARSER_VERSION),
        )
        conn.commit()
    finally:
        conn.close()
    return info.video_id


def run(paths: Paths, video_id: str, video_path: Path, *, fps: float = INGEST_FPS,
        workers: int | None = None, link_players: bool = True,
        resume: bool = False, reload_corpus: bool | None = None,
        echo_progress=None, echo_phase=None) -> None:
    """Parse one video to completion, updating its row as it goes.

    `reload_corpus=False` loads only the video just parsed, and leaves the
    corpus-wide identity pass to a later call. It exists for a BATCH: that
    pass reads every artifact in `out/` and resolves them together, so doing
    it after every recording costs 1+2+...+n artifact loads instead of n. At
    the 50-plus recordings the user is heading for that is hours of pure
    re-resolving. The web app, which ingests one video at a time, leaves it
    True and is unaffected.

    The DEFAULT is None, which asks the queue rather than assuming one video:
    a job with others still pending or running behind it defers, and the last
    one standing pays for the corpus -- the only one whose answer survives
    anyway. That is what makes a batch queued from the Ingest page cost one
    corpus pass instead of one per file, the same as `railbird ingest`, which
    says False outright because it knows its own length.

    Nothing is hidden by deferring it. The artifact carries the within-video
    resolution (CLAUDE.md: each artifact stands on its own), so the recording
    appears in the browser with its hands and its opponents straight away;
    what waits is only the join of one recording's opponents to another's,
    which no per-video pass could make anyway.

    `echo_progress` and `echo_phase` are for a caller with a terminal in front
    of it. The row is where the web page reads progress from, and the row is
    invisible to `railbird ingest`, which therefore printed one line per
    recording and nothing for the hour of parsing in between -- indistinguishable
    from a hang. Both are called in ADDITION to the row update and BEFORE its
    rate limit, so a caller that wants a smoother bar than PROGRESS_EVERY can
    have one and does its own throttling.
    """
    conn = connect(paths.db)
    last = [0.0]
    reloaded = [False]

    def on_progress(p: ParseProgress) -> None:
        import time
        if echo_progress is not None:
            echo_progress(p)
        now = time.monotonic()
        if now - last[0] < PROGRESS_EVERY:
            return
        last[0] = now
        conn.execute("UPDATE videos SET progress = ?, heartbeat_at = datetime('now')"
                     " WHERE video_id = ?", (p.fraction or 0.0, video_id))
        conn.commit()

    beat = [0.0]

    def on_phase(name: str) -> None:
        """Record the stage and keep the liveness clock ticking.

        The evidence pass calls this per frame, so it is rate-limited the same
        way progress is -- but the FIRST call for a new phase always lands, or
        a phase that finishes inside the window would never be seen.
        """
        import time
        if echo_phase is not None and name != on_phase.last:
            echo_phase(name)
        now = time.monotonic()
        if name == on_phase.last and now - beat[0] < PROGRESS_EVERY:
            return
        on_phase.last, beat[0] = name, now
        conn.execute("UPDATE videos SET phase = ?, heartbeat_at = datetime('now')"
                     " WHERE video_id = ?", (name, video_id))
        conn.commit()

    on_phase.last = None

    try:
        conn.execute(
            "UPDATE videos SET status='running', progress=0.0, error=NULL,"
            " heartbeat_at=datetime('now'), run_started_at=datetime('now'),"
            " phase='starting', sample_fps=?, parser_version=?"
            " WHERE video_id=?",
            (fps, PARSER_VERSION, video_id))
        conn.commit()
        out = paths.out / f"{video_id}.jsonl"
        # Crops of every low-confidence field, same as the CLI writes. Source
        # videos may be discarded after parsing, and once one is gone its frame
        # numbers stop being checkable -- the crop is then the only surviving
        # answer to "why did it read that?". Without this the web app ingested
        # videos whose flagged fields could never be reviewed at all.
        result = parse(video_path, out=out, fps=fps, workers=workers,
                       link_players=link_players, on_progress=on_progress,
                       on_phase=on_phase, resume=resume,
                       evidence_dir=paths.out / "evidence")
        # Reload the WHOLE corpus, not just the video that was parsed. An
        # opponent is only linked across recordings by a resolution that can
        # see every recording, so a new ingest changes identities in the
        # videos already loaded -- their seats have to be rewritten too. The
        # hand tables are cleared and replayed from the artifacts; the videos
        # rows are left alone because they hold what no artifact carries.
        do_reload = reload_corpus
        if do_reload is None:
            do_reload = not _others_queued(conn, video_id)
        if link_players and do_reload:
            reloaded[0] = True
            reload_whole_corpus(paths, conn, on_phase)
        else:
            # Either identity is off, or this is one recording of a batch and
            # the corpus pass is deferred (see `reload_corpus`). Load this
            # video alone and touch nothing else. The artifact already carries
            # a within-video resolution, so its opponents are named; they are
            # simply not yet joined to the other recordings'.
            on_phase("writing hands to the database")
            load_hands(conn, result.hands)
            if link_players:
                # ADDS this recording's identities without clearing the
                # others'. `load_players` clears every consensus alias by
                # design -- identity is corpus-wide, so a partial call with
                # the clear on deletes the identities of every recording it
                # was not given, and mid-batch that is all the earlier ones.
                # The corpus pass at the end is what clears and rewrites.
                load_players(conn, result.players, replace_aliases=False)
        if result.saw_no_tables:
            # A parse that never found a table is a failure, not an empty
            # success. Reporting `done` here is what left two recordings
            # sitting in the browser with no hands and nothing to explain why.
            raise NoTablesFound(
                f"No table window was found in any of the "
                f"{result.frames_read} sampled frames "
                f"({result.video.width}x{result.video.height}).\n\n"
                f"Window detection keys on the macOS traffic-light buttons, "
                f"so this means they were never recognised: a title bar "
                f"cropped out of the capture, a theme that draws them "
                f"differently, or a capture scale or colour profile outside "
                f"the range the detector handles.")
        conn.execute(
            "UPDATE videos SET status='done', progress=1.0, phase=NULL,"
            " heartbeat_at=datetime('now') WHERE video_id=?",
            (video_id,))
        conn.commit()
    except NoTablesFound as exc:
        # Expected enough to deserve a readable message rather than a
        # traceback: the cause is in the footage or the detector, and the
        # person reading it is looking at a browser, not a stack.
        conn.execute(
            "UPDATE videos SET status='failed', progress=1.0, error=?"
            " WHERE video_id=?", (str(exc), video_id))
        conn.commit()
    except Exception:
        # The row is the only place a failure can be seen from the browser, so
        # it carries the real reason rather than a generic one.
        conn.execute(
            "UPDATE videos SET status='failed', error=? WHERE video_id=?",
            (traceback.format_exc(limit=3), video_id))
        conn.commit()
    finally:
        # A deferred corpus pass has to be picked up by somebody. The success
        # path above does it, unless this job deferred to one still queued --
        # and a job that FAILED never got that far at all. So the last job
        # standing does it here whatever happened to its own parse: otherwise
        # a queue whose final recording failed would leave every identity at
        # the per-video scope, which is the state corpus-wide resolution
        # exists to replace, and nothing would revisit it. A caller that said
        # False is excluded -- it has its own end-of-batch call.
        if (link_players and not reloaded[0] and reload_corpus is None
                and not _others_queued(conn, video_id)):
            try:
                reload_whole_corpus(paths, conn, on_phase)
            except Exception:
                # Best effort. The artifact is written either way and
                # `railbird relink` re-runs this from it.
                pass
        conn.close()


def _others_queued(conn, video_id: str) -> bool:
    """Is another ingest waiting or running behind this one?

    Only unfinished rows count. The corpus pass reads every artifact in
    `out/`, so the one run after the LAST parse sees everything each earlier
    run would have seen, and the earlier runs' answers would have been thrown
    away by it in any case.
    """
    row = conn.execute(
        "SELECT COUNT(*) FROM videos WHERE video_id <> ?"
        "   AND status IN ('pending','running')", (video_id,)).fetchone()
    return bool(row[0])


def reload_whole_corpus(paths: Paths, conn, on_phase=None) -> int:
    """Re-resolve identity over every artifact in `out/` and replay the lot.

    Not just the video that was parsed. An opponent is only linked across
    recordings by a resolution that can see every recording, so a new ingest
    changes identities in the videos already loaded -- their seats have to be
    rewritten too. The hand tables are cleared and replayed from the
    artifacts; the `videos` rows are left alone because they hold what no
    artifact carries.

    Lifted out of `run` so a batch can pay for it once at the end rather than
    once per recording. Returns the number of hands loaded.
    """
    def phase(name):
        if on_phase is not None:
            on_phase(name)

    phase("reloading the corpus")
    hands, players = relink(paths.out, identity.decisions(conn))
    phase("writing hands to the database")
    rebuild(conn, HAND_TABLES)
    load_hands(conn, hands)
    load_players(conn, players)
    purge_orphan_players(conn)
    return len(hands)


def abandon_orphans(paths: Paths) -> int:
    """Fail a job whose owner is DEAD, and only that.

    The worker is a daemon thread, so it does not survive the server exiting.
    Nothing then ever updates its row and it reads 'running' for ever -- which
    in the browser is indistinguishable from a parse that is merely slow. The
    parse is cheap to repeat and writes no partial artifact, so the honest
    thing at startup is to call those dead and let them be re-run.

    WHAT THIS USED TO DO, and what it cost
    --------------------------------------
    It failed every row in 'running' or 'pending' unconditionally, at import
    of `server.app`. Two things follow that were measured on the user's
    machine rather than reasoned about:

      * `railbird ingest` runs in its OWN process and does not care about the
        web server. Starting the server while a batch was running therefore
        marked the batch's rows failed under it, with "the server stopped
        while this was parsing" -- a message that was simply false, since the
        parse was alive and went on to finish.
      * A 'pending' row is QUEUED, not mid-flight. Queuing 23 recordings from
        the ingest page and then restarting the server failed all 23 at 0%
        with "nothing was kept", when nothing had been attempted yet.

    Both were reported as lost parses. The rows were wrong; the work was not.

    THE TEST IS THE HEARTBEAT, which already exists
    -----------------------------------------------
    `run` stamps `heartbeat_at` on every progress tick and phase change, and
    `db/queries` already calls a job stalled past STALL_AFTER_S. The same
    clock answers this question: a row beating recently has a live owner,
    whoever owns it, so it is left alone. Only a row that has gone quiet is
    abandoned.

    A 'pending' row that never started has no heartbeat and no
    `run_started_at`. It is left PENDING rather than failed -- it is waiting,
    and saying "nothing was kept" of work never begun is a lie that costs the
    user a re-ingest they did not need.
    """
    conn = connect(paths.db)
    try:
        cur = conn.execute(
            "UPDATE videos SET status='failed', error=?"
            " WHERE status IN ('running','pending')"
            "   AND run_started_at IS NOT NULL"
            "   AND (heartbeat_at IS NULL"
            "        OR strftime('%s','now') - strftime('%s', heartbeat_at)"
            "           > ?)",
            ("interrupted: the process parsing this stopped. Nothing was "
             "kept; ingest it again.", STALL_AFTER_S))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# One parse at a time. Two concurrent ingests each open their own process
# pool, so on an 8-core box they oversubscribe it -- measured at load average
# 26 -- and then both re-decode their video for the evidence pass and both
# rebuild the whole corpus against the same SQLite file. Sequential is not a
# throughput sacrifice here: the work is CPU-bound and already parallel inside
# one parse, so two at once finish later than two in a row.
_INGEST_LOCK = threading.Lock()


@contextlib.contextmanager
def ingest_lock(paths: Paths, *, on_wait=None):
    """Hold the ingest lock across EVERY process on this machine.

    `_INGEST_LOCK` is a `threading.Lock`, so it serialises the web worker's
    own jobs and cannot see anything else. Two `railbird ingest` runs over the
    same folder is the case it misses, and that has happened: they
    oversubscribe the cores, both re-decode for the evidence pass, and both
    rebuild the same SQLite file underneath each other.

    `flock` on a file in the data directory covers both -- it is held by the
    open file description, so a second lock from the SAME process waits too,
    which is what keeps the thread lock and this one from disagreeing. The
    lock is advisory and dies with the process that holds it, so a killed
    parse leaves nothing to clean up. `on_wait` is called with the holder's
    pid when the lock is not free, so a caller can say what it is waiting for
    rather than looking hung.
    """
    paths.out.mkdir(parents=True, exist_ok=True)
    path = paths.out / ".ingest.lock"
    with open(path, "a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if on_wait is not None:
                fh.seek(0)
                on_wait(fh.read().strip() or "another process")
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid {os.getpid()}\n")
            fh.flush()
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _run_serialised(paths: Paths, video_id: str, video_path: Path, **kw) -> None:
    with _INGEST_LOCK, ingest_lock(paths):
        run(paths, video_id, video_path, **kw)


def start(paths: Paths, video_id: str, video_path: Path, **kw) -> threading.Thread:
    """Queue a parse. It waits for any parse already running.

    The row stays 'pending' until it gets the lock, which is what the UI shows
    while it waits -- a queued job must not look like a running one, or its
    elapsed clock counts time it has not had.
    """
    # Mark it queued BEFORE the thread starts. A re-ingest otherwise keeps the
    # status of its previous run, so a job waiting on the lock reads 'done'
    # with a full progress bar -- which is the opposite of the truth.
    conn = connect(paths.db)
    try:
        conn.execute(
            "UPDATE videos SET status='pending', progress=0.0, error=NULL,"
            " phase='queued', run_started_at=NULL WHERE video_id=?",
            (video_id,))
        conn.commit()
    finally:
        conn.close()
    t = threading.Thread(target=_run_serialised,
                         args=(paths, video_id, video_path),
                         kwargs=kw, daemon=True,
                         name=f"ingest-{video_id[:8]}")
    t.start()
    return t


# --- Rebuilding the corpus from its notes --------------------------------------
# Everything downstream of the frame is a pure function of the FrameStates a
# parse wrote to `out/<video_id>.notes.jsonl.gz`, so a change to hand
# boundaries, the action channel, the commitment channel or identity costs a
# gunzip rather than a re-read of the footage -- about ten seconds a recording
# against about three hours per hour of video. That was reachable only from
# the CLI, which meant the loop between changing a stat and seeing it was a
# terminal session; it is the loop the user runs most, so it belongs on the
# page they are already on.
_REBUILD_LOCK = threading.Lock()
_REBUILD: dict = {"state": "idle", "done": 0, "total": 0, "phase": "",
                  "error": None, "hands": None, "drift": []}


def rebuild_status() -> dict:
    with _REBUILD_LOCK:
        return dict(_REBUILD)


def _set(**kw) -> None:
    with _REBUILD_LOCK:
        _REBUILD.update(kw)


def rebuild_corpus(paths: Paths, *, link_players: bool = True) -> dict:
    """Replay every notes file in `out/`, then reload the database.

    Both halves, deliberately. `railbird rebuild` writes the artifacts and
    stops, which leaves the database describing the parse before the change
    -- the numbers on the page are the thing being rebuilt FOR, so a rebuild
    that does not reach them is half a job.

    Each recording's drift report is kept: a notes file predates today's
    dataclasses by definition, and what it turned out to be missing is part
    of reading any number that comes out of it.
    """
    from railbird.pipeline import rebuild_capture
    from railbird.stitch import capture_groups
    from railbird.db.load import recordings as _recordings

    notes = sorted(paths.out.glob("*.notes.jsonl.gz"))
    _set(state="running", done=0, total=len(notes), phase="starting",
         error=None, hands=None, drift=[])
    if not notes:
        _set(state="done", phase="no notes files to rebuild from")
        return rebuild_status()
    # The same lock a parse takes: this rewrites every artifact and clears the
    # hand tables, and doing that underneath a running ingest is how two
    # processes end up rebuilding one SQLite file.
    with ingest_lock(paths, on_wait=lambda who: _set(
            phase=f"waiting for the ingest already running ({who})")):
        # Rebuilt in CAPTURES, not one file at a time: a recording that was
        # stopped and started again holds one playing session in several
        # files, and a table is only joined across that seam by something
        # that can see both sides (railbird/stitch.py).
        conn = connect(paths.db)
        try:
            known = _recordings(conn, paths.out)
        finally:
            conn.close()
        captures = capture_groups(known)
        drift = []
        done = 0
        for i, capture in enumerate(captures, 1):
            names = ", ".join(r.video_id[:8] for r in capture)
            _set(phase=f"replaying {names} ({i}/{len(captures)} captures)")
            try:
                _, stitched, reports = rebuild_capture(
                    capture, out_dir=paths.out, link_players=link_players)
            except Exception as exc:
                # One unreadable notes file must not cost the other twenty-two,
                # for the same reason one bad recording does not stop a batch.
                drift.append(f"{names}: FAILED -- {exc}")
                done += len(capture)
                _set(done=done, drift=list(drift))
                continue
            for report in reports:
                if report.dropped or report.truncated:
                    drift.append(report.summary())
            for seam in stitched.seams:
                drift.append(f"joined across a recording break -- "
                             f"{seam.describe()}")
            done += len(capture)
            _set(done=done, drift=list(drift))
        _set(phase="joining opponents across the corpus")
        conn = connect(paths.db)
        try:
            hands = reload_whole_corpus(
                paths, conn, on_phase=lambda name: _set(phase=name))
        finally:
            conn.close()
    _set(state="done", phase="done", hands=hands)
    return rebuild_status()


def start_rebuild(paths: Paths, **kw) -> threading.Thread:
    """Run `rebuild_corpus` in the background. One at a time."""
    with _REBUILD_LOCK:
        if _REBUILD["state"] == "running":
            raise RuntimeError("a rebuild is already running")
        _REBUILD.update(state="running", done=0, total=0, phase="starting",
                        error=None, hands=None, drift=[])

    def work():
        try:
            rebuild_corpus(paths, **kw)
        except Exception:
            _set(state="failed", error=traceback.format_exc(limit=3),
                 phase="failed")

    t = threading.Thread(target=work, daemon=True, name="rebuild")
    t.start()
    return t
