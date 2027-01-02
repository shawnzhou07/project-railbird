"""railbird command line.

    railbird parse videos/clip.mov --out out/clip.jsonl
    railbird render out/clip.jsonl --hand <id>
    railbird load   out/clip.jsonl --db out/railbird.db
    railbird probe  videos/clip.mov
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .db import identity
from .db.load import (HAND_TABLES, connect, load_hands, load_players,
                      load_video, purge_orphan_players, rebuild)
from .export import read_hands
from .pipeline import PARSER_VERSION, ParseProgress, parse, relink
from .registry import apply, observe, resolve
from .render import render
from .tracker import REJOIN_GAP_S
from .video import INGEST_FPS, VideoError, probe


def _progress(start: float):
    last = [0.0]

    def report(p: ParseProgress) -> None:
        now = time.monotonic()
        if now - last[0] < 0.5 and p.frames_done != p.frames_total:
            return
        last[0] = now
        frac = p.fraction
        bar = eta = ""
        if frac is not None:
            filled = int(frac * 24)
            bar = " [%s%s] %3.0f%%" % ("#" * filled, "." * (24 - filled), frac * 100)
            # Parsing runs at a steady rate per sampled frame, so elapsed over
            # fraction is an honest estimate rather than a guess. Withheld
            # under 1% done, where it is dominated by startup.
            if frac >= 0.01:
                eta = "  eta %s" % _hms(int((now - start) * (1 - frac) / frac * 1000))
        sys.stderr.write(
            "\r  %d frames  t=%s%s  %d tables  %.0fs elapsed%s   "
            % (p.frames_done, _hms(p.t_ms), bar, p.tables_seen, now - start, eta))
        sys.stderr.flush()

    return report


def _hms(ms: int) -> str:
    s = ms // 1000
    return "%d:%02d:%02d" % (s // 3600, (s // 60) % 60, s % 60)


def cmd_probe(args) -> int:
    info = probe(args.video)
    print("%s\n  %dx%d  %.3f fps  %.1fs  sha256 %s\n  video_id %s"
          % (info.path, info.width, info.height, info.fps, info.duration,
             info.sha256, info.video_id))
    return 0


class _PhaseClock:
    """Time each phase of a parse, so the ingest cost can be split up.

    Ingest speed is the project's first priority and the only number anyone
    has for it is the whole parse. Reading frames is one of five phases --
    tracking, identity, the evidence pass (which re-decodes the video) and
    the artifact write follow it -- and none of them had ever been timed
    separately, so every speed argument has been about the one phase that was
    visible. This costs a clock read per phase change.

    Phases repeat their name with a counter in brackets while they run
    ("saving evidence crops (3/40)"), so the name is cut at the bracket and
    the time accumulates against the phase, not against each tick of it.
    """

    def __init__(self, write=None):
        self._write = write if write is not None else (
            lambda name: sys.stderr.write(f"\n{name}\n"))
        self._elapsed: dict[str, float] = {}
        self._order: list[str] = []
        self._current: str | None = None
        self._since = time.monotonic()

    def __call__(self, name: str) -> None:
        self._write(name)
        short = name.split(" (")[0]
        if short == self._current:
            return
        self._close()
        self._current = short
        if short not in self._elapsed:
            self._elapsed[short] = 0.0
            self._order.append(short)

    def _close(self) -> None:
        now = time.monotonic()
        if self._current is not None:
            self._elapsed[self._current] += now - self._since
        self._since = now

    def report(self) -> list[tuple[str, float]]:
        self._close()
        self._current = None
        return [(n, self._elapsed[n]) for n in self._order]

    def print_report(self, out=None) -> None:
        rows = self.report()
        total = sum(t for _n, t in rows)
        if not rows or total <= 0:
            return
        out = out or sys.stdout
        print("timing    %.0fs total" % total, file=out)
        for name, t in rows:
            print("            %-24s %6.0fs  %3.0f%%"
                  % (name, t, 100 * t / total), file=out)


def cmd_parse(args) -> int:
    started = time.monotonic()
    clock = _PhaseClock()
    out = Path(args.out) if args.out else None
    # Videos get deleted; crops are the only way to audit a parse afterwards.
    evidence_dir = None if args.no_evidence else (
        (out.parent if out else Path("out")) / "evidence")
    result = parse(args.video, out=out, start=args.start,
                   duration=args.duration, on_progress=_progress(started),
                   workers=args.workers, link_players=not args.no_link,
                   evidence_dir=evidence_dir, resume=args.resume,
                   on_phase=clock)
    sys.stderr.write("\n")

    counts = result.validity_counts
    total = len(result.hands)
    print("video     %s  (%dx%d, %.1fs)" % (result.video.video_id,
          result.video.width, result.video.height, result.video.duration))
    print("frames    %d read at %g fps" % (result.frames_read, INGEST_FPS))
    print("tables    %d session(s)" % len(result.sessions))
    for s in result.sessions:
        print("            %s %s  frames %d-%d  %d hands"
              % (s.table.pool, s.table.table_no, s.frame_start, s.frame_end,
                 sum(1 for h in result.hands if h.table_session_id == s.table_session_id)))
    ok = counts.get("ok", 0)
    print("hands     %d  (%d ok, %d partial, %d invalid)"
          % (total, ok, counts.get("partial", 0), counts.get("invalid", 0)))
    if total:
        print("          %.0f%% complete, %.0f%% flagged"
              % (100 * ok / total, 100 * (total - ok) / total))
    # An empty action list must not read as "nobody did anything".
    if not any(h.actions for h in result.hands):
        print("actions   none witnessed (see video.py on what the rate can see)")
    if result.players:
        multi = [p for p in result.players if len(p.table_sessions) > 1]
        print("players   %d distinct, %d seen at more than one table"
              % (len(result.players), len(multi)))
        for p in multi:
            print("            %-22s %d tables, %d hands, %.0f%% of reads agreed"
                  % (p.name + (" [hero]" if p.is_hero else ""),
                     len(p.table_sessions), len(p.hand_ids), 100 * p.confidence))
    else:
        print("players   identity resolution off")
    if evidence_dir is not None:
        print("evidence  %d crops in %s" % (result.evidence_kept, evidence_dir))
    clock.print_report()
    if out:
        print("wrote     %s" % out)
        if args.db:
            conn = connect(args.db)
            # The artifact knows only the video_id; everything else about the
            # source has to come from the probe done at parse time.
            load_video(conn, result.video, status="done", progress=1.0,
                       parser_version=PARSER_VERSION, path=str(args.video))
            # Every artifact beside this one, re-resolved as one corpus, so an
            # opponent met in an earlier recording comes back as the same
            # player. This used to rebuild from the single artifact just
            # parsed, which silently deleted every other video in the
            # database -- the CLI could only ever hold one.
            hands, players = relink(out.parent,
                                    identity.decisions(conn))
            rebuild(conn, HAND_TABLES)
            n = load_hands(conn, hands)
            load_players(conn, players)
            purge_orphan_players(conn)
            conn.close()
            print("loaded    %d hands from %d artifact(s) into %s"
                  % (n, len(list(out.parent.glob("*.jsonl"))), args.db))
    return 0


def cmd_truth(args) -> int:
    """Score a parse against the hands a person checked by eye.

    CLAUDE.md has documented `railbird truth` for a while. This is it, and it
    is the only measurement here that is not the parser marking its own work:
    every other number is self-consistency, and a reading can be perfectly
    self-consistent and wrong.

    Exits non-zero on a WRONG finding only. A `missing` is the badge
    channel's sampling limit -- a chip label is legible on about 13% of lit
    seat-frames -- so failing a run on one would fail every run.
    """
    from . import truth, truth_compare

    tf = truth.parse_file(args.truth)
    out = Path(args.artifact) if args.artifact else \
        _data_root() / "out" / f"{tf.video_id}.jsonl"
    if not out.exists():
        print(f"no artifact for video {tf.video_id}: {out}", file=sys.stderr)
        return 1
    text, wrong = truth_compare.report(tf, read_hands(out),
                                       verbose=args.verbose)
    print(text)
    return 1 if wrong else 0


def cmd_rebuild(args) -> int:
    """Re-run the tracker over a parse's notes, with no video.

    CLAUDE.md has described `railbird rebuild out/` since before there was
    one. This is it, and what makes it possible is that `parse` now streams
    its FrameStates to `out/<video_id>.notes.jsonl.gz` as it reads them: every
    stage after the frame is a pure function of those, so a CV change
    downstream of the pixels can be applied to an already-parsed recording
    for the cost of a gunzip.
    """
    from .pipeline import rebuild, rebuild_capture

    root = Path(args.notes)
    targets = sorted(root.glob("*.notes.jsonl.gz")) if root.is_dir() \
        else [root]
    if not targets:
        print(f"no notes files in {args.notes}", file=sys.stderr)
        return 1

    # Recordings are rebuilt in CAPTURES -- the files of one playing session,
    # which is often several, because the recording gets stopped and started
    # again. Only a whole capture can join a table across that seam, since the
    # join needs both sides visible at once, exactly as corpus-wide identity
    # does (pipeline.relink).
    captures = _captures(root, targets, args)
    total = 0
    for capture in captures:
        if len(capture) == 1 and capture[0].started_at is None:
            notes = capture[0].notes
            out = replay_artifact(notes) if args.out is None else Path(args.out)
            result, report = rebuild(notes, out=out,
                                     link_players=not args.no_link,
                                     rejoin_gap_s=args.rejoin_gap)
            print(report.summary())
            print(f"  {len(result.hands)} hands from {result.frames_read} "
                  f"frames -> {out}")
            total += len(result.hands)
            continue
        results, stitched, drift = rebuild_capture(
            capture, out_dir=root if root.is_dir() else capture[0].notes.parent,
            link_players=not args.no_link, rejoin_gap_s=args.rejoin_gap)
        # The drift report is printed before the counts, never after: a notes
        # file predates today's dataclasses by definition, and what it was
        # missing is part of reading everything below it.
        for report in drift:
            print(report.summary())
        for seam in stitched.seams:
            print(f"  joined {seam.describe()}")
        for refusal in stitched.refused:
            print(f"  not joined -- {refusal}")
        if stitched.within:
            gaps = sorted(w.gap_s for w in stitched.within)
            print(f"  rejoined {len(gaps)} seams within a recording, "
                  f"{gaps[0]:.1f}-{gaps[-1]:.1f}s")
        for rec in capture:
            result = results[rec.video_id]
            print(f"  {len(result.hands)} hands from {result.frames_read} "
                  f"frames -> {rec.video_id}.jsonl")
            total += len(result.hands)
    if len(targets) > 1:
        print(f"{total} hands from {len(targets)} recordings in "
              f"{len(captures)} captures")
    return 0


def _captures(root: Path, targets: list[Path], args) -> list[list]:
    """Group the notes files to rebuild into captures.

    Falls back to one capture per file -- today's behaviour exactly -- when
    there is no database to read the recording clocks from, or when stitching
    is switched off. Says so rather than silently doing less.
    """
    from . import stitch
    from .db.load import connect, recordings

    if args.no_stitch:
        return [[stitch.Recording(video_id=p.name.split(".")[0], notes=p)]
                for p in targets]
    notes_dir = root if root.is_dir() else root.parent
    db = Path(args.db) if args.db else notes_dir / "railbird.db"
    if not db.exists():
        print(f"no database at {db}: rebuilding each recording on its own, so "
              f"a table split across two recordings stays split", file=sys.stderr)
        return [[stitch.Recording(video_id=p.name.split(".")[0], notes=p)]
                for p in targets]
    conn = connect(db)
    try:
        # Clocks come from the database; the notes to rebuild come from where
        # the user pointed. They are usually the same folder and need not be.
        known = {r.notes: r for r in recordings(conn, notes_dir)}
    finally:
        conn.close()
    wanted = [known.get(p) or stitch.Recording(video_id=p.name.split(".")[0],
                                               notes=p) for p in targets]
    return stitch.capture_groups(wanted)


def replay_artifact(notes: Path) -> Path:
    """out/x.notes.jsonl.gz -> out/x.jsonl, the artifact it rebuilds."""
    return notes.parent / (notes.name[:-len(".notes.jsonl.gz")] + ".jsonl")


def cmd_ingest(args) -> int:
    """Parse recordings WHERE THEY ARE, with no copy and no browser.

    The web page ingests by upload: the browser POSTs each file and the
    server streams it into the data directory before anything is parsed.
    For one recording off a phone that is the right shape. For a sitting
    already sitting on the same disk it is a pure waste -- twenty-three
    files of several gigabytes each, copied from one folder to another on
    the same machine, before the first frame is read.

    This registers each file at the path it already occupies -- the `videos`
    row has carried a path all along -- and runs the same job the web worker
    runs, so the ingest page shows the same progress and the same errors.
    Serially and in the foreground, which is also the point: the five
    recordings lost in this corpus died because a reloading web worker took
    its jobs down with it.
    """
    from server import jobs

    root = Path(args.data).expanduser() if args.data else _data_root()
    paths = jobs.Paths.under(root).ensure()
    videos = _video_files(args.paths)
    if not videos:
        print("no video files in " + ", ".join(args.paths), file=sys.stderr)
        return 1

    print(f"{len(videos)} recording(s) -> {root}")
    failed = skipped = parsed = 0
    # Seconds spent parsing, and seconds spent on identity checkpoints. The
    # second is held under RELINK_BUDGET of the first.
    parse_s = relink_s = 0.0
    link = not args.no_link
    for n, video in enumerate(videos, 1):
        print(f"\n[{n}/{len(videos)}] {video.name}")
        if not args.again and _already_parsed(paths, video):
            print("  already parsed by this parser; skipping "
                  "(--again to do it anyway)")
            skipped += 1
            continue
        try:
            video_id = jobs.register(
                paths, video, allow_incomplete=args.allow_incomplete)
        except Exception as exc:                     # unreadable file
            print(f"  cannot read: {exc}", file=sys.stderr)
            failed += 1
            continue
        # The same bar `railbird parse` draws. Without it the only output
        # between one recording and the next was the heading above, and a
        # recording takes roughly three hours per hour of footage -- so a
        # working ingest and a hung one looked identical from the terminal.
        #
        # The corpus-wide identity pass is NOT run per recording: see
        # RELINK_BUDGET. A failure in one recording still leaves the batch
        # running -- jobs.run writes the reason on the row and returns -- so
        # fifty recordings do not come down with one unreadable file.
        started = time.monotonic()
        clock = _PhaseClock(
            write=lambda name: sys.stderr.write(f"\n  {name}\n"))
        # Across processes, not just across this one's threads: two ingests
        # over the same folder oversubscribe the cores and rebuild the same
        # SQLite file underneath each other, and that has happened.
        with jobs.ingest_lock(paths, on_wait=lambda who: print(
                f"  waiting for the ingest already running ({who})")):
            jobs.run(paths, video_id, video, workers=args.workers,
                     link_players=link, resume=not args.restart,
                     reload_corpus=False,
                     echo_progress=_progress(started),
                     echo_phase=clock)
        sys.stderr.write("\n")
        clock.print_report()
        row = _video_row(paths.db, video_id)
        print(f"  {row['status']}" + (f": {row['error']}" if row["error"] else ""))
        if row["status"] == "done":
            parsed += 1
        else:
            failed += 1
        parse_s += time.monotonic() - started
        # A checkpoint is taken while the checkpoints so far have cost less
        # than their share of the parsing they protect. Measured, not
        # counted: a pass gets dearer as the corpus grows, so this takes
        # them often while they are cheap and rarely once they are not. It
        # can overshoot by one pass, which by the test it just passed was
        # affordable.
        # Not after the LAST recording: the unconditional pass below is
        # moments away and would repeat it over the same artifacts.
        if (link and parsed and n < len(videos)
                and relink_s <= RELINK_BUDGET * parse_s):
            mark = time.monotonic()
            _relink(paths)
            relink_s += time.monotonic() - mark

    # Once at the end, whatever the budget said: this is the pass the batch
    # exists to end with, and every one before it was only insurance. Skipped
    # recordings count too -- a batch rerun that parses nothing still has to
    # join the identities, because the last batch may have died before its
    # own final pass.
    if link and (parsed or skipped):
        _relink(paths)

    print(f"\n{parsed} of {len(videos)} parsed"
          + (f", {skipped} already done" if skipped else "")
          + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


# What a batch may spend on corpus-wide identity CHECKPOINTS, as a share of
# what it spends parsing.
#
# The pass reads EVERY artifact in out/ and resolves them together, so its
# cost grows with the corpus and not with the recording that triggered it.
# It used to run every ten recordings, and on a 112-recording batch that is
# eleven passes over an average of sixty artifacts each. MEASURED on
# synthetic artifacts at corpus scale (112 recordings, 27,328 hands, 2,081
# players; docs/stats.md 61): 16.8 minutes of relinking, against 3.0 minutes
# if it ran once at the end.
#
# Only the LAST pass does any lasting work -- the batch ends with one
# whatever happens. Every pass before it is insurance against the batch
# dying, and what it insures is real: with no checkpoint at all a dead batch
# leaves every recording resolved only against itself, which is 14,716
# player records where there should be 2,081. That is not a stale opponents
# page, it is a wrong one, and this project's batches do die.
#
# So the checkpoints stay and the COUNT goes. A fixed count ignores what a
# pass costs, which is the thing that grows: at ten recordings a pass is 3
# seconds and at a hundred it is nearly three minutes, and the fixed count
# pays the late ones at the same rate as the early ones. A budget buys the
# cheap ones freely and the dear ones rarely, which is the right way round,
# and it needs no re-tuning as the corpus grows.
#
# At 0.5%, on the batch measured above, this takes MORE checkpoints than the
# count did and spends about a quarter of the time doing it -- better on
# both axes -- because it front-loads them while they are cheap.
#
# Recovery when a batch does die is one command, `railbird load <out dir>`,
# and re-running the ingest does it too: the final pass runs even when the
# re-run parses nothing.
RELINK_BUDGET = 0.005


def _relink(paths) -> None:
    from server import jobs

    conn = connect(paths.db)
    try:
        sys.stderr.write("\n  joining opponents across the corpus\n")
        n = jobs.reload_whole_corpus(
            paths, conn,
            on_phase=lambda name: sys.stderr.write(f"  {name}\n"))
        print(f"  {n} hands in the database")
    finally:
        conn.close()


def _already_parsed(paths, video: Path) -> bool:
    """True when this exact file has a finished parse from THIS parser.

    A batch of fifty recordings will be re-run -- after a crash, after a new
    recording is added, after a CV change -- and without this every re-run
    pays for the ones already done. Resuming spares the frame reading but not
    the rest: the evidence pass alone re-decodes the whole video.

    Three things all have to hold, so this never hides stale work: the row is
    `done`, it was parsed by the parser running now, and the artifact it
    claims to have written is on disk. A CV change moves PARSER_VERSION and
    every recording is parsed again, which is the behaviour the project needs
    -- footage is retained exactly so it can be re-read.
    """
    from .video import file_sha256

    try:
        video_id = file_sha256(video)[:16]
    except OSError:
        return False
    conn = connect(paths.db)
    try:
        row = conn.execute(
            "SELECT status, parser_version FROM videos WHERE video_id=?",
            (video_id,)).fetchone()
    finally:
        conn.close()
    return bool(row
                and row["status"] == "done"
                and row["parser_version"] == PARSER_VERSION
                and (paths.out / f"{video_id}.jsonl").exists())


def _data_root() -> Path:
    """Where the web app keeps its data, without importing the app."""
    import os
    return Path(os.environ.get("RAILBIRD_DATA",
                               Path.home() / "railbird-data")).expanduser()


def _video_files(paths: list[str]) -> list[Path]:
    """Shared with the web app's /api/ingest-path -- see server.jobs."""
    from server.jobs import video_files
    return video_files(paths)


def _video_row(db: Path, video_id: str):
    conn = connect(db)
    try:
        return conn.execute(
            "SELECT status, error FROM videos WHERE video_id=?",
            (video_id,)).fetchone()
    finally:
        conn.close()


def cmd_render(args) -> int:
    hands = list(read_hands(args.jsonl))
    if args.hand:
        hands = [h for h in hands if h.hand_id.startswith(args.hand)]
        if not hands:
            print("no hand matching %r" % args.hand, file=sys.stderr)
            return 1
    elif not args.all:
        hands = hands[:1]
    for i, h in enumerate(hands):
        if i:
            print("\n" + "=" * 70 + "\n")
        print(render(h))
    return 0


def cmd_players(args) -> int:
    hands = list(read_hands(args.jsonl))
    players = resolve(observe(hands))
    print("%-24s %6s %6s %6s  %s"
          % ("resolved name", "tables", "hands", "agree", "variants"))
    for p in players:
        if args.multi_table and len(p.table_sessions) < 2:
            continue
        variants = ", ".join("%s(%d)" % v for v in p.variants[:4])
        print("%-24s %6d %6d %5.0f%%  %s"
              % (p.name + (" [hero]" if p.is_hero else ""), len(p.table_sessions),
                 len(p.hand_ids), 100 * p.confidence, variants))
    return 0


def cmd_load(args) -> int:
    conn = connect(args.db)
    # Resolve identities and APPLY them before loading, so the player_id on
    # every seat and the player rows come from one and the same resolution
    # pass. Re-running resolution is a supported step, and the ids it produces
    # will not match an artifact written under an older one -- trusting the
    # baked-in ids leaves hand_players pointing at players that the load never
    # writes.
    #
    # A DIRECTORY resolves every artifact in it as one corpus, which is what
    # links an opponent across recordings. A single file still works and still
    # loads only that video, but then an opponent in it cannot be joined to
    # one in any other.
    target = Path(args.jsonl)
    decisions = identity.decisions(conn)
    if target.is_dir():
        hands, players = relink(target, decisions)
    else:
        hands = list(read_hands(target))
        players = resolve(observe(hands), decisions=decisions)
        apply(hands, players)
    rebuild(conn, HAND_TABLES if target.is_dir() else None)
    n = load_hands(conn, hands)
    load_players(conn, players)
    purge_orphan_players(conn)
    conn.close()
    print("loaded %d hands and %d players into %s" % (n, len(players), args.db))
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    from server.app import app
    print("railbird on http://%s:%d  (ctrl-c to stop)" % (args.host, args.port))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="railbird", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="resolution, fps, duration, hash")
    p.add_argument("video")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("parse", help="video -> hand records")
    p.add_argument("video")
    p.add_argument("--out", help="JSONL artifact to write")
    p.add_argument("--db", help="also rebuild this SQLite database from the JSONL")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    p.add_argument("--duration", type=float, default=None, help="seconds to read")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel frame readers (default: cores-1, max 8; 1 to disable)")
    p.add_argument("--no-evidence", action="store_true",
                   help="skip saving cropped source regions for doubtful fields")
    p.add_argument("--no-link", action="store_true",
                   help="skip opponent identity resolution (registry.py seam)")
    p.add_argument("--resume", action="store_true",
                   help="continue a parse that died, from the frames it kept")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("ingest",
                       help="parse recordings in place, no upload and no copy")
    p.add_argument("paths", nargs="+", help="video files, or folders of them")
    p.add_argument("--data", help="data directory (default: $RAILBIRD_DATA "
                                  "or ~/railbird-data)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--restart", action="store_true",
                   help="re-read frames a previous attempt already kept")
    p.add_argument("--again", action="store_true",
                   help="re-parse recordings this parser has already finished")
    p.add_argument("--no-link", action="store_true",
                   help="skip opponent identity resolution (registry.py seam)")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="parse a file that stops short of its own duration "
                        "instead of refusing it as a half-finished copy")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser(
        "truth", help="score a parse against hands checked by eye")
    p.add_argument("truth", help="a file from the truth/ folder")
    p.add_argument("artifact", nargs="?",
                   help="the JSONL to score; default is the one named by the "
                        "truth file's video id, under the data folder")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show the lines that agree as well as the ones that "
                        "do not")
    p.set_defaults(func=cmd_truth)

    p = sub.add_parser("rebuild", help="notes -> hand records, without the video")
    p.add_argument("notes", help="a .notes.jsonl.gz, or a directory of them")
    p.add_argument("--out", help="artifact to write (default: beside the notes)")
    p.add_argument("--no-link", action="store_true",
                   help="skip opponent identity resolution (registry.py seam)")
    p.add_argument("--db", help="database to read each recording's start time "
                                "from, so a table can be joined across a "
                                "recording that stopped and restarted "
                                "(default: railbird.db beside the notes)")
    p.add_argument("--no-stitch", action="store_true",
                   help="rebuild each recording on its own, never joining a "
                        "table across two of them")
    p.add_argument("--rejoin-gap", type=float, metavar="SECONDS",
                   default=REJOIN_GAP_S,
                   help="how far apart two spans of one table may be, within "
                        "one recording, and still be rejoined where the "
                        "roster and the stacks say it carried on -- a window "
                        "the detector lost, not a table that was left "
                        f"(default: {REJOIN_GAP_S:.0f}s)")
    p.add_argument("--no-rejoin", action="store_const", const=None,
                   dest="rejoin_gap",
                   help="never rejoin a table within one recording")
    p.set_defaults(func=cmd_rebuild)

    p = sub.add_parser("render", help="print a hand as text")
    p.add_argument("jsonl")
    p.add_argument("--hand", help="hand id prefix")
    p.add_argument("--all", action="store_true", help="render every hand")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("serve", help="local web app: upload, progress, browse")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("players", help="resolved identities in a JSONL artifact")
    p.add_argument("jsonl")
    p.add_argument("--multi-table", action="store_true",
                   help="only those seen at more than one table")
    p.set_defaults(func=cmd_players)

    p = sub.add_parser("load", help="JSONL -> SQLite (derived, rebuilt from scratch)")
    p.add_argument("jsonl", help="an artifact, or a directory of them to link "
                                 "as one corpus")
    p.add_argument("--db", default="out/railbird.db")
    p.set_defaults(func=cmd_load)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except VideoError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
