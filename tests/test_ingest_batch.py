"""`railbird ingest` over a BATCH, which is where the corpus is headed.

The user is moving from a dozen recordings to fifty-plus, and three things
about a batch are different in kind from one ingest rather than merely bigger:

  * one unreadable file must not take the other forty-nine down,
  * a recording already parsed must not be parsed again, because a re-run of
    a long batch is the normal case and not the exception,
  * the corpus-wide identity pass must not run once per recording, because it
    reads every artifact in out/ and so costs 1+2+...+n passes over the
    corpus rather than n.

No video is decoded here. `jobs.run` is the boundary: everything above it is
batch bookkeeping, and that is what these pin.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import cli                                    # noqa: E402
from railbird.db.load import connect                        # noqa: E402
from railbird.export import write_hands                     # noqa: E402
from railbird.model import Hand, Seat, TableId              # noqa: E402
from railbird.pipeline import PARSER_VERSION                # noqa: E402
from server import jobs                                     # noqa: E402

TABLE = TableId("NLHA", "Purple", "17", 0.25, 0.50, 0.10, bracket_n=9)


def _root(n=3):
    """A data directory and `n` files that LOOK like recordings."""
    root = Path(tempfile.mkdtemp(prefix="railbird-batch-"))
    paths = jobs.Paths.under(root).ensure()
    vids = []
    for i in range(n):
        p = paths.uploads / f"rec{i}.mov"
        p.write_bytes(b"not really a video %d" % i)
        vids.append(p)
    return root, paths, vids


def _args(root, videos, **over):
    argv = ["ingest", "--data", str(root)] + [str(v) for v in videos]
    for flag, on in over.items():
        if on:
            argv.append("--" + flag.replace("_", "-"))
    return cli.build_parser().parse_args(argv)


def _fake_run(done=True):
    """Stand in for the parse, recording how it was called."""
    calls = []

    def run(paths, video_id, video_path, **kw):
        calls.append((video_id, kw))
        conn = connect(paths.db)
        conn.execute(
            "UPDATE videos SET status=?, progress=1.0 WHERE video_id=?",
            ("done" if done else "failed", video_id))
        conn.commit()
        conn.close()
    return run, calls


def _patch(monkeypatch, run=None, register=None, reload_corpus=None):
    if run is not None:
        monkeypatch.setattr(jobs, "run", run)
    if register is not None:
        monkeypatch.setattr(jobs, "register", register)
    if reload_corpus is not None:
        monkeypatch.setattr(jobs, "reload_whole_corpus", reload_corpus)


def test_one_unreadable_file_does_not_stop_the_batch(monkeypatch, capsys):
    """A file that cannot be probed is reported and skipped past.

    The whole reason `railbird ingest` exists in the foreground is that five
    recordings in this corpus were lost to a worker that took its jobs down
    with it. A batch of fifty gives fifty chances for one file to be
    truncated, still copying, or not a video at all, and losing the other
    forty-nine to it is the same failure in a new place.
    """
    root, paths, vids = _root(3)
    run, calls = _fake_run()

    def register(paths_, video, **kw):
        if video.name == "rec1.mov":
            raise OSError("moov atom not found")
        vid = video.stem + "0" * 10
        conn = connect(paths_.db)
        conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                     " progress, parser_version) VALUES (?,?,'pending',0.0,?)",
                     (vid, str(video), PARSER_VERSION))
        conn.commit()
        conn.close()
        return vid

    _patch(monkeypatch, run=run, register=register,
           reload_corpus=lambda *a, **kw: 0)
    code = cli.cmd_ingest(_args(root, vids))
    out = capsys.readouterr().out

    assert [c[0] for c in calls] == ["rec00000000000", "rec20000000000"], calls
    assert code == 1, "a batch with a failure in it must not report success"
    assert "2 of 3 parsed" in out, out
    print("bad file in a batch      ok (reported, the rest still parsed)")


def test_a_recording_this_parser_already_finished_is_not_parsed_again(
        monkeypatch, capsys):
    """Skipped on three conditions, and re-done when any of them lapses.

    Resuming spares the frame reading and nothing else: the evidence pass
    alone re-decodes the whole video, and the corpus pass re-reads every
    artifact. On a fifty-recording batch that is most of a day spent arriving
    back where it started.
    """
    root, paths, vids = _root(2)
    # rec0 is finished, by THIS parser, with its artifact on disk.
    from railbird.video import file_sha256
    vid0 = file_sha256(vids[0])[:16]
    conn = connect(paths.db)
    conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                 " progress, parser_version) VALUES (?,?,'done',1.0,?)",
                 (vid0, str(vids[0]), PARSER_VERSION))
    conn.commit()
    conn.close()
    hand = Hand(hand_id="h0", video_id=vid0, table_session_id="s0",
                table=TABLE, frame_start=0, frame_end=1,
                seats=[Seat(seat=0, name_raw="x")])
    write_hands(paths.out / f"{vid0}.jsonl", [hand])

    run, calls = _fake_run()

    def register(paths_, video, **kw):
        vid = file_sha256(video)[:16]
        conn = connect(paths_.db)
        conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                     " progress, parser_version) VALUES (?,?,'pending',0.0,?)",
                     (vid, str(video), PARSER_VERSION))
        conn.commit()
        conn.close()
        return vid

    _patch(monkeypatch, run=run, register=register,
           reload_corpus=lambda *a, **kw: 0)
    cli.cmd_ingest(_args(root, vids))
    out = capsys.readouterr().out
    assert len(calls) == 1, "the finished recording was parsed again"
    assert "already parsed" in out and "1 already done" in out, out

    # --again overrides it.
    calls.clear()
    cli.cmd_ingest(_args(root, vids, again=True))
    assert len(calls) == 2, "--again must parse the finished one too"

    # A parser that has moved on does NOT skip: footage is retained exactly
    # so it can be re-read when the CV improves.
    calls.clear()
    conn = connect(paths.db)
    conn.execute("UPDATE videos SET parser_version='v1-0-older' WHERE video_id=?",
                 (vid0,))
    conn.commit()
    conn.close()
    cli.cmd_ingest(_args(root, vids))
    assert len(calls) == 2, "a new parser must re-read every recording"
    print("already-parsed skip      ok (3 conditions, --again overrides)")


def test_the_corpus_identity_pass_runs_once_for_the_batch(monkeypatch, capsys):
    """Not once per recording, which is what made it quadratic.

    `relink` reads EVERY artifact in out/ and resolves them together, and
    its cost grows with the corpus rather than with the recording that
    triggered it. Run after each recording, a fifty-recording batch pays it
    fifty times over a corpus that is on average half its final size. It is
    deferred instead, and each recording's own hands are loaded as it
    finishes so nothing is invisible in the browser while it waits.

    Here the fake pass costs nothing, so the budget in RELINK_BUDGET can
    afford a checkpoint every time and the count is not the thing to assert.
    What must hold is that the batch ends with exactly one pass it did not
    have to afford -- see the budget test below for the cost rule.
    """
    root, paths, vids = _root(3)
    run, calls = _fake_run()
    passes = []

    def register(paths_, video, **kw):
        vid = video.stem + "0" * 10
        conn = connect(paths_.db)
        conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                     " progress, parser_version) VALUES (?,?,'pending',0.0,?)",
                     (vid, str(video), PARSER_VERSION))
        conn.commit()
        conn.close()
        return vid

    _patch(monkeypatch, run=run, register=register,
           reload_corpus=lambda *a, **kw: passes.append(1) or 0)
    cli.cmd_ingest(_args(root, vids))
    capsys.readouterr()

    assert passes, "the batch must end with a corpus pass"
    assert all(kw["reload_corpus"] is False for _v, kw in calls), calls
    assert 0 < cli.RELINK_BUDGET < 0.1, "checkpoints must stay a rounding error"
    print("corpus pass per batch    ok (the batch ends with one)")


def test_identity_checkpoints_stay_inside_their_budget(monkeypatch, capsys):
    """A checkpoint may not cost more than its share of the parsing.

    The rule used to be a fixed count -- one pass every ten recordings --
    which ignores the thing that grows. Measured on synthetic artifacts at
    corpus scale (docs/stats.md 61): a pass is 3 seconds at ten recordings
    and 177 at a hundred and twelve, so a fixed count pays the dear ones at
    the same rate as the cheap ones, 16.8 minutes of a 112-recording batch
    against 3.0 if it ran once.

    Dropping them outright was the other option and is wrong: a batch that
    dies with no checkpoint leaves every recording resolved against itself
    alone, 14,716 player records where there should be 2,081.
    """
    root, paths, vids = _root(12)
    inner, calls = _fake_run()
    passes = []
    # A fake clock. Every parse takes 100 ticks and every checkpoint 2, so
    # one checkpoint is affordable early and the next is not until enough
    # parsing has been done to pay for it: 2 ticks is 0.5% of 400.
    now = [0.0]

    def run(paths_, video_id, video_path, **kw):
        now[0] += 100.0
        return inner(paths_, video_id, video_path, **kw)

    def register(paths_, video, **kw):
        vid = video.stem + "0" * 10
        conn = connect(paths_.db)
        conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                     " progress, parser_version) VALUES (?,?,'pending',0.0,?)",
                     (vid, str(video), PARSER_VERSION))
        conn.commit()
        conn.close()
        return vid

    def reload_corpus(*a, **kw):
        passes.append(now[0])
        now[0] += 2.0
        return 0

    monkeypatch.setattr(cli.time, "monotonic", lambda: now[0])
    _patch(monkeypatch, run=run, register=register,
           reload_corpus=reload_corpus)
    cli.cmd_ingest(_args(root, vids))
    capsys.readouterr()

    # Checkpoints after recordings 1, 4 and 8 -- the first free, each one
    # after it once enough parsing has paid for the 2 ticks the last one
    # cost -- none after recording 12, and then the final pass the batch
    # always ends with.
    assert passes == [100.0, 402.0, 804.0, 1206.0], passes
    checkpoints = len(passes) - 1
    spent = 2.0 * checkpoints
    parsed_s = 100.0 * 12
    # Within one pass of the budget: the rule can only overshoot by the one
    # it had just judged affordable.
    assert spent <= cli.RELINK_BUDGET * parsed_s + 2.0, (spent, parsed_s)
    print("checkpoint budget        ok (2 checkpoints + the final pass)")


def test_identity_off_skips_the_corpus_pass_entirely(monkeypatch, capsys):
    """`--no-link` is the registry seam, and it must not be half-honoured."""
    root, paths, vids = _root(2)
    run, calls = _fake_run()
    passes = []

    def register(paths_, video, **kw):
        vid = video.stem + "0" * 10
        conn = connect(paths_.db)
        conn.execute("INSERT OR REPLACE INTO videos (video_id, path, status,"
                     " progress, parser_version) VALUES (?,?,'pending',0.0,?)",
                     (vid, str(video), PARSER_VERSION))
        conn.commit()
        conn.close()
        return vid

    _patch(monkeypatch, run=run, register=register,
           reload_corpus=lambda *a, **kw: passes.append(1) or 0)
    cli.cmd_ingest(_args(root, vids, no_link=True))
    capsys.readouterr()
    assert passes == [], "identity is off; nothing should resolve"
    assert all(kw["link_players"] is False for _v, kw in calls), calls
    print("--no-link                ok (no corpus pass at all)")


def test_the_phase_clock_splits_a_parse_by_phase():
    """Phases are timed separately, and a ticking phase counts once.

    The evidence pass reports its own progress through the same callback
    ("saving evidence crops (3/40)"), so without cutting the bracket off
    every tick would open a new phase and the report would be a list of
    forty one-second entries instead of one.
    """
    from railbird import cli

    written = []
    clock = cli._PhaseClock(write=written.append)
    clock("reading frames")
    clock("saving evidence crops (1/3)")
    clock("saving evidence crops (2/3)")
    clock("saving evidence crops (3/3)")
    names = [n for n, _t in clock.report()]
    assert names == ["reading frames", "saving evidence crops"]
    assert len(written) == 4, "every call still reaches the terminal"
