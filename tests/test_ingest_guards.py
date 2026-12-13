"""Two ways an ingest goes wrong before a single frame is read.

Both have happened to this corpus. A copy that stopped a third of the way in
parsed to the end of what it held and reported `done`, and two `railbird
ingest` processes over the same folder ran at once, oversubscribing the cores
and rebuilding the same SQLite file underneath each other.
"""

import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import video as video_mod                     # noqa: E402
from server import jobs                                     # noqa: E402

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe are needed to make a real file to truncate")


def _clip(path: Path, seconds: int = 20) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", f"testsrc=size=320x240:rate=10:duration={seconds}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(path), "-y"], check=True)
    return path


@needs_ffmpeg
def test_a_whole_recording_passes_the_end_check(tmp_path):
    whole = _clip(tmp_path / "whole.mov")
    video_mod.check_complete(whole, tolerance_s=5.0)        # does not raise
    assert video_mod.last_readable_t(whole, tolerance_s=5.0) >= 14.0


@needs_ffmpeg
def test_a_copy_that_stopped_half_way_is_refused(tmp_path):
    """The container still claims the full duration -- the index is written at
    the front -- so the only test that works is looking at the end."""
    whole = _clip(tmp_path / "whole.mov")
    cut = tmp_path / "cut.mov"
    cut.write_bytes(whole.read_bytes()[: len(whole.read_bytes()) // 3])

    assert video_mod.probe(cut).duration == pytest.approx(
        video_mod.probe(whole).duration), "the header lies, which is the point"
    with pytest.raises(video_mod.IncompleteVideo):
        video_mod.check_complete(cut, tolerance_s=5.0)


@needs_ffmpeg
def test_register_refuses_it_before_a_row_exists(tmp_path):
    """Refused at registration, so a half file never becomes a `videos` row
    and never produces an artifact that looks like a short session."""
    paths = jobs.Paths.under(tmp_path).ensure()
    # Longer than video.END_TOLERANCE_S by a margin, so the default
    # tolerance is what is being tested rather than a value passed in.
    whole = _clip(paths.uploads / "whole.mov", seconds=90)
    cut = paths.uploads / "cut.mov"
    cut.write_bytes(whole.read_bytes()[: len(whole.read_bytes()) // 3])

    with pytest.raises(video_mod.IncompleteVideo):
        jobs.register(paths, cut)
    assert jobs.register(paths, cut, allow_incomplete=True), \
        "and parsing it anyway stays possible, because some footage is all " \
        "there is"


def _hold(root: str, started, release):
    paths = jobs.Paths.under(root)
    with jobs.ingest_lock(paths):
        started.set()
        release.wait(10)


def test_the_ingest_lock_holds_across_processes():
    """`_INGEST_LOCK` is a threading.Lock and cannot see another process.
    `flock` can, which is the whole fix."""
    root = tempfile.mkdtemp(prefix="railbird-lock-")
    jobs.Paths.under(root).ensure()
    ctx = mp.get_context("spawn")
    started, release = ctx.Event(), ctx.Event()
    other = ctx.Process(target=_hold, args=(root, started, release))
    other.start()
    try:
        assert started.wait(30), "the other process never took the lock"
        waited = []
        paths = jobs.Paths.under(root)
        t0 = time.monotonic()
        # Let the holder go only once this process is already blocked, so
        # the test cannot pass by taking a lock nobody was holding.
        threading.Timer(0.5, release.set).start()
        with jobs.ingest_lock(paths, on_wait=waited.append):
            assert waited, "it should have reported who it was waiting for"
            assert "pid" in waited[0]
            assert 0.4 < time.monotonic() - t0 < 30
    finally:
        release.set()
        other.join(10)
