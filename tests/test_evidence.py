"""How much of a recording the evidence pass decodes, and that it is the same
pixels either way.

The pass exists because source videos are deleted (CLAUDE.md). What it used
to do was decode the whole recording a second time, sequentially, whatever
was wanted out of it -- measured at 8.7x realtime on a 2346x1736 file, which
is about seven minutes per hour of footage.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess

import pytest

from railbird import evidence
from railbird.evidence import Want, _plan_reads, _runs, _split

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe are needed to decode anything")


def test_runs_join_what_is_cheaper_to_read_through():
    assert _runs([5], 10) == [(5, 5)]
    assert _runs([5, 8, 30], 10) == [(5, 8), (30, 30)]
    assert _runs([5, 8, 30], 25) == [(5, 30)]
    assert _runs([0, 100, 200], 1) == [(0, 0), (100, 100), (200, 200)]


def test_dense_wants_keep_the_single_pass():
    """Seeking past a short gap costs more than reading it.

    A seek lands on the keyframe at or before the target and decodes
    forward, so it is charged a keyframe interval. With wants every few
    frames the seeks would decode more than one pass does, and the planner
    has to say so -- this is the case the old unconditional single pass was
    right about.
    """
    wanted = list(range(0, 900, 5))
    assert _plan_reads(wanted, 8.0, 8.0) == [(0, wanted[-1])]


def test_sparse_wants_are_sought():
    """One frame every few minutes is not worth decoding the gaps for.

    `plan` prefers the EARLIEST frame of a hand that shows a problem and
    stops at PER_HAND, so a hand whose seat reads badly all the way through
    contributes one frame out of its forty.
    """
    wanted = [10, 4000, 9000]
    assert _plan_reads(wanted, 8.0, 8.0) == [(10, 10), (4000, 4000),
                                             (9000, 9000)]


def test_an_unreadable_keyframe_spacing_keeps_the_single_pass():
    assert _plan_reads([10, 4000], 8.0, None) == [(0, 4000)]
    assert _plan_reads([10, 4000], 8.0, 0.0) == [(0, 4000)]
    assert _plan_reads([], 8.0, 8.0) == []


def test_split_gives_every_worker_something_and_cuts_nothing_tiny():
    assert _split([(0, 999)], 4) == [(0, 249), (250, 499), (500, 749),
                                     (750, 999)]
    assert _split([(0, 9), (50, 59)], 2) == [(0, 9), (50, 59)]
    assert _split([(7, 7)], 4) == [(7, 7)]
    assert _split([(0, 99)], 1) == [(0, 99)]


@needs_ffmpeg
def test_the_crops_are_the_same_pixels_however_the_video_was_read(tmp_path):
    """A frame reached by a seek is the frame a single pass would have given.

    This is the whole safety of the change: the pass may now decode a
    fraction of the recording, in several processes, and the crops it writes
    have to be byte-identical to the ones it wrote when it read the file
    from end to end.
    """
    from railbird.video import iter_frames, probe

    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=320x240:rate=30:duration=20",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-g", "30", str(video)], check=True)
    info = probe(video)

    wanted = [2, 61, 140]
    wants = [Want(i, (10, 10, 60, 20), f"seat:{k + 1}", "name", f"hand{k}")
             for k, i in enumerate(wanted)]
    # Sparse enough that the planner seeks rather than reading through.
    assert len(_plan_reads(wanted, 8.0, info and 1.0)) == 3

    out = tmp_path / "evidence"
    made = evidence.capture(video, wants, out, fps=8.0, info=info, workers=3)
    assert [e.frame for e in made] == wanted, "crops must stay in frame order"

    # The same boxes, cut out of one sequential read of the same file.
    want_by_frame = {w.frame_index: w for w in wants}
    expected = {}
    for index, _t_ms, frame in iter_frames(video, fps=8.0, info=info):
        w = want_by_frame.get(index)
        if w is not None:
            expected[index] = hashlib.blake2b(
                evidence._crop(frame, w.box).tobytes(), digest_size=16).digest()
    assert len(expected) == len(wanted)

    import cv2
    for e in made:
        got = cv2.imread(str(out / e.path))
        assert hashlib.blake2b(got.tobytes(), digest_size=16).digest() \
            == expected[e.frame], f"frame {e.frame} differs"


@needs_ffmpeg
def test_stopping_early_is_not_an_error(tmp_path):
    """Hanging up on ffmpeg is this side's doing, not a bad file.

    Every span of the evidence pass stops as soon as it has its crops, which
    leaves ffmpeg writing into a pipe nobody reads. It reports a broken pipe;
    raising that out of the generator's `finally` surfaced it during garbage
    collection, as a page of "Exception ignored" over a parse that was fine.
    """
    from railbird.video import iter_frames, probe

    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=320x240:rate=30:duration=20",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         str(video)], check=True)
    info = probe(video)
    frames = iter_frames(video, fps=8.0, info=info)
    next(frames)
    frames.close()            # raised VideoError('Broken pipe') before


@needs_ffmpeg
def test_the_keyframe_spacing_is_read_from_the_file(tmp_path):
    from railbird.video import keyframe_interval

    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", "testsrc2=size=320x240:rate=30:duration=20",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-g", "60", str(video)], check=True)
    assert keyframe_interval(video) == pytest.approx(2.0, abs=0.2)
