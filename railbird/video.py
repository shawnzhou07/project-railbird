"""Frame sampling, straight from ffmpeg.

Frames are piped as raw BGR and handed to the caller one at a time. Nothing is
written to disk and no more than one frame is held in memory, because a session
recording is long: at 1 fps an hour is 3600 frames of ~12 MB each as PNG, and
materialising them first would cost gigabytes for no benefit.

Frames are NEVER downscaled (CLAUDE.md): seat text is around 17px tall at 2x2
tiling on this capture and less when more tables are tiled, so any resampling
costs OCR accuracy that cannot be recovered later.

On sampling rate: there is ONE rate, INGEST_FPS, and no way to choose another
from the CLI or the web app. See that constant for the measurement behind it.

The `scene_threshold` hook below is where adaptive burst sampling lands in v1.5;
it is deliberately inert for now rather than half-built, in the same spirit as
the timing columns that exist but stay unpopulated.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The one sampling rate. Measured over 13 parses of the same 600s span from
# three 1440x1050 recordings at 1/2/4/8 fps, plus one at 16, with actions
# compared across rates by converting the sampled frame index to seconds
# (frame / fps) so the same action is addressable without aligning hands --
# hand segmentation itself shifts with the rate.
#
# Cost is dead linear: 0.10x realtime at 1 fps, 0.20x at 2, 0.39x at 4, 0.78x
# at 8, 1.51x at 16. Per hour of footage that is 6, 12, 23, 46 and 90 minutes.
# Those were measured before the reader stopped re-reading crops it had already
# read and started driving a batch of frames through one tesseract call (see
# ocr._CACHE and frame.read_frames), which took a frame read 3.1x faster on a
# two-table recording and 1.8x on a four-table one. The ratios between the
# rates are what this table is for and they are unchanged; the absolute figures
# are now about a third of what they say.
#
# What the rate buys, as a share of the union of distinct actions found by all
# five rates together (501 actions on one recording):
#
#     fps   union coverage   marginal minutes per hour, per point gained
#       1              62%   --
#       2              73%   0.5
#       4              76%   3.7
#       8              82%   3.9
#      16              86%   11.1
#
# 2 fps is the knee FOR ACTION COUNT, and it removes an entire failure class
# outright: hands spanning <=2 sampled frames are 7-12% of hands at 1 fps and
# 0% at every rate above it. Action count is not what the rate is set on any
# more -- see the second table below.
#
# Two findings that stop this being a "higher is better" dial:
#
# 1. It does not converge. The richest single rate holds 86% of the union. 16
#    fps misses 10% of what 8 fps caught; 1 fps catches 3-6% that 8 fps never
#    saw. That survives 60s buckets instead of 15s, ignoring bet amounts, and
#    including invalid hands, and the parse is deterministic -- so an action is
#    simply only visible in SOME frames, and which frames you land on changes
#    what you see in both directions. No rate captures everything.
# 2. Preflop does not improve at all. Actor recall (dealt-in players witnessed
#    acting, where the rules of poker guarantee every one of them acted) is
#    52-60% at 1 fps and 52-60% at 8 fps. Blind posts per hand are 0.18-0.43
#    against a true 2.00 at every rate. Those are detector limits, not
#    sampling limits, and raising the rate buys nothing against them.
#
# The rate was 2.0 on the strength of the table above, which measures how many
# ACTIONS a rate finds. That was the wrong thing to measure for the constraint
# that turned out to bind, and the note here used to say so explicitly: order
# ambiguity was left unbought because "ordering only becomes the binding
# constraint once actor recall is well above its current 56%". It now is the
# binding constraint -- commitments.py supplies the money side independently of
# the badges -- so the rate was revisited, which is what retaining the footage
# was for.
#
# Re-measured on two recordings decoded ONCE at 8 fps, with 4 and 2 fps taken
# by subsampling that decode, so identical pixels and an identical reader run
# at all three rates and only the interval differs:
#
#                       2 fps    4 fps    8 fps
#     hands               178      175      112
#     clean                72       76       68
#     flagged by audit     68       73       24
#     complete             46       46       46
#     ordered              30       36       45
#     GATE A                1        1       33
#     preflop actions     563      592      601
#     ambiguous            32       20        0
#
# Two things to read off it. Actions barely move (563 -> 601, +7%), which is
# the old table agreeing with itself: raising the rate does not fix the
# detectors. But ambiguity goes to ZERO and Gate A goes 1 -> 33, because at 8
# fps each action lands in a frame of its own.
#
# The Gate A jump is NOT better button detection -- the button is found on 100%
# of clean hands at every rate. It is the button AUDIT. positions() refuses any
# hand whose neighbours say the button failed to advance one occupied seat, and
# at 2 fps that audit flags 68 of 72 clean hands. The reason is the hand count:
# 2 fps invents 66 hands that 8 fps does not, and those spurious hands sit
# between the real ones and break the advance-by-one chain. The audit was
# correct and the boundaries were wrong.
#
# There is no cheap middle. 4 fps is indistinguishable from 2 on everything
# that matters (Gate A still 1, 73 of 76 hands still flagged); the whole gain
# arrives between 4 and 8. So the choice is 2 or 8, and 8 costs 0.78x realtime
# -- 46 minutes per hour of footage, against 12. That is a deliberate trade the
# user made (2026-12-06): much longer parses are acceptable for accuracy.
#
# Still true, and not fixed by this: preflop actor recall is a detector limit,
# not a sampling limit. 70 dealt seats across these two videos are never
# witnessed acting at 8 fps either.
INGEST_FPS = 8.0

HASH_CHUNK = 1 << 20


class VideoError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    sha256: str
    # When the recording STARTED, from the container metadata, as an ISO-8601
    # UTC string. QuickTime writes it and it is accurate to the second, which
    # is better than anything that could be read off the screen -- the menu bar
    # clock has minute resolution and would have to be OCR'd. None when the
    # file carries no such tag, which happens once a video has been re-encoded
    # or trimmed by a tool that drops metadata.
    started_at: str | None = None

    @property
    def video_id(self) -> str:
        """Content-addressed, so re-parsing the same file reuses its id."""
        return self.sha256[:16]


def _require(tool: str) -> str:
    found = shutil.which(tool)
    if not found:
        raise VideoError(
            f"{tool} not found on PATH. Install ffmpeg (macOS: brew install ffmpeg)."
        )
    return found


def _safe_path(path: str | Path) -> Path:
    """Resolve and verify. Keeps a crafted path from reaching the shell or
    escaping the working tree via '..' when this is driven from the web app."""
    p = Path(path).expanduser().resolve(strict=False)
    if not p.is_file():
        raise VideoError(f"not a file: {p}")
    return p


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with _safe_path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: str | Path) -> VideoInfo:
    """Resolution, frame rate, duration and content hash of a video."""
    p = _safe_path(path)
    out = subprocess.run(
        [_require("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate",
         "-show_entries", "stream_tags=creation_time",
         "-show_entries", "format=duration",
         "-show_entries", "format_tags=creation_time",
         "-of", "json", str(p)],
        capture_output=True, check=False,
    )
    if out.returncode != 0:
        raise VideoError(out.stderr.decode("utf-8", "replace").strip())
    data = json.loads(out.stdout.decode("utf-8", "replace"))
    if not data.get("streams"):
        raise VideoError(f"no video stream in {p}")
    st = data["streams"][0]
    num, _, den = st.get("avg_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    fmt = data.get("format", {})
    # The container tag and the stream tag normally agree; prefer the container
    # and fall back, because a remux can leave one of the two behind.
    started = (fmt.get("tags", {}).get("creation_time")
               or st.get("tags", {}).get("creation_time"))
    return VideoInfo(
        path=str(p), width=int(st["width"]), height=int(st["height"]), fps=fps,
        duration=float(fmt.get("duration", 0.0) or 0.0),
        sha256=file_sha256(p),
        started_at=started or None,
    )


def iter_frames(path: str | Path, *, fps: float = INGEST_FPS, start: float = 0.0,
                duration: float | None = None,
                info: VideoInfo | None = None,
                scene_threshold: float | None = None
                ) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (frame_index, t_ms, frame) at `fps`, at native resolution.

    frame_index counts sampled frames from 0; t_ms is the position in the source
    video, which is what the record needs -- a sampled index means nothing once
    the sampling rate changes between parses.
    """
    p = _safe_path(path)
    info = info or probe(p)
    if info.width <= 0 or info.height <= 0:
        raise VideoError(f"bad dimensions {info.width}x{info.height}")
    if scene_threshold is not None:
        raise NotImplementedError(
            "adaptive scene-change sampling is v1.5; see the module docstring")

    cmd = [_require("ffmpeg"), "-nostdin", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(p)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    # No scale filter anywhere in this chain, deliberately.
    cmd += ["-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    frame_bytes = info.width * info.height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        i = 0
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) < frame_bytes:
                raise VideoError(
                    f"short frame at index {i}: {len(buf)} of {frame_bytes} bytes")
            yield i, int(round((start + i / fps) * 1000)), np.frombuffer(
                buf, np.uint8).reshape(info.height, info.width, 3)
            i += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        code = proc.wait()
        if code not in (0, 255) and err:
            raise VideoError(err)
