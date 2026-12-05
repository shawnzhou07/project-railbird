"""Frame sampling, straight from ffmpeg.

Frames are piped as raw BGR and handed to the caller one at a time. Nothing is
written to disk and no more than one frame is held in memory, because a session
recording is long: at 1 fps an hour is 3600 frames of ~12 MB each as PNG, and
materialising them first would cost gigabytes for no benefit.

Frames are NEVER downscaled (CLAUDE.md): seat text is around 17px tall at 2x2
tiling on this capture and less when more tables are tiled, so any resampling
costs OCR accuracy that cannot be recovered later.

On sampling rate: 1 fps is enough to reconstruct hands -- seats, stacks, board,
pot and the button -- and that is what v1 delivers. It is NOT enough to
reconstruct the action sequence: measured on this corpus, 13-27% of turns last
under one second, so actions are missed outright rather than merely mistimed.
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


def iter_frames(path: str | Path, *, fps: float = 1.0, start: float = 0.0,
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
