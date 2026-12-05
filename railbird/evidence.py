"""Save the pixels behind a doubtful reading, before the video is deleted.

Source videos are discarded after parsing, so a frame number stops being
checkable the moment the file goes. For any field that came back unreadable or
low confidence, and for every hand flagged partial or invalid, the cropped
source region is written as a small PNG and referenced from the record. That
keeps "why did it think that?" answerable, and it is the only way to audit or
improve a parse after the footage is gone (CLAUDE.md).

Collected in a SECOND PASS, deliberately. What is worth keeping is only known
once the tracker has decided which hands are flagged, and by then the frames
are gone from memory -- holding them all is out of the question at ~12 MB
each. Instead the regions worth keeping are planned first and only those
frames are re-read, which is cheap because ffmpeg seeks.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .frame import FrameState
from .model import Evidence, Hand
from .video import VideoInfo, iter_frames

# Caps, so a long recording cannot fill a disk with crops. Per hand rather than
# overall, so one bad table cannot crowd out every other hand's evidence.
PER_HAND = 8
PAD = 4


@dataclass(frozen=True)
class Want:
    """One crop to cut: which sampled frame, which box, and what it backs."""

    frame_index: int
    box: tuple[int, int, int, int]
    region: str
    field: str
    hand_id: str


def plan(hands: Iterable[Hand], states: Iterable[FrameState]) -> list[Want]:
    """Decide which regions are worth keeping.

    Prefers the EARLIEST frame of a hand that shows the problem, so the crop
    shows the field as it was first misread rather than after the table moved
    on.
    """
    by_frame = {s.frame_index: s for s in states}
    wants: list[Want] = []
    for hand in hands:
        if hand.validity == "ok" and _confident(hand):
            continue
        taken: set[tuple[str, str]] = set()
        picked: list[Want] = []
        for index in range(hand.frame_start, hand.frame_end + 1):
            state = by_frame.get(index)
            if state is None:
                continue
            for table in state.tables:
                if table.table is None or table.table.key() != hand.table.key():
                    continue
                for seat in table.seats:
                    for box, region, field in _seat_wants(seat):
                        key = (region, field)
                        if key in taken or box is None:
                            continue
                        taken.add(key)
                        picked.append(Want(index, box, region, field, hand.hand_id))
            if len(picked) >= PER_HAND:
                break
        wants.extend(picked[:PER_HAND])
    return wants


def _confident(hand: Hand) -> bool:
    return not any(
        s.name_confidence is not None and s.name_confidence < 0.8
        for s in hand.seats)


def _seat_wants(seat):
    """What is doubtful about this seat, and which box shows it."""
    if seat.name is None or not seat.name_text.strip():
        yield seat.name_box, f"seat:{seat.seat}", "name"
    if seat.stack is None:
        yield seat.stack_box, f"seat:{seat.seat}", "stack"


def capture(video_path, wants: list[Want], out_dir: str | Path, *,
            fps: float = 1.0, start: float = 0.0,
            info: VideoInfo | None = None,
            on_progress=None) -> list[Evidence]:
    """Re-read the planned frames and write one PNG per wanted region.

    `on_progress(done, total)` is called as frames are consumed. This pass
    re-decodes the video, so on a long recording it runs for minutes with
    nothing else to show for it; unreported, it looks exactly like a hang and
    the web app labelled it one.
    """
    if not wants:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_index: dict[int, list[Want]] = {}
    for w in wants:
        by_index.setdefault(w.frame_index, []).append(w)

    wanted = sorted(by_index)
    made: list[Evidence] = []
    # One sequential pass, stopping at the last frame anyone asked for, rather
    # than a seek per crop: seeking repeatedly into a long recording costs more
    # than reading through it once.
    span = (max(wanted) + 1) / fps
    total = len(by_index)
    for index, _t_ms, frame in iter_frames(video_path, fps=fps, start=start,
                                           duration=span, info=info):
        if index not in by_index:
            continue
        if on_progress is not None:
            on_progress(total - len(by_index) + 1, total)
        for w in by_index[index]:
            crop = _crop(frame, w.box)
            if crop is None:
                continue
            name = f"{w.hand_id[:12]}_{w.region.replace(':', '-')}_{w.field}_f{index}.png"
            cv2.imwrite(str(out_dir / name), crop)
            made.append(Evidence(path=name, frame=index, region=w.region,
                                 field=w.field))
        del by_index[index]
        if not by_index:
            break
    return made


def _crop(frame: np.ndarray, box) -> np.ndarray | None:
    x, y, w, h = box
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, x - PAD), max(0, y - PAD)
    x1, y1 = min(fw, x + w + PAD), min(fh, y + h + PAD)
    if x1 <= x0 or y1 <= y0:
        return None
    # Never downscaled, same rule as everywhere else: the point of the crop is
    # to show what the reader actually saw.
    return frame[y0:y1, x0:x1].copy()


def attach(hands: list[Hand], wants: list[Want],
           made: list[Evidence]) -> int:
    """Hang the written crops off the hands that asked for them."""
    owner = {(w.frame_index, w.region, w.field): w.hand_id for w in wants}
    index = {h.hand_id: h for h in hands}
    n = 0
    for ev in made:
        hand_id = owner.get((ev.frame, ev.region, ev.field))
        hand = index.get(hand_id) if hand_id else None
        if hand is not None:
            hand.evidence.append(ev)
            n += 1
    return n


def collect(video_path, hands: list[Hand], states: list[FrameState],
            out_dir: str | Path, *, fps: float = 1.0, start: float = 0.0,
            info: VideoInfo | None = None, on_progress=None) -> int:
    """plan -> capture -> attach. Returns the number of crops kept."""
    wants = plan(hands, states)
    made = capture(video_path, wants, out_dir, fps=fps, start=start, info=info,
                   on_progress=on_progress)
    return attach(hands, wants, made)
