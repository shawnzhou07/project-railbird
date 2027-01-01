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
frames are re-read.

How much of the recording that re-read touches is `_plan_reads`' decision,
taken per file from its own keyframe spacing: one sequential pass when the
wanted frames are dense, and a seek per span when they are not.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .frame import FrameState
from .model import Evidence, Hand
from .video import (VideoError, VideoInfo, iter_frames,
                     keyframe_interval, probe)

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


def _runs(wanted: list[int], merge_gap: int) -> list[tuple[int, int]]:
    """Group the wanted frame indices into spans to decode, inclusive.

    Two spans less than `merge_gap` frames apart are joined: skipping a gap
    costs a seek, and a seek costs about a keyframe interval of decoding,
    so a shorter gap is cheaper to read through than to jump over.
    """
    runs: list[list[int]] = []
    for index in wanted:
        if runs and index - runs[-1][1] <= merge_gap:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [(a, b) for a, b in runs]


def _plan_reads(wanted: list[int], fps: float, keyframe_s: float | None
                ) -> list[tuple[int, int]]:
    """Which spans of the recording to decode for these frames.

    ONE PASS OR SEEKS, whichever decodes less, and the file's own keyframe
    spacing decides. This used to be one sequential pass always, on the
    reasoning that "seeking repeatedly into a long recording costs more than
    reading through it once". That is true when the wanted frames are dense
    and false when they are not, and which it is depends on the recording:
    `plan` takes at most PER_HAND crops per hand and prefers the EARLIEST
    frame that shows the problem, so a hand whose seat is unreadable all the
    way through contributes ONE frame out of its forty.

    Measured on a 2346x1736 file with an 8s keyframe interval: reading
    through costs 99ms per second of footage and a seek costs 430ms, so the
    break-even is about four seconds of footage -- close to the keyframe
    interval, which is why that is what the gap is compared against.

    Falls back to the single pass when the keyframe spacing cannot be read,
    and whenever the arithmetic says the seeks would decode more.
    """
    if not wanted:
        return []
    one_pass = [(0, wanted[-1])]
    if not keyframe_s or keyframe_s <= 0:
        return one_pass
    gap = max(1, int(round(keyframe_s * fps)))
    runs = _runs(wanted, gap)
    # A seek decodes from the keyframe at or before the target, so charge it
    # the same gap it is allowed to skip. Equal cost keeps the single pass.
    seeking = sum(b - a + 1 for a, b in runs) + gap * len(runs)
    return runs if seeking < one_pass[0][1] + 1 else one_pass


def _capture_span(job) -> list[Evidence]:
    """Worker body: decode one span and cut every crop wanted inside it.

    Module level so it can be pickled to a subprocess. Spans are disjoint, so
    a worker owns its frames outright and writes files no other worker
    writes.
    """
    video_path, info, fps, start, first, last, by_index, out_dir = job
    made: list[Evidence] = []
    left = dict(by_index)
    for index, _t_ms, frame in iter_frames(
            video_path, fps=fps, start=start + first / fps,
            duration=(last - first + 1) / fps, info=info):
        index += first
        if index not in left:
            continue
        for w in left.pop(index):
            crop = _crop(frame, w.box)
            if crop is None:
                continue
            name = (f"{w.hand_id[:12]}_{w.region.replace(':', '-')}"
                    f"_{w.field}_f{index}.png")
            cv2.imwrite(str(Path(out_dir) / name), crop)
            made.append(Evidence(path=name, frame=index, region=w.region,
                                 field=w.field))
        if not left:
            break
    return made


def capture(video_path, wants: list[Want], out_dir: str | Path, *,
            fps: float = 1.0, start: float = 0.0,
            info: VideoInfo | None = None, workers: int | None = None,
            on_progress=None) -> list[Evidence]:
    """Re-read the planned frames and write one PNG per wanted region.

    `on_progress(done, total)` is called as spans finish. This pass decodes
    the video a second time, so on a long recording it runs for minutes with
    nothing else to show for it; unreported, it looks exactly like a hang and
    the web app labelled it one.

    Two things decide how long it takes, and neither was being asked.
    `_plan_reads` decides how much of the recording is decoded at all. The
    spans it returns are then cut across `workers` processes, because one
    ffmpeg threads its own decode but not across the whole machine -- 3.4
    threads of it on the container this was measured in. Splitting a single
    pass costs one extra seek per span, which is a keyframe interval each
    against a whole recording.
    """
    if not wants:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_index: dict[int, list[Want]] = {}
    for w in wants:
        by_index.setdefault(w.frame_index, []).append(w)

    info = info or probe(video_path)
    keyframe_s = None
    try:
        keyframe_s = keyframe_interval(video_path, info)
    except VideoError:                     # an unreadable probe is not fatal
        keyframe_s = None
    spans = _plan_reads(sorted(by_index), fps, keyframe_s)
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    spans = _split(spans, workers)

    jobs = []
    for first, last in spans:
        mine = {i: w for i, w in by_index.items() if first <= i <= last}
        if mine:
            jobs.append((str(video_path), info, fps, start, first, last,
                         mine, str(out_dir)))
    made: list[Evidence] = []
    if len(jobs) <= 1 or workers == 1:
        for n, job in enumerate(jobs, 1):
            made.extend(_capture_span(job))
            if on_progress is not None:
                on_progress(n, len(jobs))
        return made
    # Results are taken in submission order, so the crops come out in frame
    # order however the workers interleave -- `made` used to be in frame
    # order and a list of evidence out of order reads as a different parse.
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(_capture_span, job) for job in jobs]
        for n, fut in enumerate(futures, 1):
            made.extend(fut.result())
            if on_progress is not None:
                on_progress(n, len(jobs))
    return made


def _split(spans: list[tuple[int, int]], workers: int) -> list[tuple[int, int]]:
    """Cut spans up until there is work for every worker.

    Only the long ones are cut, and only while there are fewer spans than
    workers: a plan that already has a span each is left alone, and cutting
    a short span buys a seek for nothing.
    """
    spans = list(spans)
    while len(spans) < workers:
        widest = max(range(len(spans)), key=lambda i: spans[i][1] - spans[i][0])
        first, last = spans[widest]
        if last - first < 2:
            break
        mid = (first + last) // 2
        spans[widest:widest + 1] = [(first, mid), (mid + 1, last)]
        spans.sort()
    return spans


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
            info: VideoInfo | None = None, workers: int | None = None,
            on_progress=None) -> int:
    """plan -> capture -> attach. Returns the number of crops kept."""
    wants = plan(hands, states)
    made = capture(video_path, wants, out_dir, fps=fps, start=start, info=info,
                   workers=workers, on_progress=on_progress)
    return attach(hands, wants, made)
