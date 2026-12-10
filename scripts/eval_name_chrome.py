"""How much plate chrome is still reaching the seat NAME, and in what shape.

seats.strip_name_border was measured on 36 reads that arrived wrapped in
border glyphs, and it strips those glyph CLASSES from the ends: "| Mathew
Lewis |" and "\\D1G1TALHUMAN}" come back clean. 26 of those 36 were
"\\ DuzyAleWariat R", and that one does NOT come back clean -- the leading
backslash goes and the trailing "R" stays, because it is alphanumeric and a
blanket strip of symbols would corrupt the genuine names that end in one
("Tony @_@", "Moniu@", "DaLang@888&"). That read became the player's resolved
display name, so this is not noise that voting absorbs: the chrome is
SYSTEMATIC per seat, registry.vote takes the modal read as its spine, and a
majority carrying the same artefact makes the artefact the name.

This script measures that, because the fix is a change to the pixel geometry
in seats._name_ink and CLAUDE.md says the miss rate comes before the
heuristic. Three questions, in the order they decide anything:

  1. HOW OFTEN. Per seat, the modal name and the share of reads that disagree
     with it, classified by the SHAPE of the disagreement -- border glyphs,
     an extra whitespace-separated affix, internal character damage, or a
     truncation. Only the affix class is what this is about.

  2. WHETHER VOTING CAN SAVE IT. The count of seats whose MODAL read carries
     an affix. Those are the ones no amount of per-seat or cross-table voting
     reaches, and they are the ones that reach the database.

  3. WHETHER A GAP RULE CAN SEPARATE IT. _name_ink bridges the gaps between
     letters with a dilation of 0.9 stack-heights and then takes the column
     run holding the centre of the plate, so a stray component enters the
     crop exactly when it sits closer than that to the name. If the gap
     between the name's glyphs and the stray is reliably wider than the gaps
     INSIDE the name, a split rule works and this prints the two
     distributions to choose it from. If they overlap, it does not, and the
     answer is elsewhere -- the mask, or the name box's width.

Nothing here changes a threshold. It prints what the frames say.

Usage:  python scripts/eval_name_chrome.py [glob]      (default frames/*.png)
"""
import sys
import glob
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, ".")
from railbird.seats import (GLYPH_H_MAX, GLYPH_H_MIN, NAME_BORDER, NAME_S_MAX,
                            NAME_V_MIN, read_seats, strip_name_border)
from railbird.windows import detect_windows

BORDER = set(NAME_BORDER)


def shape(read: str, modal: str) -> str:
    """How this read differs from its seat's modal name."""
    if read == modal:
        return "agrees"
    if read.strip(NAME_BORDER).strip() == modal:
        return "border glyphs"
    # An affix: the modal name survives intact as a contiguous run of the
    # read's whitespace-separated tokens, and the read carries something else
    # alongside it. Checked as a token RUN, not as membership, because
    # genuine names contain spaces ("Mathew Lewis", "G Stepanyan").
    tokens, want = read.split(), modal.split()
    if len(tokens) > len(want) and any(
            tokens[i:i + len(want)] == want
            for i in range(len(tokens) - len(want) + 1)):
        return "extra token"
    if modal in read:
        return "extra characters"
    if read and read in modal:
        return "truncated"
    return "character damage"


def gaps(crop: np.ndarray, stack_h: int) -> list[int]:
    """Horizontal gaps between the located glyph components of a name crop.

    The same mask and the same size filter _name_ink locates with, so the
    components are the ones it would have bridged -- but reported rather than
    dilated over.
    """
    if crop.size == 0 or stack_h <= 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 0, NAME_V_MIN), np.uint8),
                       np.array((180, NAME_S_MAX, 255), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    spans = []
    for i in range(1, n):
        x, _, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if GLYPH_H_MIN * stack_h <= h <= GLYPH_H_MAX * stack_h:
            spans.append((x, x + w))
    spans.sort()
    return [b[0] - a[1] for a, b in zip(spans, spans[1:]) if b[0] > a[1]]


def main(pattern: str) -> int:
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"no frames matched {pattern!r}. This needs real frames -- see "
              f"scripts/dump_frames.py.")
        return 1

    reads: dict = defaultdict(list)       # (slot, anchor) -> [name, ...]
    seat_gaps: dict = defaultdict(list)   # (slot, anchor) -> [gap, ...]
    for p in paths:
        frame = cv2.imread(p)
        if frame is None:
            continue
        # The same two V floors frame.read_frame passes, not just the green
        # one. Leaving red at its default is a 2x-capture assumption: on a 1x
        # recording the red light never clears 120, the triplet never forms,
        # and 120 frames of a real session yielded 8 seat-reads in all --
        # which looks like a session with nothing in it rather than like a
        # detector that was tuned for a brighter capture.
        for slot, win in enumerate(detect_windows(frame, green_v_min=80,
                                                  red_v_min=100)):
            for s in read_seats(frame, win):
                key = (slot, round(s.anchor[0], 2), round(s.anchor[1], 2))
                reads[key].append(s.name_text or "")
                if s.name_box and s.stack_box:
                    x, y, w, h = s.name_box
                    seat_gaps[key].extend(
                        gaps(frame[y:y + h, x:x + w], s.stack_box[3]))

    print(f"frames: {len(paths)}   seats tracked: {len(reads)}\n")

    shapes: Counter = Counter()
    modal_affix = []
    clean_gaps: list[int] = []
    affix_gaps: list[int] = []
    print(f"{'seat':>16s} {'n':>4s} {'modal (stripped)':24s} {'agree':>6s}  "
          f"disagreement shapes")
    for key in sorted(reads):
        raw = [r for r in reads[key] if r.strip()]
        if not raw:
            continue
        stripped = [strip_name_border(r) for r in raw]
        modal, hits = Counter(stripped).most_common(1)[0]
        if not modal:
            continue
        per = Counter(shape(r, modal) for r in stripped)
        shapes.update(per)
        carries = len(modal.split()) > 1 and any(
            len(t) == 1 and t not in BORDER for t in modal.split())
        if carries:
            modal_affix.append((key, modal, len(raw)))
            affix_gaps.extend(seat_gaps[key])
        else:
            clean_gaps.extend(seat_gaps[key])
        others = ", ".join(f"{k} {v}" for k, v in per.most_common() if k != "agrees")
        print(f"{str(key):>16s} {len(raw):4d} {modal:24s} "
              f"{100 * hits / len(raw):5.1f}%  {others}")

    total = sum(shapes.values())
    print(f"\nreads: {total}")
    for name, n in shapes.most_common():
        print(f"  {name:18s} {n:6d}  {100 * n / total:5.1f}%")

    print(f"\nseats whose MODAL read carries a one-character affix: "
          f"{len(modal_affix)} of {len(reads)}")
    for key, modal, n in modal_affix:
        print(f"  {key}  {modal!r}  over {n} reads")
    print("  (voting cannot reach these: the artefact is the majority, and "
          "registry.vote takes the modal read as its spine)")

    for label, vals in (("seats with a clean modal name", clean_gaps),
                        ("seats whose modal name carries an affix", affix_gaps)):
        if not vals:
            print(f"\ninter-glyph gaps, {label}: none measured")
            continue
        a = np.array(vals)
        print(f"\ninter-glyph gaps (px), {label}: n={len(a)} "
              f"p50={np.percentile(a, 50):.0f} p90={np.percentile(a, 90):.0f} "
              f"p99={np.percentile(a, 99):.0f} max={a.max()}")
    print("\nIf the two distributions separate, a gap split in _name_ink can "
          "drop the stray;\nif they overlap, the chrome is inside the name's "
          "own glyph spacing and it cannot.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "frames/*.png"))
