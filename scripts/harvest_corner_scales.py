"""Add off-scale corner rank templates to railbird/data/corner_templates.npz.

Corner ranks are matched against templates resized to one canonical box, so in
principle scale does not matter. In practice it does, twice over, and for the
same reason both times: resizing changes a glyph's size but not its stroke
WEIGHT, so a template harvested at one size systematically mis-fits a glyph
drawn at another. The offset is fixed rather than random, which is what makes
it worth a second template instead of a looser threshold.

Two modes, one per off-scale:

    (default)  '#h' -- the hero's own hole cards, which GG draws LARGER than
               the community cards. Harvested from any recording.
    --small    '#s' -- a 1x (non-Retina) capture, where every card is drawn
               about half as tall as on the 2x footage the board templates
               came from. Harvested from a 1x recording.

Why the hero scale exists
-------------------------
GG draws the hero's own hole cards LARGER than the community cards. Measured
over 1537 corner glyphs in a real recording:

    board cards   18x22 px, ink fraction 0.427
    hero cards    21x25 px, ink fraction 0.370

Same stroke weight at a bigger glyph size means a proportionally thinner
stroke, so a template harvested from board cards systematically under-fits a
hero corner. The effect is a fixed offset, not noise: every hero 'K' landed at
distance 0.222 against a board 'K' template, just the wrong side of
MATCH_ACCEPT, so the whole rank was rejected. Hero corners accepted at 76.6%
against board-only templates versus 92.1% for board corners.

The fix is to complete the template set rather than loosen the threshold:
harvest a second, hero-scale template per rank and keep both. Stored in the
same npz under a '<rank>#h' key.

'Q' is deliberately EXCLUDED -- see SKIP below.

Why the small-capture scale exists
----------------------------------
A 1440x1050 capture draws a corner rank at a median 14px against 24px on 2x
footage, and the board templates are built from the latter. Measured on 1214
corners from a 1x recording held out of the harvest entirely:

    rejected (best distance > MATCH_ACCEPT)   32%  ->  27%
    median best distance                     0.186 -> 0.166

and, end to end on those same held-out frames, the hero's two hole cards both
read 61% -> 66% of the time, with half-read hands down from 25 to 15. The 2x
path is untouched: 307 corners, median 0.057, 7% rejected, identical either
way -- a 2x glyph never fits a small-capture template better than its own.

Usage:  python scripts/harvest_corner_scales.py videos/clip.mov
        python scripts/harvest_corner_scales.py videos/1x-clip.mov --small
"""

import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from railbird import cards as C                       # noqa: E402
from railbird.video import iter_frames, probe         # noqa: E402
from railbird.windows import detect_windows           # noqa: E402

HERO_MIN_Y = 0.6          # hero's cards sit low in the window
LABEL_MAX_D = 0.30        # loose: we only need the label, not acceptance
LABEL_MIN_MARGIN = 0.25   # but it must be unambiguous
MIN_SAMPLES = 8

# A 'Q' is an 'O' with a small tail. At hero scale the tail blurs away, and a
# hero-scale 'Q' template then outscores the '0' template on a ten's zero --
# measured, it turned 10 of 12 tens into queens. cards.py identifies a ten BY
# its lone '0', so that trade is strictly bad. Hero queens keep falling back to
# the board template, which reads them less often; that is the honest cost.
# Skipped at BOTH off-scales. The reason above is about hero scale, but the
# small-capture harvest skipped it too and that is the set the numbers in the
# docstring were measured on, so it stays skipped until someone measures
# otherwise.
SKIP = {"Q"}


def main(path: str, small: bool = False) -> None:
    """Harvest one off-scale template per rank. `small` selects 1x, else hero."""
    suffix = "#s" if small else "#h"
    info = probe(path)
    board = {k: v for k, v in C.templates(True).items() if "#" not in k}
    pool: dict[str, list] = defaultdict(list)

    for _fi, _t, img in iter_frames(path, fps=0.5, info=info):
        for w in detect_windows(img, green_v_min=80):
            if w.bbox is None:
                continue
            x, y, ww, wh = w.bbox
            win = img[y:y + wh, x:x + ww]
            for (bx, by, bw, bh, g) in C._corner_boxes(win):
                # The hero scale is a position in the window; the small scale
                # is a property of the whole capture, so it takes every corner.
                if not small and by / wh <= HERO_MIN_Y:
                    continue
                gg = (cv2.resize(g, (C.CORNER_W, C.CORNER_H),
                                 interpolation=cv2.INTER_AREA) > 127).astype(np.float32)
                scored = sorted((float(np.abs(t - gg).mean()), r) for r, t in board.items())
                d, rank = scored[0]
                margin = (scored[1][0] - d) / max(scored[1][0], 1e-6)
                if d < LABEL_MAX_D and margin > LABEL_MIN_MARGIN:
                    pool[rank].append(gg)

    out = dict(C.templates(True))
    for rank in sorted(pool):
        n = len(pool[rank])
        consensus = (np.median(np.stack(pool[rank]), axis=0) > 0.5).astype(np.float32)
        spread = float(np.mean([np.abs(g - consensus).mean() for g in pool[rank]]))
        to_board = float(np.mean([np.abs(g - board[rank]).mean() for g in pool[rank]]))
        keep = n >= MIN_SAMPLES and rank not in SKIP
        print(f"  {rank}: n={n:4}  to board tmpl={to_board:.3f}  to hero consensus={spread:.3f}"
              f"   {'kept' if keep else 'skipped'}")
        if keep:
            out[f"{rank}{suffix}"] = consensus

    np.savez(C.CORNER_TEMPLATE_PATH, **out)
    print(f"\nwrote {C.CORNER_TEMPLATE_PATH} with {len(out)} templates "
          f"({sum('#h' in k for k in out)} hero-scale, "
          f"{sum('#s' in k for k in out)} small-capture)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--small"]
    main(args[0] if args else "videos/clip.mov", small="--small" in sys.argv)
