"""Add hero-scale corner rank templates to railbird/data/corner_templates.npz.

Why this exists
---------------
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

Usage:  python scripts/harvest_corner_hero.py videos/clip.mov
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
SKIP = {"Q"}


def main(path: str) -> None:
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
                if by / wh <= HERO_MIN_Y:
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
            out[f"{rank}#h"] = consensus

    np.savez(C.CORNER_TEMPLATE_PATH, **out)
    print(f"\nwrote {C.CORNER_TEMPLATE_PATH} with {len(out)} templates "
          f"({sum('#h' in k for k in out)} hero-scale)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "videos/clip.mov")
