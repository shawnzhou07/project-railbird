cd ~/Desktop/railbird && cat > CLAUDE.md <<'EOF'
# railbird

Extract structured poker hand data from screen recordings of GGPoker.

## Goal
Parse a QuickTime screen recording of a multi-tabling session into a JSON
event stream: one record per hand, with seats, stacks, board, actions and
timestamps. Then a local static site to browse hands and click into one.

Interface: CLI + Python API. `railbird parse videos/clip.mov --out out/hands.json`

## Scope note
Reconstructing the user's own hands for review is the goal. Opponent
identity tracking across tables runs into GGPoker's rules on third-party
data collection, so keep the player registry a separate, optional module
that can be disabled without touching the rest of the pipeline.

## Verified findings — do not rediscover these

Source frames: ~2376x1698 and ~2398x1692, macOS, 2x2 tiled table windows,
QuickTime playing back a full-desktop capture.

**Window segmentation** (works, 4/4 and 2/2 on test frames):
Detect macOS traffic-light buttons as R-Y-G triplets in HSV.
- red:    H 0-8 or 172-180, S>120, V>120
- yellow: H 18-32, S>120, V>120
- green:  H 40-85, S>100, V>100
Filter blobs to area 120-900, aspect 0.65-1.5, width 9-36.
A window = red + yellow + green at same y (±6px), evenly spaced ~40px.
This beats hardcoding a grid and survives arbitrary tiling.

**Title bar OCR** (works):
Strip is y±18 from light centres, starting x = green_x + 30, width ~1000.
Grayscale -> 3x cubic upscale -> Otsu threshold -> tesseract --psm 7.
Format: `NLHA Purple 17 - $0.25 / $0.50 ($0.10) [9]`
  -> game=NLHA, pool=Purple, table=17, sb=.25, bb=.50, ante=.10, seats=9
Trailing garbage from toolbar icons; strip with regex after the `[N]`.

**Known edge case:** the capture crops the title bars off the top row of
windows. Those tables cannot be identified by title. Need a fallback that
fingerprints a table by its seat roster + stack sizes.

**Cards:** GG uses a 4-colour deck — spades dark, hearts red, diamonds
blue, clubs green. Get suit from hue, rank from template match on the
glyph. Do not OCR cards.

**Unverified:** one colour probe of seat stack text came back near-grey
(BGR ~142,142,144) rather than the cyan it appears to be — the sample
coords may have been off. Re-check before anchoring seat detection on
colour. Plate geometry + the "BB" suffix is the safer anchor.

## Environment
Tesseract 5.3.4, OpenCV, numpy, scipy, scikit-learn, Pillow, ffmpeg.
No torch/paddle/easyocr. Template matching + tuned Tesseract is correct
for a fixed UI anyway.

## Architecture
video.py    ffmpeg frame sampling (adaptive: scene change + interval)
windows.py  traffic-light detection -> TableWindow(bbox, title)
title.py    title string -> TableId
seats.py    seat plate detection -> name, stack, badge, has_cards, dealer
cards.py    4-colour suit + rank template match
frame.py    one frame -> FrameState
tracker.py  hand boundaries, table sessions, deterministic hand IDs
registry.py player identity (OPTIONAL — see scope note)
export.py   JSON
viewer/     static local site over the JSON

## Constraints
Never downscale frames — seat text is ~12px tall at native resolution.
Build the pipeline incrementally; verify each stage on real frames
before moving to the next.