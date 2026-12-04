# railbird

Extract structured poker hand data from screen recordings of GGPoker.

## Goal
Parse a QuickTime screen recording of a multi-tabling session into
structured hand records — seats, stacks, board, actions, timestamps — then
make them reviewable: a local web app to ingest video, watch ingest
progress, and read back hands.

Interface: CLI + Python API + local web app.
`railbird parse videos/clip.mov --out out/clip.jsonl`

## Roadmap

**v1 — ingest and verify**
- Ingest a video end to end; detect table changes.
- Identify players, hole cards, board, actions and bet sizes.
- Detect occlusion: when the screen is blocked (overlays, dialogs, the
  mouse, a window raised over another), mark affected hands invalid or
  partial rather than guessing. Surface a per-hand error/confidence rate.
- Identify opponents that persist across tables and sessions.
- Render one hand as plain text, enough to eyeball that it is correct.
- Web app: upload a video, see ingest state and progress, see errors and
  the percentage of hands that failed or came back partial, and browse
  parsed hands.

**v1.5 — timing**
Inter-action timing (snap-call vs. tank-fold). Deliberately not v1: 1fps
state sampling cannot resolve it, so this needs adaptive burst sampling at
higher fps around detected action, plus an explicit uncertainty on every
interval. Design the schema for it in v1, populate it in v1.5.

**v2 — opponent search and stats**
Search by opponent; per-street aggregates (preflop/flop/turn/river),
WTSD%, 3bet%, and the rest of the usual battery, computed across sessions.

**v3 — assisted review**
Ask questions over the corpus ("any hands that stand out against this
opponent?") and generate per-opponent notes.

## Scope note — read before building the player registry
Reconstructing the user's own hands for review is the core goal and is
uncontroversial. Opponent identity tracking across sessions, and the v2
aggregate stats built on it, are the part that runs into GGPoker's rules
on third-party data collection and assistance — this is the shape of thing
their terms prohibit, and enforcement is account-level.

That is the user's decision to make, not a reason to stop building. But it
constrains the architecture: keep opponent identity and opponent-derived
stats behind a single seam (`registry.py` plus the `players` /
`player_observations` tables) so the whole capability can be disabled
without touching ingest, hand reconstruction, or hero-only review.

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

### Storage: two layers, and the split matters
The roadmap needs both a document format and a relational database. They
are not alternatives — they sit at different layers.

**Layer 1 — canonical parse artifact: JSONL, one hand per line.**
`out/<video_id>.jsonl`, immutable, regenerated whenever the CV improves.
Reasons it is canonical rather than the database:
- The parse will be re-run many times as seats/cards/tracker improve. Text
  records diff in git; database state does not. Being able to diff run N
  against run N+1 is how you know a CV change helped.
- Hand records are ragged and nested — variable seats, streets and action
  counts — and the schema is still moving.
- Every field came from a pixel region and carries a confidence and a
  source frame number. Natural nested, awkward relational.
- Streams and appends per hand during a long parse; a single JSON array
  would have to be held in memory and written once.

**Layer 2 — query database: SQLite, derived and disposable.**
Built by replaying the JSONL. Never hand-edited, never the source of
truth, rebuildable from scratch at any time. SQLite because this is
single-user and local-first; keep the schema Postgres-portable in case it
is ever hosted. This is the layer v2 stats and v3 retrieval query.

Rule: if a fact exists only in the database and not in some JSONL, it is a
bug. The one exception is user-authored content (opponent notes, manual
identity merges), which gets its own tables and its own backup path.

### Why not SQL-only, PokerTracker-style
PT4 is Postgres-backed because it continuously ingests *text* hand
histories at millions-of-hands scale and serves a live HUD during play.
Here the expensive, lossy, uncertain step is CV extraction, not storage,
and the corpus is small (a long session is hundreds of hands). The thing
that needs engineering is re-parsing and provenance, which is what layer 1
buys. SQL still appears — as layer 2 — it just is not the source of truth.

### Schema sketch (layer 2)
    videos              ingest job: path, hash, fps, duration, status,
                        progress, error summary, parser version
    table_sessions      a table observed over a contiguous span
    hands               hand_id PK (deterministic), table_session,
                        start/end frame + time, board, pot, hero_seat,
                        validity, confidence
    hand_players        hand_id, seat, player_id, position, stack,
                        hole_cards (null unless known)
    actions             hand_id, street, seq, player_id, action, amount,
                        frame, t_ms, t_uncertainty_ms
    occlusions          hand_id, frame span, region, cause, what it cost
    player_observations raw per-hand OCR of a seat name, with confidence
    players             resolved identity  [REGISTRY SEAM — see scope note]
    player_aliases      observation -> player mapping, auto or manual
    notes               user-authored, per player  (v3)

Three decisions in that sketch worth stating plainly:

1. **Invalid and partial hands are first-class, not filtered out.** A
   `validity` enum plus per-field confidence, and an `occlusions` table
   recording what was lost. If partial hands are silently dropped, v2
   stats are quietly wrong — WTSD% and 3bet% are ratios, and a biased
   denominator is worse than a missing number. Every stat query must be
   able to state the denominator it used and how many hands it excluded.

2. **OCR'd names never become identities directly.** Seat names come back
   noisy, so raw observations go in `player_observations` and resolution
   into `players` is a separate, re-runnable step via `player_aliases`.
   This is the single most important schema decision for v2 and v3: bake
   OCR strings into stats and every aggregate inherits the OCR error rate
   permanently.

3. **Timing columns exist from v1, unpopulated.** `t_ms` with
   `t_uncertainty_ms` alongside it. At 1fps uncertainty is ±500ms, which
   is useless for snap-vs-tank and must be visible as such rather than
   implied by a bare timestamp.

### Services
    railbird/           parse pipeline (below), pure Python, no web deps
    railbird/db/        schema, JSONL -> SQLite loader, queries
    server/             FastAPI: upload, job status, hand browse/search
    web/                server-rendered templates; no SPA for v1

Ingest is a background job writing progress to the `videos` row; the upload
page polls it. No Celery or Redis — a worker process and a status column
are enough at this scale.

### Pipeline modules
    video.py    ffmpeg frame sampling (adaptive: scene change + interval)
    windows.py  traffic-light detection -> TableWindow
    title.py    title string -> TableId
    seats.py    seat plate detection -> name, stack, badge, has_cards, dealer
    cards.py    4-colour suit + rank template match
    occlusion.py detect blocked/overlaid regions -> validity, confidence
    frame.py    one frame -> FrameState
    tracker.py  hand boundaries, table sessions, deterministic hand IDs
    registry.py player identity  [OPTIONAL — see scope note]
    export.py   JSONL
    render.py   one hand -> plain text  (v1 verification; also the v3
                substrate — the LLM reads the same serialization)

`render.py` doing double duty is deliberate: v1's "show me a hand as text
so I can check it" is exactly what v3 needs to feed a model, so building
the honest text view early pays twice.

## Constraints
Never downscale frames — seat text is ~12px tall at native resolution.
Build the pipeline incrementally; verify each stage on real frames
before moving to the next.
Report real hit rates. Do not add heuristics to cover detection misses
before the miss rate has been measured and understood.
The database is derived. If you find yourself writing a migration to
preserve parsed data, stop — rebuild from JSONL instead.
