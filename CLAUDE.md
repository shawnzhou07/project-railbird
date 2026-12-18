# railbird

Extract structured poker hand data from screen recordings of GGPoker.

## Goal
Parse a QuickTime screen recording of a multi-tabling session into
structured hand records — seats, stacks, board, actions, timestamps — then
make them reviewable: a local web app to ingest video, watch ingest
progress, and read back hands.

Interface: CLI + Python API + local web app.
`railbird parse videos/clip.mov --out out/clip.jsonl`

Single user, running locally on their own machine. No auth, no hosting,
no multi-tenancy. The repo is meant to be handed to someone else and run
on their machine, so: no absolute paths, no machine-specific config, and
everything needed should come up from a clean checkout.

## Roadmap

**v1 — ingest and verify**
- Ingest a video end to end; detect table changes.
- Identify players, hole cards, board, actions and bet sizes.
- Detect occlusion: when the screen is blocked (overlays, dialogs, the
  mouse, a window raised over another), mark affected hands invalid or
  partial rather than guessing. Surface a per-hand error/confidence rate.
- Identify opponents that persist across tables AND across recordings.
  Identity is resolved over the whole corpus at once, not per video —
  see Player identity.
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
Search by opponent — DONE, pulled forward into v1: `/opponents`, matching
the resolved name and every raw read behind it, plus a per-opponent profile
with the sessions they were faced in, most recent first.

Most of the battery RUNS. It does not come from `actions` (the badge
channel, a lower bound): each seat's commitment is read from its STACK and
reconciled against the pot caption, and the round is replayed in betting
order once the button is corroborated (`db/paths.py`, `db/post.py`). The
measured history of each stat lives in docs/stats.md (16, 20, 23, 30, 40).

The rule that replaces "do not compute them" is sharper and still binding:
**never compute a stat from `actions` alone, and refuse a hand rather than
guess at it.** Every flag is 1, 0 or None; a hand whose money does not
reconcile, whose button is not corroborated, or whose betting round will
not replay scores NOBODY, and the count of refusals is reported beside the
rate. `db/queries.py` reports only what the records witness, and says so
on the page.

The whole preflop battery now RUNS on footage, and what turned it on was a
`pipeline.rebuild` rather than a re-parse: everything downstream of the frame,
the commitment trajectory included, is rebuilt from the stored
`out/*.notes.jsonl.gz` in about ten seconds a recording. Reach for that
before re-parsing anything -- the artifacts are the cheap layer, the video is
not (docs/stats.md 23).

AFq and `Bet <street>` run on witnessed checks (`commitments.witnessed_checks`);
a seat-street with no witnessed check is UNOBSERVED, never scored passive.
AFq still carries a small bet/unbet read gap (docs/stats.md 40); AF is immune.

Check-raise and float are WITNESSED, not inferred (docs/stats.md 20).

RFI's one wrong answer -- an opener that gets 3bet and calls reading as a
limper -- is fixed by the replay and NOT by a gate in the fallback. Refusing
the ambiguous shape there was tried and reverted: it is every ordinary
open-and-called hand, so voiding it keeps only the opens nobody called. Do
not re-litigate that; `open_from_timing` counts what still rests on it
(docs/stats.md 23.4).

**v3 — assisted review**
Ask questions over the corpus ("any hands that stand out against this
opponent?") and generate per-opponent notes.

## Scope note — read before building the player registry
DECIDED (2026-12-04, by the user): opponents are tracked across tables and
across sessions, and that is the DEFAULT. The user's position is that
GGPoker does not prohibit this. An earlier draft of this note treated it as
likely to breach their third-party-data rules; that judgement was the
user's to make and they have made it. Do not re-litigate it, and do not
quietly narrow the feature on those grounds.

The seam stays, for engineering reasons rather than legal ones, and they
are good enough on their own: opponent identity is the one part of this
system built on OCR of 30px text that has no ground truth to check against,
so it must be possible to turn off and re-run independently of everything
else. Keep opponent identity and opponent-derived stats behind a single
seam — `registry.py`, `db/queries.py`, and the `players` /
`player_observations` / `player_aliases` tables — so the capability can be
disabled without touching ingest, hand reconstruction, or hero-only review.
`link_players=False` (CLI `--no-link`) is that switch. It is NOT a UI
setting and must not become one again: the web app carried a checkbox for
it, which was decorative when off -- a browser omits an unchecked
checkbox, so the field arrived missing and the server default applied --
and once that was fixed the promise still did not hold, because linking is
corpus-wide. The next ingest re-resolves every artifact in `out/` and
relinks the recording anyway, so "off" could only ever mean "not during
this ingest".

It is also not a privacy mode and must not be described as one: it skips
resolution, not recording, and raw names still go to
`player_observations` for every seat in every hand. The only durable way
to keep a recording out of identity resolution is to keep its artifact out
of the `out/` folder.

## Verified findings — do not rediscover these
Window segmentation, title OCR, cards, and the player-identity ladder live
in `railbird/CLAUDE.md`. Read it before touching CV or identity code.

## Environment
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

### Hierarchy: video -> table session -> hand
A **table session** is one contiguous span in which a given table is
visible in a window. Its identity comes from the parsed title:
`TableId = (game, pool, table_no, sb, bb, ante, max_seats)` — table_no is
only unique within a pool, so the whole tuple is the key.

Hands hang off the table session, never off the video directly. If you
leave table Purple 08 and rejoin it later in the same recording, that is
a NEW table session with the same TableId, because stacks, seating and
opponents have all moved on. Contiguity is part of the identity.

A window is not a table session either: windows get closed, reopened and
retiled, and the same screen position hosts different tables over time.
The title is the identity; the window is just where it was drawn.

### Occlusion and validity
Occluded hands are RECORDED and FLAGGED, never silently dropped. They are
then excluded from stats and the hand browser by default.

The distinction matters because a missing hand and an unreadable hand look
identical once written, and they mean different things:
- Stat denominators. WTSD% and 3bet% are ratios. Occlusion is not random —
  it happens where windows overlap and where dialogs pop, which correlates
  with particular tables and seats, so dropping silently biases exactly
  the per-position stats v2 is for. Every stat must be able to report the
  denominator it used and how many hands it excluded.
- Re-parse measurement. "How many unreadable hands did this CV change
  recover?" is unanswerable if they were never written.
- `partial` is not `invalid`. Occlusion over an empty seat, or over the
  board after the hand ended, costs nothing. Early occlusion detection
  will be crude and over-flag; keeping the hands lets them be
  reclassified later instead of being lost at write time.

`WHERE validity = 'ok'` is reversible. Deleting is not.

### Evidence, since videos are deleted
Source videos are discarded after parsing, so a frame number stops being
checkable once the video is gone. Therefore: for any field below a
confidence threshold, and for every hand flagged `partial`/`invalid`,
save the cropped source region as a small PNG under `out/evidence/` and
reference it from the record. This keeps "why did it think that?"
answerable, and it is the only way to audit or improve a parse after the
footage is gone. Also store the video's hash, resolution, fps and
duration on the `videos` row so the parse is attributable to something.

### Schema (layer 2) — `railbird/db/schema.sql`
Three decisions in it worth stating plainly:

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
   `t_uncertainty_ms` alongside it, on `actions`. At 1fps uncertainty is
   ±500ms, which is useless for snap-vs-tank and must be visible as such
   rather than implied by a bare timestamp.

   `hands.t_start_ms` / `t_end_ms` ARE populated, and are not the same
   thing: they say where in the video a hand sits, not how long an action
   took. Use them, not `frame_start`, for anything a human reads or sorts
   on. A frame index counts SAMPLED frames, so it changes meaning with
   `--fps` and is not comparable between two parses of one video.

### Services
**On the SPA.** This originally said "server-rendered templates; no SPA for
v1", and that was overruled deliberately (2026-12-04, by the user) in favour
of React. The cost is real and is the reason the rule existed: `npm install
&& npm run build` in `web/` is now part of bringing the repo up on a new
machine, so "clone and run" needs Node. The server serves a plain page
explaining that when `web/dist` is missing, rather than a blank screen.

Two rules that follow:
- The API must stay the only contract. Every page gets its data from
  `/api/...`; nothing is templated server-side. `db/queries.py` returns
  plain dicts for exactly this reason.
- Formatting belongs in the browser. Dates, durations, stakes and times are
  formatted in `web/src/lib/format.js`, because the client knows the user's
  time zone and locale and the server does not. `started_at` crosses the
  wire as UTC ISO-8601 and is converted there.

Ingest is a background job writing progress to the `videos` row; the upload
page polls it. No Celery or Redis — a worker process and a status column
are enough at this scale.

### render.py
`render.py` doing double duty is deliberate: v1's "show me a hand as text
so I can check it" is exactly what v3 needs to feed a model, so building
the honest text view early pays twice.

## Constraints
Never downscale frames — seat text is ~12px tall at native resolution,
and less than that when many tables are tiled.
No absolute pixel coordinates for anything inside a table window; window
size varies with how many tables are tiled.
Build the pipeline incrementally; verify each stage on real frames
before moving to the next.
Report real hit rates. Do not add heuristics to cover detection misses
before the miss rate has been measured and understood.
The database is derived. If you find yourself writing a migration to
preserve parsed data, stop — rebuild from JSONL instead.
UI copy is kept short. Before writing or editing any user-visible string in
`web/` or any `note`/`caveat` served by the API, read `docs/writing.md` and
hold to its budgets: one sentence under a control, three in a disclosure.
Explanation of why the system works this way goes in `docs/`, not on screen.
