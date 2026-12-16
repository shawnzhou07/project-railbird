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

Most of the battery is now RUNNING, and the reason the old note said it
could not be is worth keeping: it assumed every stat had to come from
`actions`, the badge channel, which is a lower bound rather than a
transcript. It does not. The money channel reads each seat's commitment
from its STACK, continuously, and reconciles the total against an
independently-read pot caption; the betting ORDER is then the rules of
poker once the button is corroborated. So who faced what — every
denominator — needs no detector at all, and who raised what comes from
replaying the round over each seat's commitment trajectory
(`db/paths.py`, `db/post.py`, docs/stats.md 16).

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
not (docs/stats.md 23). On 13 recordings the replay closes 159 of the 167
gated hands that have a trajectory, and the ten stats that were one line each
off the same walk ship with it: Fold to Open, BB/SB Defend vs an open,
Isolate, Over-limp, Call 3Bet, Fold to 4Bet, Fold to Squeeze, 3Bet IP/OOP and
the open/3bet sizing family.

The aggression FREQUENCY was the last thing blocked here, and it is now
RUNNING. What blocked it was a statement about arithmetic -- on a street
NOBODY bet the final level is zero, nothing is owing, and a seat that checked
is indistinguishable from one whose stack was never read -- and not a
statement about the pixels. A check leaves marks: the action pill is AMBER for
the passive family, and on an unbet street there is nothing to call and
nothing to post, so amber is a check; the seat still holds cards; and a stack
READ repeatedly and never falling is a different observation from a stack
nobody read. `commitments.witnessed_checks` records that per round, and where
it was not made the seat-street is UNOBSERVED rather than scored as passive.
Measured on 22 recordings: 85.2% of unbet seat-rounds are witnessed, and AFq
and `Bet <street>` ship on it (docs/stats.md 30).

AFq was to be read as a FLOOR because a street somebody BET reconciled 39%
of the time against 83% for a street nobody bet, so the streets that got
read over-represented the checked ones two to one. **That is now largely
FIXED: 72.4% against 83.1%, a gap of 11 points rather than 44** (70
recordings, `scripts/check_census.py`). The cause was not the bet -- it was
that a street's pot was read as the MEDIAN caption over the street, and GG
sweeps a street's chips into the middle before its last frame, so the
caption jumps mid-street and only a street somebody bet has a jump to
average across. `commitments._opening_pot` reads the street's smallest
corroborated caption instead (docs/stats.md 40). The same fix took the
preflop target, which was the flop street's median, and with it clean hands
reconciling went 909 -> 1067 of ~2700. AFq still carries what is left of the
mix, and AF is immune either way -- both its terms live on bet streets, so
the mix cancels.

Check-raise and float were once listed as blocked on the same grounds and
should not have been: both require a bet on the street by definition, and a
check inside a street whose money reconciled and whose replay closed is
WITNESSED rather than inferred (docs/stats.md 20). Inter-action timing is
still v1.5.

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
The ante and the `[N]` are both OPTIONAL and must stay that way: with five or
six tables tiled the window is ~620px wide and the title strip stops at the
window edge, so the line is cut after the blinds. The text comes back perfect
and requiring `[N]` refused 26% of one recording's window reads, which
fragmented its 16 tables into 203 sessions (docs/stats.md 33). `[N]` is not
identity anyway. The cost of accepting a cut line is a read cut mid-number, so
a blind of zero or a bb under the sb is refused instead.
Table numbers are zero-padded in the UI (`NLHA Purple 08`). Keep the table
number as a string — int() it and `08` and `8` stop being the same table.

**Known edge case:** the capture crops the title bars off the top row of
windows, so those tables cannot be identified by title. This is a capture
artifact, not a property of the game: position the windows so all title
bars are visible when recording and it does not arise. Future recordings
will do that. The seat-roster + stack-size fingerprint fallback is
therefore DEFERRED, not v1 — for existing footage, label those tables
`unidentified-A`, `unidentified-B` and carry on.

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

### Variable window scale — seat geometry must be relative
Window size is NOT fixed. The same desktop may be tiled 2x1, 2x2, or with
six to eight tables at once, and the windows shrink accordingly. So:
- No absolute pixel offsets for seat plates, cards or stack text.
- `windows.py` must therefore recover each window's EXTENTS, not just its
  top-left corner. The traffic lights pin the corner only; extents need
  their own detector (table felt region, or window background
  segmentation). This is now required work, not optional.
- Detect the table, normalise it to a canonical size, and express every
  seat anchor relative to that.

**Open risk, must be measured before building seats.py:** at 6-8 tables
on a ~2376px-wide desktop each window is roughly 590-790px wide, versus
~1190px at 2x2. Seat text documented at ~12px tall at 2x2 falls to ~6-8px
there, which may be below what Tesseract can read at any upscale. Measure
the actual glyph height on a real 6-table frame before committing to the
6-8 table case. If it is unreadable, that is a capture-side fix (record
at higher resolution, or fewer tables per recording), not something to
solve with a better threshold.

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

### Player identity resolution
Seat names are OCR'd from small text and come back noisy, so one opponent
becomes several strings. Never key stats on a raw string: resolve to a
`player_id` first.

**Scope: the whole corpus, in one pass.** `pipeline.relink` reads every
JSONL artifact and resolves them together, because an opponent met in two
recordings can only be joined by something that can see both at once.
`parse` also resolves within the video it is parsing, so each artifact
stands on its own, and relink then supersedes it. Both are the same
`resolve`, at two scopes. Consequences worth knowing before touching this:
- Ingesting a new video changes identities in the videos already loaded,
  so the hand tables are cleared and replayed on every ingest. Cheap at
  this scale (hundreds of hands); revisit if that stops being true.
- `player_id` is derived from the cluster, so re-resolving mints new ids
  and abandons the old. Never store anything against a `player_id` that
  cannot be rebuilt — except `notes` and `identity_decisions`, which are
  user data and are keyed so they survive.
- The same-hand and same-session vetoes in `_compatible` key on globally
  unique hand and session ids, so they do the right thing across videos
  with no change.

The ladder, cheapest rung first:

1. **Within-session per-seat consensus (v1).** A seat held for N frames
   gives N reads of one name. Vote across them — modal string, or
   character-wise vote weighted by per-character confidence. This is the
   single biggest win and it is a dozen lines. Seat number is a
   WITHIN-session anchor only and is discarded afterwards; people sit
   elsewhere on other days and that is irrelevant here.
2. **Per-character confidence as wildcards — MEASURED AND REJECTED.** Do
   not build this. TSV reports confidence per WORD and a seat name is one
   word; hOCR does report per character, and it does not discriminate:
   median 98.6 on characters that were right against 97.9 on characters
   that were wrong, with no wrong character below 70. Tesseract is
   confidently wrong, so wildcarding the doubtful characters wildcards
   nothing. What replaced it, and works: character-wise voting ACROSS
   tables (`registry.vote`) — the errors are systematic per seat, so
   per-seat voting locks a mistake in while cross-table voting recovers
   the name exactly. See the docstring in `registry.py` for the numbers.
3. **OCR-weighted fuzzy match (v2).** Edit distance where confusion pairs
   (0/O, 1/l/I, 8/B, 5/S, rn/m) cost a fraction of an arbitrary
   substitution.
4. **Manual review (v2).** Auto-merge above a high threshold, auto-reject
   below a low one; only the middle band reaches the user.
5. **Avatar perceptual hash (v2, optional).** An identity signal fully
   independent of OCR. The strongest single addition if name matching
   turns out to be the bottleneck.

Usernames are stable on GG. Players can rename, but only once and rarely,
so a rename is handled as a manual merge of two names onto one player_id
rather than by anything automatic.

Manual review only scales if:
- **The unit of review is a cluster, not a hand.** "40 hands, seat 4,
  Purple 08, 03:12-03:48, read as `Fish_S1ayer88` — same as
  `Fish_Slayer88`?" One decision, 40 hands.
- **Negative verdicts are stored too.** `identity_decisions` holds both
  "same" and "NOT same", keyed on the pair, or every re-parse re-asks the
  same questions forever. This is the bit people skip and regret.
- **The queue is sorted by hand count.** Resolving the 20 regs who make up
  most of the volume is the whole job; the long tail can stay unresolved
  indefinitely without hurting anything.

Manual decisions are USER DATA. They survive every rebuild — see the
layer-2 exception.

### Evidence, since videos are deleted
Source videos are discarded after parsing, so a frame number stops being
checkable once the video is gone. Therefore: for any field below a
confidence threshold, and for every hand flagged `partial`/`invalid`,
save the cropped source region as a small PNG under `out/evidence/` and
reference it from the record. This keeps "why did it think that?"
answerable, and it is the only way to audit or improve a parse after the
footage is gone. Also store the video's hash, resolution, fps and
duration on the `videos` row so the parse is attributable to something.

### Schema sketch (layer 2)
    videos              ingest job: path, hash, fps, duration, status,
                        progress, error summary, parser version, and
                        started_at -- when the RECORDING was made, from the
                        container's creation_time. A session is named by
                        that, never by its filename.
    table_sessions      a table observed over a contiguous span
    hands               hand_id PK (deterministic), table_session,
                        frame_start/end AND t_start_ms/t_end_ms, board,
                        pot, hero_seat, validity, confidence
    hand_players        hand_id, seat, player_id, position, stack,
                        hole_cards (null unless known)
    actions             hand_id, street, seq, player_id, action, amount,
                        frame, t_ms, t_uncertainty_ms
    occlusions          hand_id, frame span, region, cause, what it cost
    player_observations raw per-hand OCR of a seat name, with confidence
    players             resolved identity  [REGISTRY SEAM — see scope note]
    player_aliases      raw read -> player, auto or manual. Keyed on the
                        NAME alone: identity resolves corpus-wide, so one
                        name is one player across every recording
    identity_decisions  pairwise same/not-same verdicts, auto or manual,
                        USER DATA  [REGISTRY SEAM]
    evidence            cropped PNG of a field's source region, kept for
                        low-confidence fields and flagged hands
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
   `t_uncertainty_ms` alongside it, on `actions`. At 1fps uncertainty is
   ±500ms, which is useless for snap-vs-tank and must be visible as such
   rather than implied by a bare timestamp.

   `hands.t_start_ms` / `t_end_ms` ARE populated, and are not the same
   thing: they say where in the video a hand sits, not how long an action
   took. Use them, not `frame_start`, for anything a human reads or sorts
   on. A frame index counts SAMPLED frames, so it changes meaning with
   `--fps` and is not comparable between two parses of one video.

### Services
    railbird/           parse pipeline (below), pure Python, no web deps
    railbird/db/        schema.sql, load.py (JSONL -> SQLite),
                        queries.py (opponent search + aggregates)
                        [queries.py is REGISTRY SEAM]
    server/             FastAPI: JSON API only. Upload, job status, session
                        and hand browse, opponent search + profiles
    web/                Vite + React single-page app (src/, built to dist/)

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
