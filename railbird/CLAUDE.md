# railbird/ — pipeline notes

Loaded when working under `railbird/`. The root CLAUDE.md still holds the
goal, scope note, storage rules and constraints.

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

**Every "white text" gate in here was measured on 2x footage and is wrong
for 1x.** White print blends into whatever is behind it, so on a coloured
card back or on green felt the stroke's own pixels are dim and saturated.
A cap of S<=60 ate 18% of a rank's ink and read one chip label in 965
windows; a spade, being white on near-black, lost nothing, which is why
the fault read as "one hole card of two" (docs/stats.md 57). Before
tuning any colour gate here, check which capture scale it was set on.

**Unverified:** one colour probe of seat stack text came back near-grey
(BGR ~142,142,144) rather than the cyan it appears to be — the sample
coords may have been off. Re-check before anchoring seat detection on
colour. Plate geometry + the "BB" suffix is the safer anchor.

## Variable window scale — seat geometry must be relative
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

## Player identity resolution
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
layer-2 exception in the root CLAUDE.md.
