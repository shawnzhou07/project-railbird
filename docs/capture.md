# How to record so the hands come back clean

Everything here is measured on the 23-recording corpus
(`scripts/window_census.py`, `scripts/resolution_census.py`,
`scripts/fps_above_8.py`, docs/stats.md 33, 34.3, 34.5). "Clean" means a hand
carrying no flag at all, which is the only kind that counts in a stat.

## The one rule that matters

**Every table window must sit entirely inside the recorded region.**

A window drawn wider than the capture frame is cut at the frame edge. That
loses seat plates and chops table sessions in half, and it is the single
strongest predictor of how many clean hands a recording gives up. At an
identical 715px window width:

| what was tiled | clipped windows | clean hands | sessions cut short |
|---|---|---|---|
| 4 tables, fitting | 6–12% | **43.6–49.6%** | 4.1–7.7% |
| 2–3 tables, overflowing | 25–98% | 14–32% | 22–55% |

Before you start recording, check the preview: no window edge should touch or
cross the boundary of the captured area.

## The setup that produced the best recordings

1. **Four tables, tiled 2x2, all four fully visible.** The four-table
   recordings are the cleanest in the corpus. Fewer tables is *worse*, not
   better, because the windows grow and start overflowing the capture.
2. **Record tall.** Height is what runs out first. The five worst recordings
   in the corpus are 1920x942 — wide and short, so a tiling leaves each window
   only a few hundred pixels high, despite being a third wider than average.
   If you have to choose, give up width for height.
3. **Capture the title bars.** Table identity comes from the window title
   (`NLHA Purple 17 - $0.25 / $0.50`). A window whose title bar is cut off the
   top of the capture cannot be named and its hands land in an
   `unidentified-*` bucket. Position the windows so every title bar is inside
   the frame.
4. **Don't retile or move windows mid-recording.** Stable tiling throughout.
5. **Keep windows from overlapping each other**, and keep dialogs and the
   mouse off the seat plates where you can. (This one is sensible rather than
   measured — the occlusion column in the census doesn't yet discriminate.)

## Things you do *not* need to do

- **Don't chase resolution.** It does not predict quality. Fourteen recordings
  within 8 pixels of each other in width run from 7.8% to 38.9% clean. Window
  size and clipping decide it, not pixel count.
- **Don't tile 5–8 tables to get more volume.** At ~620px the windows get
  narrow enough that seat reads start degrading (half-read hole cards rise
  from 1.6–3.8% at 715px to 4.6–6.3% at 634px), and the title strip gets cut
  short. The parser copes with the cut title now, but the seat text is a real
  loss.
- **Don't record at a higher frame rate.** The parser samples at 8 fps and
  that is settled: 12 and 16 fps buy zero extra clean hands at 1.6–2.1x the
  ingest cost. Whatever QuickTime records at is fine.

## Starting and stopping

- **One continuous file per sitting is best.** If you stop and restart while
  still sitting at a table, the parser can rejoin the table across the two
  files, but only if the gap is under 10 minutes and the seating and stacks
  still agree. Above that it has no way to tell a table nobody played from a
  table nobody watched, and it leaves the sessions apart.
- **Hand the original file over, don't re-export it.** A session is named by
  when it was recorded, read from the file container's `creation_time`.
  Re-encoding or exporting through another app can drop that, and then the
  recording has no date.
