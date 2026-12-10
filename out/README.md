# out/ — where the parse artifacts go, and where they actually are

Layer 1 is one JSONL per recording, `out/<video_id>.jsonl`, one hand per
line, with `out/evidence/` for the cropped PNGs a low-confidence field or a
flagged hand leaves behind. `railbird parse` writes it and `railbird.db.load`
replays it into the SQLite query layer, which is derived and disposable — if
a fact is in the database and in no JSONL, that is a bug.

**This folder is not where a running install keeps them.** `server/app.py`
puts the data directory at `~/railbird-data` (override with `RAILBIRD_DATA`),
outside the repo on purpose: the footage is retained so old hands can be
re-parsed as the CV improves, and a checkout under an iCloud-synced folder
would push tens of gigabytes of video into iCloud. So the real artifacts are
in `$RAILBIRD_DATA/out`, the recordings in `$RAILBIRD_DATA/uploads`, and this
folder holds whatever a bare `railbird parse --out out/...` was pointed at —
usually a test clip.

Everything in here is ignored except this file, and this file is tracked so a
clean checkout says where the output went rather than leaving a first run to
guess.

## Measuring a change against the corpus

A stat change is not finished until it has been run over real hands, and
every number in `docs/stats.md` came from the data directory rather than from
here. Rebuild the query layer from the artifacts:

    python -m railbird.cli load "$RAILBIRD_DATA"/out/*.jsonl \
        --db "$RAILBIRD_DATA"/out/railbird.db

Each artifact has a `.notes.jsonl.gz` beside it, so that replay works with
the video long gone. None of it is in the repo and none of it is in a cloud
session: measuring from anywhere else needs the data directory reachable from
there.
