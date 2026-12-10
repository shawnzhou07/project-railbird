# out/ — the parse artifacts

Layer 1 lives here: one JSONL per recording, `out/<video_id>.jsonl`, one
hand per line, plus `out/evidence/` for the cropped PNGs a low-confidence
field or a flagged hand leaves behind. `railbird parse` writes it and
`railbird.db.load` replays it into the SQLite query layer, which is derived
and disposable — if a fact is in the database and in no JSONL, that is a bug.

Everything in here is ignored except this file. The artifacts are ignored
because they are regenerated whenever the CV changes and are large; the
footage is ignored because it is discarded after parsing and never belonged
in the repo. That is also why this file is tracked: a clean checkout should
show that the folder exists and say what goes in it, rather than leave a
first run wondering where the output went.

## Measuring a change against the corpus

A stat change is not finished until it has been run over real hands, and
every number in `docs/stats.md` came from this folder. Drop the artifacts
here and rebuild:

    python -m railbird.cli load out/*.jsonl --db out/railbird.db

The corpus is not in the repo and is not in any cloud session. Anyone
measuring from outside this machine needs this folder reachable from where
they are running.
