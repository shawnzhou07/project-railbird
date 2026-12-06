-- Derived query layer. Rebuilt from the JSONL at any time.
-- Nothing in here is a source of truth EXCEPT identity_decisions and
-- notes, which are user-authored and must survive a rebuild.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id        TEXT PRIMARY KEY,
    path            TEXT,
    sha256          TEXT,
    width           INTEGER,
    height          INTEGER,
    fps             REAL,
    duration_s      REAL,
    -- When the RECORDING started (container creation_time, ISO-8601 UTC).
    -- A session is named by this, not by its filename. Null when the file
    -- carries no such tag; the UI then falls back to the ingest time.
    started_at      TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending|running|done|failed
    progress        REAL NOT NULL DEFAULT 0.0,
    -- Last time the worker reported progress. A status column alone cannot
    -- tell a slow parse from a dead one: the worker is a daemon thread, so a
    -- server restart or a broken process pool leaves the row saying 'running'
    -- for ever. Elapsed time since this is what the UI shows as a stall.
    heartbeat_at    TEXT,
    error           TEXT,
    parser_version  TEXT,
    -- The rate frames were SAMPLED at, not the recording's own fps above.
    -- Part of the parse's identity: a frame index counts sampled frames, so
    -- two parses at different rates are not comparable. Re-ingest repeats it.
    sample_fps      REAL,
    -- When the CURRENT run started, as distinct from created_at, which is
    -- when the file was first registered. Re-ingest resets this; without it
    -- the elapsed clock counts from the original upload and the ETA
    -- extrapolates from an elapsed time that never happened.
    run_started_at  TEXT,
    -- Which stage the worker is in. Frame reading is only part of a parse:
    -- tracking, identity, the evidence pass and the corpus reload all follow
    -- it, and the evidence pass re-reads the whole video. Without a phase the
    -- UI cannot tell those from a hang, and reported them as stalls.
    phase           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS table_sessions (
    table_session_id TEXT PRIMARY KEY,
    video_id        TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    game            TEXT,
    pool            TEXT,
    table_no        TEXT,      -- string: zero-padded in the UI
    sb              REAL,
    bb              REAL,
    ante            REAL,
    max_seats       INTEGER,
    frame_start     INTEGER,
    frame_end       INTEGER
);
CREATE INDEX IF NOT EXISTS ix_ts_video ON table_sessions(video_id);

CREATE TABLE IF NOT EXISTS hands (
    hand_id         TEXT PRIMARY KEY,
    video_id        TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    table_session_id TEXT NOT NULL REFERENCES table_sessions(table_session_id) ON DELETE CASCADE,
    frame_start     INTEGER,
    frame_end       INTEGER,
    -- Position in the source video. frame_* counts SAMPLED frames and is not
    -- comparable across parses at different --fps; t_* is.
    t_start_ms      INTEGER,
    t_end_ms        INTEGER,
    validity        TEXT NOT NULL DEFAULT 'ok',   -- ok|partial|invalid
    confidence      REAL,
    hero_seat       INTEGER,
    button_seat     INTEGER,
    board           TEXT,       -- space-separated, e.g. "As Kd 7h"
    pot             REAL
);
CREATE INDEX IF NOT EXISTS ix_hands_session ON hands(table_session_id);
-- Stats filter on this constantly; see the occlusion rule in CLAUDE.md.
CREATE INDEX IF NOT EXISTS ix_hands_validity ON hands(validity);

CREATE TABLE IF NOT EXISTS hand_players (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    seat            INTEGER NOT NULL,
    player_id       TEXT REFERENCES players(player_id),
    stack           REAL,
    stack_confidence REAL,
    hole_cards      TEXT,
    is_hero         INTEGER NOT NULL DEFAULT 0,
    dealt_in        INTEGER,          -- 1 dealt, 0 waiting for the blinds, NULL unknown
    has_cards       INTEGER NOT NULL DEFAULT 1,
    is_dealer       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hand_id, seat)
);
CREATE INDEX IF NOT EXISTS ix_hp_player ON hand_players(player_id);

CREATE TABLE IF NOT EXISTS actions (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    street          TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    seat            INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    amount          REAL,
    frame           INTEGER,
    t_ms            INTEGER,
    t_uncertainty_ms INTEGER,   -- never read t_ms without this
    confidence      REAL,
    PRIMARY KEY (hand_id, street, seq)
);

CREATE TABLE IF NOT EXISTS occlusions (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    frame_start     INTEGER,
    frame_end       INTEGER,
    region          TEXT,
    breaks          TEXT,   -- which use of the record this breaks; tracker.BREAKS
    cause           TEXT,
    cost            TEXT
);
CREATE INDEX IF NOT EXISTS ix_occ_hand ON occlusions(hand_id);

CREATE TABLE IF NOT EXISTS evidence (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    path            TEXT NOT NULL,
    frame           INTEGER,
    region          TEXT,
    field           TEXT
);

-- ---------------------------------------------------------------------
-- REGISTRY SEAM. Everything below is opponent identity. It can be left
-- empty and the rest of the pipeline still works; see the scope note.
-- ---------------------------------------------------------------------

-- Raw OCR, one row per seat per hand. Never cleaned, never deduped.
CREATE TABLE IF NOT EXISTS player_observations (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    seat            INTEGER NOT NULL,
    name_raw        TEXT,
    name_confidence REAL,
    PRIMARY KEY (hand_id, seat)
);
CREATE INDEX IF NOT EXISTS ix_obs_name ON player_observations(name_raw);

CREATE TABLE IF NOT EXISTS players (
    player_id       TEXT PRIMARY KEY,
    display_name    TEXT
);

-- Keyed on `name` alone, because identity is now resolved over the whole
-- corpus at once (pipeline.relink) rather than per video.
--
-- This was briefly keyed on (video_id, name), and the reason it changed is
-- worth keeping: resolution used to run once per video, so one name could
-- legitimately belong to two player_ids and a global key let the second
-- video's load steal the first's rows -- 35 of 61 players ended up with no
-- alias at all. Scoping by video fixed that symptom and locked in the cause,
-- which was that an opponent met twice WAS two people as far as the database
-- was concerned. Resolving corpus-wide removes the ambiguity at its root: one
-- name maps to one player across every recording, so the scope is wrong now
-- and a global key is correct again.
CREATE TABLE IF NOT EXISTS player_aliases (
    name            TEXT PRIMARY KEY,
    player_id       TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    source          TEXT NOT NULL,   -- consensus|fuzzy|manual
    confidence      REAL
);
CREATE INDEX IF NOT EXISTS ix_alias_player ON player_aliases(player_id);

-- USER DATA. Survives rebuilds. Holds NOT-same verdicts as well as same,
-- or every re-parse re-asks the same questions forever.
CREATE TABLE IF NOT EXISTS identity_decisions (
    name_a          TEXT NOT NULL,
    name_b          TEXT NOT NULL,
    same            INTEGER NOT NULL,   -- 1 = same player, 0 = NOT same
    source          TEXT NOT NULL,      -- manual|fuzzy
    decided_at      TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (name_a, name_b)
);

-- USER DATA. (v3)
CREATE TABLE IF NOT EXISTS notes (
    player_id       TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    body            TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
