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
    -- Where the hand sits in its table session, from 1. The order was always
    -- implicit in the artifact and in t_start_ms; this records it, because
    -- pot attribution reads the NEXT hand's stacks and the button audit reads
    -- the PREVIOUS hand's button, so an order silently lost is two families
    -- of statistics silently wrong. NULL on an artifact parsed before it.
    hand_no         INTEGER,
    validity        TEXT NOT NULL DEFAULT 'ok',   -- ok|partial|invalid
    confidence      REAL,
    hero_seat       INTEGER,
    button_seat     INTEGER,
    board           TEXT,       -- space-separated, e.g. "As Kd 7h"
    pot             REAL
);
CREATE INDEX IF NOT EXISTS ix_hands_session ON hands(table_session_id);
-- Hands are counted PER RECORDING all over the app -- the sessions list does
-- it five times per video, the ingest page polls that list every couple of
-- seconds -- and without this every one of those counts is a full scan of
-- `hands`. Measured on a 23-recording, 34,500-hand database: /api/sessions
-- took 13.4 SECONDS without it and 69ms with it.
CREATE INDEX IF NOT EXISTS ix_hands_video ON hands(video_id);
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
    -- NULL = the plate was never judged. Not the same as folded, and not
    -- the same as still in. See model.Seat.has_cards.
    has_cards       INTEGER,
    is_dealer       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hand_id, seat)
);
CREATE INDEX IF NOT EXISTS ix_hp_player ON hand_players(player_id);
-- hand_players is reached BY HAND far more often than by player, and the
-- primary key's hand_id prefix only covers lookups that do not also need the
-- row. Covering is_hero and player_id lets the opponent count per recording
-- answer out of the index: 69ms -> 57ms on the sessions list above.
CREATE INDEX IF NOT EXISTS ix_hp_hand ON hand_players(hand_id, is_hero, player_id);
-- The opponents list aggregates EVERY hand_players row by player -- counts,
-- distinct hands, distinct sessions -- and LIMIT cannot shorten an aggregate,
-- so the whole table is walked whatever is being searched for. Grouping
-- answers out of this index instead of the table: measured on a synthetic
-- 112-recording, 27k-hand, 178k-seat database, queries.search_players('')
-- 636ms -> 299ms and a typed search 320ms -> 140ms.
CREATE INDEX IF NOT EXISTS ix_hp_player_hand
    ON hand_players(player_id, hand_id, is_hero);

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
    -- witnessed | inferred | ambiguous | deduced | NULL. `seq` always holds
    -- an order; this says whether to believe it, and `deduced` says the
    -- action itself was never observed -- the rules required it. See
    -- model.Action.order. Any stat that turns on who the aggressor was must
    -- filter on this.
    "order"         TEXT,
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

-- One row per player per hand: PT3's flag model (docs/stats.md 2, railbird/db/stats.py).
-- Derived and disposable like everything else here; rebuilt from the JSONL.
--
-- Every statistic on the opponent page is a pure aggregate over this table and
-- nothing else. Flags are computed ONCE, at load, from the same hand in the
-- same pass, which is what keeps each rate's numerator and denominator from
-- drifting apart -- `could have` is the half that is impossible to reconstruct
-- afterwards from a summary.
--
-- NULL is a THIRD value here and must stay one: it means the street or the
-- action could not be observed, which is not "did not happen". Coercing it to
-- 0 would count a street nobody watched as one the player folded. Every
-- aggregate filters IS NOT NULL on both halves of the ratio and reports what
-- it dropped.
--
-- Columns exist only for flags that are actually filled. 3bet, cbet, steal,
-- donk, float and check-raise have no columns yet by intent: all of them need
-- action ORDER or the previous street's aggressor, neither of which this
-- parser witnesses, and a column of zeros reads as "never did it" rather than
-- "never watched".
CREATE TABLE IF NOT EXISTS hand_player_stats (
    hand_id         TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    seat            INTEGER NOT NULL,
    player_id       TEXT REFERENCES players(player_id),

    -- Dimensions, not statistics: these split a report into rows.
    position        INTEGER,   -- seats off the button; blinds pinned 8=BB, 9=SB
    n_dealt         INTEGER,   -- players dealt into THIS hand, not max_seats
    n_board         INTEGER,   -- board cards at the end; gates the fold flags

    -- Gate B: presence. Needs no action order, which is why it is filled.
    saw_flop        INTEGER,
    saw_turn        INTEGER,
    saw_river       INTEGER,
    saw_showdown    INTEGER,

    -- Gate A, as far as a LOWER-BOUND action list honestly supports.
    -- vpip_inferred marks a vpip that came from the rule "nobody but the big
    -- blind sees a flop for free" rather than from a read action.
    vpip            INTEGER,  vpip_opp        INTEGER,
    vpip_inferred   INTEGER,
    pfr             INTEGER,  pfr_opp         INTEGER,
    -- PFR recovered from the stack channel rather than from a read badge: a
    -- seat alone on a voluntary betting rung cannot have been calling, since
    -- a caller shares the rung with whoever it called. Reported separately
    -- like vpip_inferred so the evidence behind the number stays visible.
    -- Measured: finds 85 raises where badges saw 57. See db/stats._pfr.
    pfr_from_money  INTEGER,
    -- Big blinds this seat put in preflop, from stack deltas, and NULL unless
    -- the hand's commitments reconciled with the pot caption. The only
    -- per-player quantity in this table checked against an independent
    -- reading of the same hand. See railbird/commitments.py.
    committed_pf    REAL,

    -- Entered the pot for exactly one big blind: a voluntary call of the
    -- blind and nothing more. Read from the TOTAL preflop commitment (stack
    -- channel plus the blind this seat posted), so it needs neither action
    -- order nor attribution -- the smallest legal open is two big blinds.
    -- NULL for the two blinds, who cannot limp, and on any hand whose
    -- commitments did not reconcile or whose button was not corroborated.
    limp            INTEGER,  limp_opp        INTEGER,

    -- Gate B derived, like the fold flags below: dealt in, and gone before
    -- the flop came down. The opportunity needs the board to have REACHED a
    -- flop, or a hand that ended preflop would score its whole field as
    -- having folded it.
    fold_pf         INTEGER,  fold_pf_opp     INTEGER,

    -- A blind that did not match a preflop raise. Blinds only: whether a seat
    -- FACED a raise is an order question anywhere else, but the blinds act
    -- after every other seat in the first round, so a rung above the big
    -- blind existed by the time they were asked -- unless the blind put it
    -- there itself, which is excluded. Read off the money, not presence, so
    -- it survives a hand that ended before a flop.
    fold_pf_raise   INTEGER,  fold_pf_raise_opp INTEGER,

    -- Preflop ladder, from the same money channel plus the rules of betting
    -- order. Filled only where the commitments reconciled with the pot, the
    -- button was corroborated, and the hand is one of the two shapes whose
    -- ladder the FINAL amounts can still be read from -- one voluntary rung,
    -- or two with the top one unshared. Anything below the top rung is
    -- unreadable: its raiser may have moved up and left a lone caller behind
    -- it. See railbird/db/ladder.py.
    rfi             INTEGER,  rfi_opp         INTEGER,
    p_3bet          INTEGER,  p_3bet_opp      INTEGER,
    -- A DIMENSION and not a statistic, like `position` above: the OPENER's
    -- position on a seat-hand that faced an open, in the same encoding.
    -- PT4's 3Bet VS Position is the 3bet rate grouped by this column instead
    -- of by the 3bettor's own seat. See railbird/db/ladder._three_bet.
    p_3bet_vs       INTEGER,
    -- The open was placed by whose stack moved first rather than by a rule
    -- (11 right in 13, measured). 1 on every seat-hand whose flags above rest
    -- on it, so the page can say how much of the rate it is holding up.
    open_from_timing INTEGER,
    -- A 3bet is in this hand and no rule could say whose. The 3bet flags are
    -- NULL here rather than 0 -- zeroes would deny a raise that demonstrably
    -- happened -- and this counts the hole, which makes 3Bet% a lower bound
    -- of a knowable size instead of an unqualified number.
    p_3bet_void     INTEGER,

    -- The rest of the preflop battery, from the REPLAY (railbird/db/paths.py):
    -- the commitment channel keeps each seat's trajectory, so the betting
    -- round is walked turn by turn and every rung's raiser is named by the
    -- order rather than by which stack moved first. NULL on an artifact
    -- parsed before the trajectory was kept, and on a hand whose replay would
    -- not close -- path_read says which of the two readings a row rests on,
    -- path_void counts the hands the replay refused.
    --
    -- raises_standing at the moment a seat was ASKED is what makes these
    -- computable: facing one raise is a 3bet spot, facing two is a 4bet spot,
    -- and a seat that folded to the open is in the 3bet denominator. No
    -- witnessed action can supply that; the betting order can.
    p_4bet          INTEGER,  p_4bet_opp      INTEGER,
    fold_3bet       INTEGER,  fold_3bet_opp   INTEGER,
    cold_call       INTEGER,  cold_call_opp   INTEGER,
    steal_att       INTEGER,  steal_att_opp   INTEGER,
    fold_bb_steal   INTEGER,  fold_bb_steal_opp INTEGER,
    fold_sb_steal   INTEGER,  fold_sb_steal_opp INTEGER,
    steal_success   INTEGER,  steal_success_opp INTEGER,
    -- A raise over an open that somebody has already called. A different
    -- decision from a plain 3bet -- dead money in the pot and two players to
    -- get through -- so it is counted separately rather than folded in.
    squeeze         INTEGER,  squeeze_opp     INTEGER,

    -- The rest of the questions the same replay already answers. No new
    -- evidence and no new gate: each is one decision's shape off the same
    -- walk, and together they are the widest denominators the battery was
    -- missing. See railbird/db/ladder.py.
    fold_rfi        INTEGER,  fold_rfi_opp    INTEGER,
    defend_bb       INTEGER,  defend_bb_opp   INTEGER,
    defend_sb       INTEGER,  defend_sb_opp   INTEGER,
    fold_4bet       INTEGER,  fold_4bet_opp   INTEGER,
    isolate         INTEGER,  isolate_opp     INTEGER,
    over_limp       INTEGER,  over_limp_opp   INTEGER,
    fold_squeeze    INTEGER,  fold_squeeze_opp INTEGER,
    call_3bet       INTEGER,  call_3bet_opp   INTEGER,
    p_3bet_ip       INTEGER,  p_3bet_ip_opp   INTEGER,
    p_3bet_oop      INTEGER,  p_3bet_oop_opp  INTEGER,
    -- 3Bet against a STEAL: the same decision as the two above, restricted
    -- to opens made first-in from the cutoff, the button or the small blind.
    -- The replay names the stealer as the seat whose first-in raise put the
    -- standing raise count at one, so this needs nothing the 3bet column
    -- does not. See db/ladder._from_path.
    p_3bet_steal    INTEGER,  p_3bet_steal_opp INTEGER,

    -- What a limper did when the pot got raised behind it. The limp itself
    -- is in limp/limp_opp above; this is the second question, and it is the
    -- one that separates a passive limper from a trapper. Fold, call and
    -- raise share limp_fold_opp -- three answers to one question. Blinds
    -- excluded, as they are from isolate/over_limp: posted chips are not a
    -- limp. See db/ladder._limp_answers.
    limp_fold       INTEGER,  limp_fold_opp   INTEGER,
    limp_call       INTEGER,  limp_raise      INTEGER,

    -- Amounts, not flags: the trajectory holds what every rung was TO, so
    -- the sizing family is arithmetic over it. Big blinds, except the
    -- multiple, which is the 3bet over the open it raised.
    open_size       REAL,
    p_3bet_size     REAL,
    p_3bet_mult     REAL,

    -- AF's two terms, counted off the replayed round rather than off the
    -- badge channel: (bets + raises) / calls. Exact inside a street or a
    -- preflop round that was READ, because a missed bet or call would stop
    -- the money reconciling and the round would be refused. These are counts
    -- and not flags, so they sum across hands. See db/post._af.
    af_p_agg        INTEGER,  af_p_call       INTEGER,
    -- AFq's other two terms: (bets + raises) over every action taken. The
    -- FOLDS are witnessed the same way the calls are. The CHECKS are the one
    -- action arithmetic cannot witness on a round where no money moved, so
    -- af_*_check is NULL unless either money moved in the round -- which
    -- makes the pot caption bound it -- or the frames SAW the check: an amber
    -- action pill, or a stack read repeatedly and never moving with chips
    -- behind it (railbird/commitments.witnessed_checks). NULL takes the
    -- seat-round out of AFq's numerator and denominator together, which is
    -- the only way a denominator short by exactly the unread seats does not
    -- bias every player's AFq upward.
    af_p_check      INTEGER,  af_p_fold       INTEGER,
    path_read       INTEGER,
    path_void       INTEGER,

    -- Postflop, from the SAME replay run on each street's own money
    -- (railbird/db/post.py). The board length gives the street boundaries and
    -- a postflop street opens with nobody owing anything, so a stack fall is
    -- a commitment outright -- no blind to locate, no position needed to read
    -- the levels. What the street still needs is the previous street's
    -- aggressor, which is the last raiser of the previous replay.
    --
    -- A street is read only where its commitments reconciled against the
    -- DIFFERENCE of two pot captions (this street's opening caption and the
    -- next one's), which is a narrower check than the preflop one.
    -- path_<x>_read / path_<x>_void say which streets were read and which
    -- were refused, per seat-hand.
    cbet_f          INTEGER,  cbet_f_opp      INTEGER,
    fold_cbet_f     INTEGER,  fold_cbet_f_opp INTEGER,
    -- Call and raise share fold_cbet_f_opp: they are the three
    -- answers to one question and they sum to the opportunity.
    call_cbet_f     INTEGER,  raise_cbet_f  INTEGER,
    donk_f          INTEGER,  donk_f_opp      INTEGER,

    -- The answers to a DONK bet, which is its own question: bet into by a
    -- seat that is out of position and did not have the betting lead, in
    -- front of the continuation bet the aggressor was about to make.
    -- fold/call/raise share fold_donk_f_opp. See db/post._vs_donk.
    fold_donk_f     INTEGER,  fold_donk_f_opp INTEGER,
    call_donk_f     INTEGER,  raise_donk_f    INTEGER,
    -- Checked with nobody having bet, then faced a bet. checkraise_<x> is 1
    -- where the answer was a raise; the fold and the call live in the same
    -- denominator as the three cbet answers do. A check inside a closed,
    -- TRUSTED street is witnessed and not inferred -- the seats in the walk
    -- are the ones whose plate was seen holding cards, and the money
    -- reconciled -- which is why this is no longer blocked while the
    -- aggression FREQUENCIES, which need a check on a street nobody bet,
    -- still are. db/post._check_raise carries the argument.
    checkraise_f    INTEGER,  checkraise_f_opp INTEGER,
    -- Facing a bet from ANYONE, and facing a raise. Fold, call and raise
    -- share fold_bet_f_opp; facing a raise is a second question and carries
    -- its own. Wider than the cbet columns above, which need the preflop
    -- aggressor named and so inherit the preflop money gates -- these need
    -- only this street's own money and replay. See db/post._any_bet.
    fold_bet_f      INTEGER,  fold_bet_f_opp  INTEGER,
    call_bet_f      INTEGER,  raise_bet_f     INTEGER,
    fold_raise_f    INTEGER,  fold_raise_f_opp INTEGER,
    -- The continuation bettor's answer to a RAISE of its own cbet (PT4's
    -- "Fold to Raise After CBet"): the subset of fold_raise_f where the
    -- seat raised was the one that had taken the betting lead. Only the
    -- first raise over the cbet is scored. See db/post._raised_cbet.
    fold_raise_cbet_f INTEGER, fold_raise_cbet_f_opp INTEGER,
    -- The bettor's answer to being CHECK-RAISED, which is its own question
    -- rather than a slice of fold_raise_f: the raise came from a seat that
    -- had checked to it and could have bet itself. See db/post._fold_to_it.
    fold_cr_f        INTEGER,  fold_cr_f_opp    INTEGER,
    -- Call and raise of that check-raise, sharing fold_cr_f_opp.
    call_cr_f        INTEGER,  raise_cr_f       INTEGER,
    -- The street's OPENING bet as a percentage of the pot it was made into.
    -- The denominator is the street's opening pot caption, kept by
    -- commitments.reconstruct_streets as pot_base, and it is exact for the
    -- first bet of a street because nothing has gone in since the cards
    -- landed. NULL on an artifact parsed or rebuilt before pot_base was
    -- kept. See db/post._sizing.
    bet_size_f       REAL,
    cbet_t          INTEGER,  cbet_t_opp      INTEGER,
    fold_cbet_t     INTEGER,  fold_cbet_t_opp INTEGER,
    -- Call and raise share fold_cbet_t_opp: they are the three
    -- answers to one question and they sum to the opportunity.
    call_cbet_t     INTEGER,  raise_cbet_t  INTEGER,
    donk_t          INTEGER,  donk_t_opp      INTEGER,

    -- The answers to a donk bet; fold/call/raise share fold_donk_t_opp.
    fold_donk_t     INTEGER,  fold_donk_t_opp INTEGER,
    call_donk_t     INTEGER,  raise_donk_t    INTEGER,
    checkraise_t    INTEGER,  checkraise_t_opp INTEGER,
    -- Facing a bet from ANYONE, and facing a raise. Fold, call and raise
    -- share fold_bet_t_opp; facing a raise is a second question and carries
    -- its own. Wider than the cbet columns above, which need the preflop
    -- aggressor named and so inherit the preflop money gates -- these need
    -- only this street's own money and replay. See db/post._any_bet.
    fold_bet_t      INTEGER,  fold_bet_t_opp  INTEGER,
    call_bet_t      INTEGER,  raise_bet_t     INTEGER,
    fold_raise_t    INTEGER,  fold_raise_t_opp INTEGER,
    -- The continuation bettor's answer to a RAISE of its own cbet (PT4's
    -- "Fold to Raise After CBet"): the subset of fold_raise_t where the
    -- seat raised was the one that had taken the betting lead. Only the
    -- first raise over the cbet is scored. See db/post._raised_cbet.
    fold_raise_cbet_t INTEGER, fold_raise_cbet_t_opp INTEGER,
    -- The bettor's answer to being CHECK-RAISED, which is its own question
    -- rather than a slice of fold_raise_t: the raise came from a seat that
    -- had checked to it and could have bet itself. See db/post._fold_to_it.
    fold_cr_t        INTEGER,  fold_cr_t_opp    INTEGER,
    -- Call and raise of that check-raise, sharing fold_cr_t_opp.
    call_cr_t        INTEGER,  raise_cr_t       INTEGER,
    -- The street's OPENING bet as a percentage of the pot it was made into.
    -- The denominator is the street's opening pot caption, kept by
    -- commitments.reconstruct_streets as pot_base, and it is exact for the
    -- first bet of a street because nothing has gone in since the cards
    -- landed. NULL on an artifact parsed or rebuilt before pot_base was
    -- kept. See db/post._sizing.
    bet_size_t       REAL,
    cbet_r          INTEGER,  cbet_r_opp      INTEGER,
    fold_cbet_r     INTEGER,  fold_cbet_r_opp INTEGER,
    -- Call and raise share fold_cbet_r_opp: they are the three
    -- answers to one question and they sum to the opportunity.
    call_cbet_r     INTEGER,  raise_cbet_r  INTEGER,
    donk_r          INTEGER,  donk_r_opp      INTEGER,

    -- The answers to a donk bet; fold/call/raise share fold_donk_r_opp.
    fold_donk_r     INTEGER,  fold_donk_r_opp INTEGER,
    call_donk_r     INTEGER,  raise_donk_r    INTEGER,
    checkraise_r    INTEGER,  checkraise_r_opp INTEGER,
    -- Facing a bet from ANYONE, and facing a raise. Fold, call and raise
    -- share fold_bet_r_opp; facing a raise is a second question and carries
    -- its own. Wider than the cbet columns above, which need the preflop
    -- aggressor named and so inherit the preflop money gates -- these need
    -- only this street's own money and replay. See db/post._any_bet.
    fold_bet_r      INTEGER,  fold_bet_r_opp  INTEGER,
    call_bet_r      INTEGER,  raise_bet_r     INTEGER,
    fold_raise_r    INTEGER,  fold_raise_r_opp INTEGER,
    -- The continuation bettor's answer to a RAISE of its own cbet (PT4's
    -- "Fold to Raise After CBet"): the subset of fold_raise_r where the
    -- seat raised was the one that had taken the betting lead. Only the
    -- first raise over the cbet is scored. See db/post._raised_cbet.
    fold_raise_cbet_r INTEGER, fold_raise_cbet_r_opp INTEGER,
    -- The bettor's answer to being CHECK-RAISED, which is its own question
    -- rather than a slice of fold_raise_r: the raise came from a seat that
    -- had checked to it and could have bet itself. See db/post._fold_to_it.
    fold_cr_r        INTEGER,  fold_cr_r_opp    INTEGER,
    -- Call and raise of that check-raise, sharing fold_cr_r_opp.
    call_cr_r        INTEGER,  raise_cr_r       INTEGER,
    -- The street's OPENING bet as a percentage of the pot it was made into.
    -- The denominator is the street's opening pot caption, kept by
    -- commitments.reconstruct_streets as pot_base, and it is exact for the
    -- first bet of a street because nothing has gone in since the cards
    -- landed. NULL on an artifact parsed or rebuilt before pot_base was
    -- kept. See db/post._sizing.
    bet_size_r       REAL,
    -- Called last street's bet, then bet this one after its bettor checked.
    -- Turn and river only: there is no street before the flop whose bet
    -- could have been called. The denominator requires the previous bettor to
    -- have acted FIRST this street, so it is narrower than PT3's float and
    -- the rate is not comparable with it. See db/post._float.
    float_t         INTEGER,  float_t_opp     INTEGER,
    -- Folding to somebody else's float bet. PT4 names it for the street
    -- whose bet was floated, one earlier than this column, exactly as the
    -- float itself is named. See db/post._vs_float.
    fold_float_t    INTEGER,  fold_float_t_opp INTEGER,
    -- Barrelling: a continuation bet by the seat that made the last one --
    -- the double barrel on the turn, the triple on the river. Both halves
    -- come from the cbet columns of this street and the previous one, so
    -- there is no new evidence and no new gate; withheld where the previous
    -- street was not read. See db/post._barrel.
    barrel_t         INTEGER,  barrel_t_opp     INTEGER,
    float_r         INTEGER,  float_r_opp     INTEGER,
    -- Folding to somebody else's float bet. PT4 names it for the street
    -- whose bet was floated, one earlier than this column, exactly as the
    -- float itself is named. See db/post._vs_float.
    fold_float_r    INTEGER,  fold_float_r_opp INTEGER,
    -- The triple barrel. See db/post._barrel.
    barrel_r         INTEGER,  barrel_r_opp     INTEGER,
    -- What happens on a street after a street NOBODY bet: the standing
    -- aggressor coming back with the bet it passed up (a DELAYED
    -- continuation bet), and any other seat betting into the pot it
    -- declined (a PROBE). The two partition the seats asked with nobody
    -- having bet, so their denominators sum to the street's openers. Scored
    -- only where the PREVIOUS street was read -- whether it was checked
    -- through is exactly the condition both ask about -- and only where the
    -- aggressor is named. See db/post._after_a_checked_street.
    probe_t         INTEGER,  probe_t_opp     INTEGER,
    dcbet_t         INTEGER,  dcbet_t_opp     INTEGER,
    probe_r         INTEGER,  probe_r_opp     INTEGER,
    dcbet_r         INTEGER,  dcbet_r_opp     INTEGER,
    af_f_agg        INTEGER,  af_f_call       INTEGER,
    af_t_agg        INTEGER,  af_t_call       INTEGER,
    af_r_agg        INTEGER,  af_r_call       INTEGER,
    -- AFq's other two terms per street. See af_p_check above for why the
    -- check column is NULLable and what the NULL means.
    af_f_check      INTEGER,  af_f_fold       INTEGER,
    af_t_check      INTEGER,  af_t_fold       INTEGER,
    af_r_check      INTEGER,  af_r_fold       INTEGER,
    -- Asked with nobody having bet, and betting: the betting LEAD on a
    -- street, which needs no aggressor named and no previous street read.
    -- The 1s were never in doubt -- a bet is its own witness -- and the 0s
    -- are a check, so the opportunity is withheld on a street nobody bet
    -- unless that check was seen. See db/post._bet.
    bet_f           INTEGER,  bet_f_opp       INTEGER,
    bet_t           INTEGER,  bet_t_opp       INTEGER,
    bet_r           INTEGER,  bet_r_opp       INTEGER,
    path_f_read     INTEGER,  path_f_void     INTEGER,
    path_t_read     INTEGER,  path_t_void     INTEGER,
    path_r_read     INTEGER,  path_r_void     INTEGER,

    -- Gate B derived: "in on this street, gone by the next". Labelled as
    -- presence-derived wherever shown -- it cannot tell a fold from a
    -- disconnect or a sit-out.
    fold_flop       INTEGER,  fold_flop_opp   INTEGER,
    fold_turn       INTEGER,  fold_turn_opp   INTEGER,
    fold_river      INTEGER,  fold_river_opp  INTEGER,

    wtsd            INTEGER,  wtsd_opp        INTEGER,

    -- Seen taking each kind of action, per street. A lower bound by
    -- construction: the bet label is unreadable on ~60% of lit seat-frames
    -- and a check leaves no label at all. No aggression ratio is computed
    -- from these -- the under-detection is not uniform across kinds, so a
    -- ratio over them is biased rather than merely noisy.
    cnt_p_bet INTEGER, cnt_p_raise INTEGER, cnt_p_call INTEGER, cnt_p_fold INTEGER, cnt_p_check INTEGER,
    cnt_f_bet INTEGER, cnt_f_raise INTEGER, cnt_f_call INTEGER, cnt_f_fold INTEGER, cnt_f_check INTEGER,
    cnt_t_bet INTEGER, cnt_t_raise INTEGER, cnt_t_call INTEGER, cnt_t_fold INTEGER, cnt_t_check INTEGER,
    cnt_r_bet INTEGER, cnt_r_raise INTEGER, cnt_r_call INTEGER, cnt_r_fold INTEGER, cnt_r_check INTEGER,

    -- Gate C, from the stacks at the next hand's deal: the change in this
    -- seat's opening stack between this hand and the next one at the table
    -- IS the amount won, net and blinds included (railbird/pots.py). NULL
    -- unless every dealt seat's net paired across the boundary and the nets
    -- conserved against the pot caption, since a summed check cannot say
    -- which read is wrong. won_hand is the SIGN of that net, and a rise must
    -- clear a one-big-blind blind-phase margin, so a pot smaller than the
    -- margin is refused for the whole hand rather than scored as a loss.
    won_hand        INTEGER,  won_hand_opp    INTEGER,
    -- The same flag against PT3's narrower denominators: of the showdowns
    -- seen, and of the flops seen. NULL where that presence was not
    -- observed, never 0.
    won_sd          INTEGER,  won_sd_opp      INTEGER,
    won_wsf         INTEGER,  won_wsf_opp     INTEGER,
    amount_won      REAL,
    -- Still NULL. The blind this seat posted needs its position, so it is
    -- available on strictly fewer hands than amount_won; the rake is not
    -- rendered anywhere on the felt.
    amount_blind    REAL,
    rake            REAL,

    PRIMARY KEY (hand_id, seat)
);
CREATE INDEX IF NOT EXISTS ix_hps_player ON hand_player_stats(player_id);

-- One row per HAND: pot shape. The only statistics in this system that need
-- no player named, so they are the only ones available with the registry
-- seam switched off (CLAUDE.md scope note) and the widest-coverage numbers
-- the parser produces. See railbird/db/potshape.py.
--
-- Two tiers, and the difference is coverage rather than quality:
--   * the board/presence columns are gated on nothing and are filled for
--     every hand;
--   * `shape`, `raises` and `n_limpers` come off the preflop commitment
--     ladder and so need the stacks to have reconciled with the pot caption
--     AND the button to have been corroborated -- the ladder is counted in
--     TOTAL commitments, and a total needs the blinds located. A hand that
--     fails either gate carries `unshaped_reason` instead of a shape, so the
--     share each gate costs is reportable rather than silent.
CREATE TABLE IF NOT EXISTS hand_shape (
    hand_id         TEXT PRIMARY KEY REFERENCES hands(hand_id) ON DELETE CASCADE,
    n_dealt         INTEGER,
    n_board         INTEGER,
    -- From the board alone, so certain: 0 means the street never came down.
    reached_flop    INTEGER,
    reached_turn    INTEGER,
    reached_river   INTEGER,
    -- River out AND two seats still holding cards. NULL once the river is out
    -- and a dealt seat's plate was never judged.
    reached_showdown INTEGER,
    -- Seats still in when the street came down. NULL if any dealt seat's
    -- plate was unjudged: a count missing a seat is wrong, not smaller.
    n_flop          INTEGER,
    n_showdown      INTEGER,
    -- walk|limped|single_raised|three_bet|four_bet_plus, or NULL with a reason.
    shape           TEXT,
    raises          INTEGER,   -- voluntary rungs above one big blind
    n_limpers       INTEGER,   -- non-blind seats in for exactly one big blind
    unshaped_reason TEXT,      -- NULL when shape is filled; see potshape.py
    -- The largest "Total Pot" caption read in the hand, in big blinds. One
    -- OCR read of one pill, not a reconciled figure.
    pot_bb          REAL
);
CREATE INDEX IF NOT EXISTS ix_shape_shape ON hand_shape(shape);
