# Statistics: definitions, math, and what railbird can actually compute

Status: **specification only. Nothing here is implemented.**

This is the reference for the v2 stat battery. It pins down the arithmetic so
that when the data arrives the formulas are not re-argued, and — more usefully
right now — it says which stats are blocked on what, because most of them are
blocked on different things and several are blocked on something that is not
on the roadmap at all.

The definitions follow PokerTracker 3's Statistical Reference Guide, because
that is the de facto standard and a stat that disagrees with PT4 is a stat
nobody can sanity-check against anything. Where this document departs from
PT3 it says so and why.

---

## 1. Three gates, not one

It is tempting to read "v2 — opponent search and stats" as one piece of work.
It is three, with different costs and different owners.

**Gate A — action sequence.** Who acted, in what order, with what kind of
action. This is what nearly every PT3 stat is a function of, and `actions.py`
already reconstructs it. **Measured, it is far less blocked on sampling than
this document first claimed**, because the evidence it reads is persistent
state rather than transient events: a seat's committed chips sit on the felt
for the whole street, so a rise between any two samples is direct evidence of
an action and gives its size. Three separate sub-problems, measured on two
real recordings:

| Sub-problem | Measurement | Blocked on |
|---|---|---|
| what happened, for how much | 1 fps recovers **93.9%** of the actions 8 fps sees (46 of 49) | nothing — works now |
| order | 38.4% of actions share an interval at 1 fps, but **97%** of those (31 of 32) have one legal clockwise order | inference, not fps |
| checks | elimination finds **44** against 26 pills, **1.7×**, and needs only that the street was seen | inference, not fps |

The real limiter is neither: **the chip label is unreadable on ~60% of lit
seat-frames** (commitment read on 40.0% and 43.3% of lit seat-frames on the
two recordings). Of 13 independent pill events at 8 fps, 9 could not be
adjudicated at all because the commitment was unreadable. So Gate A's binding
constraint is OCR of the bet label, not sampling rate. Burst sampling buys the
3% of order that a re-opened orbit makes genuinely ambiguous, and check-raise,
which elimination cannot see because the raiser's commitment is non-zero.

Caveat on sample size: only 4 of those 13 pill events were adjudicable, so the
outright-miss rate of persistent state is **not** established by this and
should be measured on a larger span before anything is built on it.

**Correction (2026-12-07): "not sampling rate" was wrong, by a path this
section does not consider.** Everything above is about whether a higher rate
lets you *read more actions*, and on that it holds — going 2 fps to 8 fps found
7% more preflop actions, which is nothing. But Gate A went from **1 hand to 33**
on the same two recordings, and the actions were not why.

Two other things moved. Order ambiguity went 32 → 0, because at 8 fps each
action lands in a frame of its own. And hand *boundaries* changed: 2 fps cut
that footage into 178 hands where 8 fps found 112, inventing 66 that are not
there. `positions()` refuses any hand whose neighbours say the button failed to
advance one occupied seat, and those spurious hands sit between the real ones
and break the chain — so the audit flagged **68 of 72** clean hands at 2 fps
against 24 of 68 at 8. The button itself read fine at both rates; it is found
on 100% of clean hands either way.

So the rate was gating Gate A through segmentation, not through detection.
There is no cheap middle — 4 fps is indistinguishable from 2 (Gate A still 1,
73 of 76 hands still flagged) and the whole gain arrives between 4 and 8.
`INGEST_FPS` is now 8.0; see `video.py` for the table.

The original claim survives in narrowed form: **OCR of the bet label is still
the binding constraint on how much of a hand gets read**, and raising the rate
did not help it at all. Roughly half the seats dealt into a hand are still
never witnessed acting at 8 fps.

**Gate B — per-street presence.** Who still held cards when the flop came
down, when the turn came, at the end. This is NOT the same as Gate A and is
much cheaper, because it does not require ordering. A frame where the board
shows three cards tells you who was still in on the flop without telling you
who bet first. railbird already samples those frames and already reads
`has_cards` per seat per frame; it simply collapses them to one end-of-hand
value and throws the rest away.

Gate B is the sleeper. It unlocks `Saw Flop/Turn/River`, `WTSD`, `Fold
[Flop/Turn/River]`, and every denominator built on "saw the flop" — which is
a large fraction of the battery — and it needs a schema addition plus a few
lines in `tracker.py`, not a new CV capability. Concretely: `tracker.py:403`
already gathers every per-frame `has_cards` read for a seat into `lit`, then
keeps `lit[-1]` and discards the rest. Each of those reads has a board length
beside it, so "still held cards when the board showed 3" is already in hand
and is being thrown away one line before it could be recorded.

**Gate C — money.** Pot awards attributed to a player. railbird has no such
field and no detector for one. `hands.pot` is the pot SIZE read off the felt,
not who won it. Everything in the `$`/`BB`/`Won` family needs chip-stack
deltas across the hand boundary or an explicit showdown-winner detector, and
neither exists. Gate C is not currently on the roadmap and should be costed
before anything promises `$/100`.

| Gate | Needs | Status | Unlocks (count below) |
|---|---|---|---|
| A | action order + kind | mostly **inference work now**; bet-label OCR is the real limiter | ~75 stats |
| B | per-street seat presence | schema + tracker change | ~12 stats, many denominators |
| C | pot attribution per player | **does not exist** | ~10 stats |

Nothing is computable today beyond hand counts, position, hole cards and
stakes. That is not a reason to delay the schema: the flag model below is
what makes the rest cheap once the gates open.

---

## 2. The flag model, and why to copy it

PT3 does not compute stats from hand histories at query time. It computes,
once per hand per player at import, a wide row of booleans and small counts —
`flg_p_3bet`, `flg_p_3bet_opp`, `cnt_p_raise` — and every statistic is then a
pure aggregate over that row:

```
3Bet Preflop = sum(flg_p_3bet) / sum(flg_p_3bet_opp) * 100
```

Two properties make this the right shape here as well.

**Opportunity flags are the whole trick.** Every rate is `did / could have`,
and `could have` is the part that is easy to get subtly wrong and impossible
to reconstruct later from a summary. Computing both at the same moment, from
the same hand, in the same pass, is what keeps numerator and denominator
honest.

**It survives re-parsing.** railbird re-parses constantly; the whole layer-1
design exists for that. If stats are flags on a derived table, a re-parse
rebuilds them with no migration and the stats move with the CV. If stats are
SQL over raw actions, every CV change silently changes every number with no
way to see which.

### Proposed table

Derived, disposable, rebuilt from JSONL like everything in layer 2. One row
per player per hand.

```sql
CREATE TABLE hand_player_stats (
    hand_id      TEXT NOT NULL REFERENCES hands(hand_id) ON DELETE CASCADE,
    seat         INTEGER NOT NULL,
    player_id    TEXT REFERENCES players(player_id),

    -- context
    position     INTEGER,      -- seats off the button; see section 4
    n_dealt      INTEGER,      -- players dealt into THIS hand

    -- gate B: presence. NULL = could not be observed, never 0.
    saw_flop     INTEGER,
    saw_turn     INTEGER,
    saw_river    INTEGER,
    saw_showdown INTEGER,

    -- gate A: action flags, one pair per stat. NULL = unobserved.
    vpip         INTEGER,  vpip_opp         INTEGER,
    pfr          INTEGER,  pfr_opp          INTEGER,
    p_3bet       INTEGER,  p_3bet_opp       INTEGER,
    f_3bet       INTEGER,  f_3bet_opp       INTEGER,
    -- ... one pair per stat in section 5 ...

    -- gate A: counts, for the aggression ratios
    cnt_bet      INTEGER,  cnt_raise  INTEGER,
    cnt_call     INTEGER,  cnt_fold   INTEGER,
    cnt_check    INTEGER,

    -- gate C
    amount_won   REAL,         -- NULL until pot attribution exists
    amount_blind REAL,
    rake         REAL,

    PRIMARY KEY (hand_id, seat)
);
```

**`NULL` is a third value and must stay one.** PT3 has no notion of an
unobservable hand because a text hand history is complete by construction.
railbird's are not: occlusion means a flag can be genuinely unknown, and
coercing that to 0 is the exact bias CLAUDE.md warns about — it would count an
unobserved 3-bet opportunity as "had the chance and declined", which is a
different claim. Every aggregate must therefore filter `IS NOT NULL` on both
numerator and denominator and report how many rows it dropped.

---

## 3. Denominator rules

Three filters stack, and every published number must state all three.

1. **Validity.** Default to `hands.validity = 'ok'`. Flagged hands are kept
   and excluded, never dropped — occlusion clusters by table and seat, so an
   unstated exclusion biases precisely the per-position stats this is for.
2. **Observability.** `WHERE flag IS NOT NULL AND opp_flag IS NOT NULL`, per
   stat. A hand can be clean overall and still have an unreadable flop.
3. **Field confidence.** Per field, per stat — not per hand. Measured on the
   real corpus: requiring *every* field in a hand to clear 0.8 leaves **5 of
   24** clean hands (21%). That is the cost of a per-hand gate, and most of it
   is paid for nothing — a weak name read on an unrelated seat says nothing
   about whether this player was dealt in, and a weak stack read says nothing
   about whether they called. Gate on the fields the stat actually reads.

Every stat therefore returns a triple, not a number:

```
value, denominator, excluded_by_reason
3Bet Preflop: 7.1%  (n = 142 opportunities; 23 hands flagged, 9 unobserved)
```

---

## 4. Position

PT3 numbers position as seats off the button, with the blinds pinned so they
compare across table sizes:

| Position | Number |
|---|---|
| Button | 0 |
| Cutoff | 1 |
| Hijack | 2 |
| … | 3–7 |
| Big blind | 8 |
| Small blind | 9 |

railbird has `hands.button_seat` and each seat's number, so position is
`(seat - button_seat) mod max_seats` counted backwards, then the two blinds
overridden to 8 and 9. Two cautions:

- It needs `button_seat`, whose documented failure mode is a single-frame
  excursion to a neighbouring seat (see the note at `tracker.py:45`). A wrong
  button shifts *every* position in that hand by one, so a position-split stat
  inherits the button error rate directly. **That rate has not been measured**
  — measure it before publishing any stat split by position, because an
  unmeasured systematic shift is worse here than noise: it moves hands between
  position buckets rather than blurring them.
- It needs `n_dealt`, not `max_seats`. At a 9-max table with three sitting
  out, the cutoff is not seat `button-1`. Use seats with `dealt_in = 1`.

---

## 5. The catalogue

Notation: `/` is a rate, always `× 100` for a percentage. `opp` is the
opportunity flag. Gate column says what blocks it.

### 5.1 Preflop — the core four

| Stat | Formula | Gate |
|---|---|---|
| **VPIP** | `vpip / hands` | A |
| **PFR** | `pfr / hands` | A |
| **3Bet P** | `p_3bet / p_3bet_opp` | A |
| **Fold to PF 3Bet** | `fold_p_3bet / faced_p_3bet` | A |

- **VPIP**: voluntarily put money in preflop. Blinds and antes do **not**
  count; a big blind who checks has VPIP 0 for that hand. Denominator is
  *all* hands dealt, not opportunities.
- **PFR**: any preflop raise. Denominator is all hands dealt.
- **3-bet**: a raise of a raise. Opportunity = faced exactly one raise and
  could act. Counts all 3-bets regardless of who opened.
- **4-bet** and above collapse into one flag: PT3 counts 4-bets, 5-bets and
  higher together, once per street. If a player raises a 4-bet then folds to
  a 6-bet, `Fold to 4Bet` is 100%.

### 5.2 Preflop — positional and steal

| Stat | Formula | Gate |
|---|---|---|
| **RFI** | `rfi / rfi_opp` | A |
| **CCPF** (cold call) | `ccpf / ccpf_opp` | A |
| **LWPC** | `limp_prev / (limp_prev + raise_prev + fold_prev)` | A |
| **Att To Steal** | `steal / steal_opp` | A |
| **Fold SB to Steal** | `sb_fold_steal / sb_steal_def_opp` | A |
| **Fold BB to Steal** | `bb_fold_steal / bb_steal_def_opp` | A |
| **Fold BB to SB Steal** | `bb_fold_sb_steal / bb_faced_sb_steal` | A |
| **Steal Success** | `steal_won_immediately / steal` | A |
| **VP$IP SB** | `vpip_sb / hands_as_sb` | A |

Definitions that are easy to get wrong:

- **Steal raise** = an *open* raise (folded to them) from cutoff, button or
  small blind. Not any raise from those seats.
- **Steal defence** = in the SB or BB facing a steal raise **with nobody
  else having called or raised**. If the button opens and the SB calls, the
  BB is *not* in a steal-defence spot. This conditional denominator is the
  single most commonly mis-implemented item in the battery.
- **Cold call** = calling a preflop raise with no money already in the pot.
  A blind can never cold call, by definition.
- **RFI opportunity** = the pot is unopened and it is their turn. A player
  who never gets a folded-to-them spot has denominator 0, not 0%.

### 5.3 Postflop — continuation betting

| Stat | Formula | Gate |
|---|---|---|
| **CBet Flop** | `f_cbet / f_cbet_opp` | A |
| **CBet Turn/River** | `t_cbet / t_cbet_opp` | A |
| **Fold to F CBet** | `fold_f_cbet / (call + fold + raise vs f cbet)` | A |
| **Call F CBet** | `call_f_cbet / faced_f_cbet` | A |
| **Raise F CBet** | `raise_f_cbet / faced_f_cbet` | A |

- **Continuation bet** = opening the betting on a street having made the last
  bet or raise on the previous one. It is *chained*: you can only CBet the
  turn if you CBet the flop, and the river if you CBet the turn. The
  opportunity flags must enforce that chain or turn CBet% is meaningless.
- Note PT3's `Fold to CBet` denominator is `call + fold + raise`, i.e. the
  times they *acted* facing it — not every time a CBet occurred.

### 5.4 Postflop — donk, float, check-raise

| Stat | Formula | Gate |
|---|---|---|
| **Donk [T/R]** | `donk / donk_opp` | A |
| **Float [T/R]** | `float / float_opp` | A |
| **Check Raise [F/T/R]** | `xr / (xr + x_fold + x_call)` | A |
| **Check Raise Total** | same, summed over streets | A |

- **Donk bet** = betting out before the previous street's aggressor has a
  chance to act. Requires knowing who the aggressor was — strictly Gate A.
- **Float bet** = calling behind on one street, then betting when checked to
  on the next.
- **Check-raise** denominator is the three check-then-X outcomes, not all
  hands where they checked — a check that nobody bets behind is not an
  opportunity.

### 5.5 Postflop — generic bet/call/fold/raise

| Stat | Formula | Gate |
|---|---|---|
| **Bet [F/T/R]** | `bet / (bet + check)` | A |
| **Call [F/T/R] Bet** | `call_bet / faced_bet` | A |
| **Fold to [F/T/R] Bet** | `fold_bet / faced_bet` | A |
| **Raise [F/T/R] Bet** | `raise_bet / faced_bet` | A |
| **Fold to [F/T/R] Raise** | `fold_raise / faced_raise` | A |
| **Raise [F/T/R] Total** | `raises / (folds + calls + raises)` | A |

`Fold to Raise` counts **one opportunity per street** however many raises
were faced: 3-bet then fold to a 4-bet scores 100%.

### 5.6 Aggression

| Stat | Formula | Gate |
|---|---|---|
| **AF** (street or total) | `(bets + raises) / calls` | A |
| **AFq** (street or total) | `(bets + raises) / (bets + raises + calls + folds)` | A |

Two things the formula hides:

- **AF has no upper bound and divides by zero.** A player who never calls has
  AF = ∞. Store numerator and denominator separately and render `—` or `∞`
  rather than computing a float. This is why AFq is the better default: it is
  bounded 0–100 and degrades gracefully.
- **AF excludes folds, AFq includes them.** They are not rescalings of each
  other and rank players differently.
- "Total" means **post-flop only** in PT3. Preflop AF is separate.

### 5.7 Showdown — Gate B, and the cheap win

| Stat | Formula | Gate |
|---|---|---|
| **Saw Flop %** | `saw_flop / hands` | **B** |
| **Saw [Flop/Turn/River]** | count | **B** |
| **Fold [F/T/R]** | `folded_on_street / saw_street` | B + A |
| **WTSD** | `saw_showdown / saw_flop` | **B** |
| **W$SD** | `won_at_showdown / saw_showdown` | B + **C** |
| **W$WSF** | `won_after_flop / saw_flop` | B + **C** |
| **Win %** | `hands_won / hands` | **C** |

`WTSD` and `Saw Flop %` need only presence, not ordering. They are the two
most informative stats available before v1.5 and should be built first.

`Fold [F/T/R]` is listed as B+A because "folded on the turn" needs the street
the fold happened on; presence alone gives "was in on the turn, not on the
river", which is nearly the same thing and may be an acceptable Gate-B
approximation — but it must be labelled as derived-from-presence, because it
cannot distinguish a fold from a disconnect or a sit-out.

### 5.8 Money — Gate C, all of it

| Stat | Formula | Gate |
|---|---|---|
| **Amount Won** | `sum(amount_won)` | C |
| **$/Hand** | `amount_won / hands` | C |
| **$/100** | `amount_won / (hands / 100)` | C |
| **bb/100** | `bb_won / (hands / 100)` | C |
| **Without Blind** | `amount_won + amount_blind` | C |
| **Rake**, **MGR** | see PT3 | C |

**Units: big blinds, everywhere.** `bb/100` here is big *blinds* per 100
hands, and that is the only rate unit this project uses. Stacks are already
read in big blinds — the "BB" suffix on the plate is the read anchor — so
nothing needs converting. Big Bets, the fixed-limit unit some trackers quote,
are not used and no stat is named for them.

### 5.9 Dimensions, not statistics

`Player`, `Position`, `HoleCards`, `Final Hand`, `Limit`, `Blinds`, `Site`,
`Hands`, `Times` are report *groupings* — they split a report into rows
rather than computing anything. In railbird they are columns on
`hand_player_stats` or joins to `table_sessions`. `Site` is constant
(GGPoker). `Final Hand` needs hand evaluation against the full board, which
is a pure function of cards already parsed and is cheap — but only meaningful
for hands where hole cards were visible, i.e. hero and showdowns.

---

## 6. Sample size: the part that decides whether any of this is useful

Every stat above is a sample proportion. The 95% confidence interval for a
proportion `p` over `n` opportunities is approximately

```
p ± 1.96 × sqrt( p(1 - p) / n )
```

Rearranged for the `n` needed to reach a half-width `w`:

```
n = 1.96² × p(1 - p) / w²
```

| Stat | Typical p | Want ± | Opportunities needed | ≈ hands needed |
|---|---|---|---|---|
| VPIP | 0.25 | 3% | 800 | **800** |
| PFR | 0.18 | 3% | 630 | **630** |
| 3Bet P | 0.07 | 2% | 625 | **~2,200** |
| WTSD | 0.28 | 4% | 484 | **~1,900** |
| CBet Flop | 0.60 | 5% | 369 | **~1,800** |

The right-hand column is the one that matters: 3-bet opportunities arise in
roughly 25–30% of hands and flops in roughly 25%, so a stat with a
conditional denominator needs several times more hands than its opportunity
count suggests.

**The corpus today is 166 hands.** The most forgiving stat in the battery
needs five times that, and the interesting ones need an order of magnitude
more. Two consequences for implementation:

1. **Never show a bare percentage.** Show `n` beside every number, and grey
   or suppress stats below a per-stat minimum. A 3-bet% computed from 11
   opportunities is noise rendered as precision, and it is worse than showing
   nothing because it looks like knowledge.
2. **Prioritise by how fast a stat converges.** VPIP and PFR are usable after
   a few sessions. The steal-defence and float family will not be usable
   against a specific opponent for a very long time, and may never be — which
   is an argument for pooling by player *type* rather than by player, and a
   reason not to build the long tail of the battery first.

---

## 7. Where this departs from PT3

| Item | PT3 | railbird | Why |
|---|---|---|---|
| Rate unit | Big Bets | big blinds only | stacks are already read in bb |
| Unobserved flags | cannot occur | `NULL`, third state | CV can fail to see a street |
| Denominators | implicit | returned with every value | occlusion is not random |
| Small samples | shown regardless | suppressed below a minimum | corpus is 10²–10³, not 10⁶ |
| Site | a dimension | constant | one site |

---

## 8. Build order

1. **Gate B presence flags.** Schema + `tracker.py` keeping per-street
   `has_cards` instead of collapsing it. Unlocks `Saw Flop %` and `WTSD`,
   the two best stats available without action order, and the denominators
   most of section 5.3–5.5 will need later.
2. **`hand_player_stats` table and the loader that fills it**, with position
   and `n_dealt`. Empty action flags at first; the shape is what matters.
3. **Sample-size gating and denominator reporting in the UI**, before any
   action stat exists. If this is retrofitted it will not get done.
4. **Gate A by inference, before v1.5**: the clockwise-order rule and checks
   by elimination, both of which are rules over data already captured. Then
   section 5.1 — VPIP, PFR, 3Bet, Fold to 3Bet converge fastest and are what a
   player actually reads. Improving the bet-label read gates all of it and
   should be measured first. v1.5 burst sampling is then needed only for
   check-raise and for the ~3% of order a re-opened orbit makes ambiguous.
5. **Gate C** only if pot attribution is costed and built. Until then, no
   stat in section 5.8 should appear in the UI, even greyed out.

---

## 9. What is actually blocking preflop, ranked by measurement (2026-12-07)

Items 1–4 of the build order are done. This section replaces guessing about
what is next with a count of why the pipeline refuses to record what it has.

Both rules that can supply an unwitnessed preflop action have explicit refusal
branches, and `actions.py` already emits the reason as a gap on every one. Read
back over 68 clean hands from two recordings at 8 fps, counted per HAND so one
poisoned amount reporting itself on forty frames counts once:

| Refusal | Hands | of 68 |
|---|---|---|
| commitment rejected: puts more on the felt than the pot showed | 51 | 75% |
| two witnesses disagree on one amount (chips say X, stack says Y) | 46 | 68% |
| calls refused: pot cannot cover them, so an amount is wrong | 30 | 44% |
| chips committed after folding | 21 | 31% |
| commitment rejected: more than the pot ever showed | 15 | 22% |
| seat read live again after folding | 12 | 18% |
| blind contradicted by the chips: button or ring wrong | 7 | 10% |
| commitment rejected: more than the seat had behind | 7 | 10% |

**The top three are one problem wearing three hats, and it is not action
detection — it is amount accuracy.** A wrong BB figure is rejected by a pot
ceiling, which leaves `to_match` understated, which makes `_eliminate_calls`
refuse the calls the rules would otherwise supply. 67 seats across these 68
hands are still holding cards with no preflop action recorded, and this is the
chain that keeps them silent.

So the next thing to build is **not** a better badge reader and **not** a higher
sampling rate. Both have now been measured and neither moves this: raising the
rate 2 → 8 fps changed preflop action count by 7%, and the colour veto changed
it by one action (see `seats.match_action`).

### The specific lead worth chasing first

The overshoot is **not** OCR noise. A misread digit turns 7.1 into 67.1 — a 9×
error. Measured over the 51 vetoed hands the overshoot is small and systematic:

    overshoot:  median 2.30 BB,  ratio to pot 1.15x,  minimum 1.02x
    dead money: median 1.80 BB
    overshoot / dead money: median 1.33

and it splits in two: 18 of 51 hands overshoot by **less than the hand's own
dead money**, where the accounting itself is the likelier culprit, and 19
overshoot by more than 4 BB, which are real misreads. Two different problems in
one bucket, and only the second needs better pixels.

**Four hypotheses were tested and all four are refuted.** Written down so they
are not re-run:

| Hypothesis | Verdict |
|---|---|
| the antes are counted twice | **no** — overshoot/dead is 1.33, not 1.00 |
| hands ending preflop, bets never swept | **no** — 64% there vs 81% on flop hands |
| a hand's last street, same sweep reason | **no** — 704 last-street vs 722 earlier |
| a few gross misreads carrying it | **no** — 18 of 51 under the dead money, 19 over 4 BB |

The first of those needed the caption's actual contents, which are now
measured. Taking each hand's earliest caption: **46 of 61 land on
`dealt × ante + sb + bb`** within one ante, 2 on the antes alone, 1 on the
blinds alone. So posted blinds are in the caption from the deal, while
voluntary bets stay in front of the player until the street is swept. `dead` is
the antes only and the blinds live in `committed`, so the two sides of the check
measure the same money and nothing is doubled.

**So the accounting is sound and the amounts are genuinely wrong.** The veto is
working; the fault is upstream, in reading the bet label and the stack. That is
the same conclusion the top of this section reaches from the other direction,
and it means the way to recover these hands is better amounts — not a looser
`POT_SLACK`.

Worth noting while in here: `actions.py` still asserts in two places that the
Total Pot caption "counts every live bet". That is backwards and is contradicted
by `frame.py` and `commitments.py`, which record the measurement — the caption
EXCLUDES chips still in front of players until the street is swept. The code
mostly does the right thing anyway, because it asks the caption at a street
close where the sweep has happened; but the final close (`closed=True`) fires at
the last frame, where no sweep has occurred, so `room` there is understated by
the live bets. That affects the river far more than preflop.

### Also measured, not yet built

- **Hand boundaries double-fire and shear the front off a hand.** This
  replaces the "button fitting" item that stood here, which was wrong; the
  diagnosis is below.
- **Common-horizon survivor count.** `_still_in` uses each seat's own last
  judgeable frame, which inflates survivors; 21 of 72 hands reclassify under a
  common horizon.
- **Opener attribution looks usable, the 3bettor does not.** Where both
  channels agree how many raises there were, the opener is named correctly 11
  times in 13 and the 3bettor 2 times in 4. More footage, not more code.


---

## 10. The 24 audit-flagged hands are a boundary bug, not a button bug

Written up because three plausible explanations were tested and refuted before
the right one, and because a repair that scored well turned out to be wrong.

The audit refuses to position 24 of 68 clean hands at 8 fps. **19 of those 24
are a pair of records sharing one button**, which the rules forbid: the button
advances one occupied seat per hand and never stands still. Reading the actual
sequences, every such pair looks like this:

    FLAG btn=1 vote=0.77 n= 13 partial dur= 2.1s board=0   <- a sliver
    FLAG btn=1 vote=1.00 n=488 ok      dur=60.9s board=5   <- the real hand

A 2-5 second record with no board immediately before a full hand with the same
button. The deal detector fires twice and shears the front off a hand, and the
audit then flags **both** members, which is why the flags arrive in pairs and
why the count is roughly double the number of faults.

### What was refuted on the way

1. **"They are fragments"** — tested by duration and rejected, wrongly. The
   flagged hands came out at a median 40.1s against 44.4s for unflagged ones.
   That measurement was the mistake: both members of each pair are flagged, so
   averaging a 2s sliver with a 60s hand hid the bimodality it was looking for.
   Separate the pair and the shape is obvious.
2. **"Two tables share one session identity"** — plausible here, since cropped
   title bars leave some tables unidentifiable. Refuted: all 68 hands are at
   identified tables and the flags spread across all eight in proportion to
   hand count.
3. **"The button reads behind them are weak"** — refuted decisively. The
   flagged hands' disc votes are *stronger* than average: median share 0.99
   over a median 466 voting frames.

### The repair that scored well and was wrong

A shortest-path fit of one advancing button over each whole session, with
disagreeing reads paying a cost, moved every number the right way: audit flags
24 → 6, positioned hands 44 → 62, Gate A 33 → 41.

It was still wrong. Checked against the per-frame disc votes it was overruling,
**10 of its 15 changes contradicted a unanimous read** — median 466 frames, all
agreeing on the seat it discarded. It was not repairing misread buttons; it was
moving real hands' buttons to make room for the slivers. The lesson is cheap to
state and was expensive to learn: every visible metric improving is not
evidence, and here the independent witness was one query away.

### The fix, and where it went

Shipped in `hand_boundaries`, as section 10 said it should be: it stops the
second fire rather than stitching the output back together afterwards.

The rule is that **one run of empty felt holds at most one deal, so it holds at
most one boundary**. The sweep and the deal are two detections of the same hand
start; no poker is played between them, so a hand that began at the sweep
cannot begin again at the deal, and the later boundary collapses into the
earlier one. `MERGE_S` could not express it — the gap measures 2.1s against a
2.0s window, so it very nearly worked, which is worse than not working.

Three guards, each a rule rather than a threshold, and together they are what
stops the chaining that kept the rejoin-afterwards version out of the tree:

- the earlier boundary must not itself be a deal — a deal starts a hand
  outright, a sweep is only the preface to the next one;
- the later boundary must BE a deal — a button move inside the same empty felt
  is a new hand by the one rule the game gives exactly;
- no second deal may lie between them.

Those matter because an orbit of preflop-only hands sits inside ONE run of
empty felt — a hand that never sees a flop never puts a card on the felt — so
the board cannot separate them and the deals must.

A fourth guard was written and then removed: refusing the collapse if the
BUTTON moved anywhere across the span. It sounds right and it is wrong, and it
made the repair fire only where the disc stayed dark right through the deal.
The disc advances for the hand being dealt, so reading its move at the deal is
the button and the cards agreeing about one hand start, not two of them. On a
five-hand synthetic span with the move read on time, every sliver survived.

### The flag it moved to, and the fix for that

Merging the sweep into the hand exposed a second fault, and this one demotes.
A record now begins at the sweep, where the disc has not moved yet, so its
opening frames legitimately read the PREVIOUS hand's button — and `_validity`
counts settled buttons over the whole record, so "the button settles in two
places" fired on hands holding exactly one. That is a RECORD fault, one of the
two that take a hand below `ok`, so the repair was trading POSITION flags for
something worse.

Settled buttons are now counted from the hand's own DEAL. The rule it guards is
not blunted: a record that really holds two hands holds two deals, so the count
starts at the first of them and still sees both buttons.

### Measured, on a synthetic span only

Five nine-handed hands, each with a 2.5s dealing gap, at 8 fps. Synthetic, so
it demonstrates the mechanism and is NOT evidence about the corpus:

                              before   after
    hand records                  10       6
    ok                       4 (40%)  4 (67%)
    records with no action     5          1
    button audit refuses      8 of 10  0 of 6
    hands positioned               1       5

The one remaining actionless record is the span's own truncated start, not a
double fire.

`test_the_sweep_and_the_deal_are_one_boundary_not_two` is the signature above,
written at 8 fps because at 1 fps the merge window swallows the gap and the bug
cannot be reproduced at all.
`test_two_preflop_only_hands_inside_one_empty_run_stay_two_hands` is the guard.

**Not yet measured on footage.** The whole of this section is a count over two
recordings, and nothing here re-counts it: the expected move is the one the
rejoin version scored (audit flags 24 → 6, positioned hands 44 → 62, Gate A
33 → 41), and the lesson at the top of this section is that every visible
metric improving is not evidence. `scripts/flag_census.py` re-runs the tracker
over a frame-state cache and prints the census this change should move — hands
witnessing no action, the faults by what they break, and how many hands get
positioned — so two revisions can be compared on the same frames in seconds
rather than a full parse.

---

## 11. RFI and 3Bet are shipped, and what gates the rest (2026-12-10)

`railbird/db/ladder.py` computes **RFI** and **3Bet Preflop** per player per
hand, off the money channel and the rules of betting order, with no new CV and
no higher sampling rate. Two things made that possible and neither was a
detector:

- **The opportunity halves do not need attribution.** Who faced what preflop
  is a consequence of the betting ORDER, and the order is the rules once the
  button is known (`db/stats.action_order`). That is why a hand with one raise
  can score a 3bet zero for the open's whole audience, the seats that folded
  to it included — the half of the denominator a tracker built on witnessed
  actions loses.
- **The numerator needs attribution, and exactly one rung supplies it.** The
  commitments are each seat's FINAL preflop total, so a rung whose raiser
  moved up off it is simply gone. Only the top rung is sound: nobody matched
  it, so nobody called it, so whoever is on it raised it. The levels are
  rebuilt from TOTAL commitments (`db/stats._ladder`) rather than taken from
  `commitments.raises`, which counts levels in stack falls and so puts a big
  blind that called an open on a rung of its own.

`Fold to PF 3Bet` was built, measured against its own definition, and
deliberately not shipped: a 3bet is attributable only when its rung is
unshared, an unshared rung means nobody matched it, so on every hand it could
be computed from everyone folded and it would read 100%. It is now listed as
blocked for that reason rather than for want of action order.

### 11.1 The representation, not the pixels, is what blocks the rest

`commitments.reconstruct` reads each seat's commitment **per frame** and then
keeps one number — the final total — plus the frame it settled on. Everything
awkward above is a consequence of that collapse, and the per-frame series is
already in hand when it happens. This is the same shape of waste `tracker.py`
had with per-street `has_cards`, one line before it could have been recorded
(section 1, Gate B).

Keeping each seat's **ladder trajectory** — the levels it passed through and
the frame it reached each — rather than its total would:

- name the raiser of every rung by first arrival at that level, instead of
  only the top one, which is what `sole` is a weak proxy for;
- separate a limp that later called from a cold call, which is the one wrong
  answer `_rfi` can give today (an open that got 3bet and called reads as a
  limped pot);
- make a 3bet that was CALLED attributable, which is what voids hands now and
  makes 3Bet% a lower bound;
- and at 8 fps most arrivals land in a frame of their own (section 1), so this
  is mostly witnessed rather than inferred.

That single change is what stands between the current two stats and the whole
preflop battery: 3Bet proper, Fold to 3Bet, 4Bet+, Cold Call, Limp, and the
steal family, all from footage already parsed.

### 11.2 Ranked by stats-per-unit-work

1. **Hand- and session-level pot shape.** Limped / single-raised / 3bet pot
   share, pot size distribution, flop-seen and showdown rates, hands per
   orbit. `commitments.raises` is a count, not an attribution, so none of this
   needs a named raiser or even a button. Nothing of the sort exists today and
   it is the cheapest honest page in the project.
2. **Commitment trajectory instead of final totals** (11.1). The largest
   single unlock, and no new CV.
3. **Stop the boundary double-fire** (section 10). 24 of 68 clean hands get no
   position, and `ladder.py` refuses those hands too — every positional and
   ladder stat is running on roughly two thirds of the sample it should have.
   Already diagnosed down to the signature to hunt.
4. **Pot attribution from stack deltas across the hand boundary** (Gate C).
   SHIPPED 2026-12-10 -- see section 15.
   Stacks are read per seat per frame and consecutive hands at a table are
   already paired, so the seat whose stack rises at the boundary is the
   winner. This is the whole money family — Win %, W$SD, W$WSF, bb/100 —
   which section 5.8 calls uncosted and which does not in fact need a
   showdown-winner detector.
5. **Run the commitment channel on the postflop streets.** It is preflop-only
   (`commitments.preflop_span`) for no reason but scope: board length gives
   the street boundaries. Per-street money gives the previous street's
   aggressor, which is what the ~40 stats blocked on AGGRESSOR and ORDER are
   waiting for, and bets and calls from money rather than from a badge that
   is unreadable 60% of the time.
6. **Key the battery on the hero as well as on a player_id.**
   SHIPPED 2026-12-10 -- see section 19. It was reachable only at
   `/api/opponents/{player_id}`, so hero stats existed only when identity
   resolution had resolved the hero's own name plate, and they moved when that
   read drifted. `hands.hero_seat` needs no registry at all.

### 11.3 Where accuracy work buys the most statistics

`commitments.trusted` is the gate on every money-derived stat, including both
new ones, and section 9 counts why it refuses: **51 of 68 clean hands put more
on the felt than the pot showed.** Raising the share of hands that reconcile
lifts items 2, 4 and 5 above simultaneously, which makes it the accuracy work
with the best stats return. The two leads already written down:

- the final street close (`closed=True`) asks the pot caption for room at the
  last frame, where no sweep has happened, so `room` is understated by every
  live bet (section 9, last note);
- 18 of those 51 hands overshoot by LESS than the hand's own dead money, which
  points at the accounting rather than at the pixels.

---

## 12. Table chrome in the name reads: what still gets in (2026-12-10)

An audit of the name path, not a measurement — there is no footage in this
session's container, so every rate below is one the repo already recorded.
Ranked by how much of the identity error each can account for.

**1. The pill over the plate, when its word did not read.** The name band runs
1.75 to 0.10 stack-heights above the stack line and the badge band runs 4.2 to
1.2, so they OVERLAP: a pill sits in the top third of the name crop. The pill's
own text is light and desaturated, so the opponent name mask (V ≥ 90, S ≤ 40)
keeps it, and `_name_ink` takes every row with ink between the located
columns — so OCR gets badge and name together. `tracker` already drops those
frames from the name vote, but it asked `action is None`, which is whether the
pill was LEGIBLE rather than whether it was there. The fuzzy matcher reads a
word off 60.7% of badge reads, so roughly two in five badge-up frames were
voting. Now widened to the colour channel as well. Expected to move the 65.1%
disagreement rate badge-up reads show against their own seat's modal name;
**not yet measured.**

**2. The border, when a space sits inside it.** `strip_name_border` made one
pass, which stops at the first character outside the set, so `| [Lady1103] |`
came back carrying its brackets. Now stripped to a fixpoint. The set is
unchanged — usernames really do carry punctuation (`Tony @_@`, `DaLang@888&`),
and a blanket strip of non-alphanumerics would corrupt genuine names to tidy up
an artefact.

**3. A trailing token the strip has no grounds to touch.** `\ DuzyAleWariat R`
resolved to `DuzyAleWariat R` and became that player's display name over 26
reads. The leading `\` goes; the trailing ` R` is not in the border set and
cannot be, because it is indistinguishable from a username. The signal that
would settle it is corpus-level rather than per-read: **chrome recurs across
players and a name's own punctuation does not**, so an affix appearing on the
reads of several resolved identities is chrome. That wants the two-video corpus
and the hero's known name as ground truth; it is not buildable from a single
read.

**4. The hero's own plate is the worst seat, and its mask excludes nothing.**
Opponent names are gated on desaturation, which is what trims the flag and the
seat badge; the hero is gated on orange, which is a colour the chrome shares.
`HERO_NAME_W_MAX` sits at 0.80 because 0.50 threw the name itself away at 1x,
and at 0.95 "an opponent's name bled in from the next plate". 143 of 157 hero
names read correctly there, so ~9% are wrong — the highest rate of any seat,
and the hero is the seat every hero-only stat rests on. What would settle it:
per-seat name error against the hero's known name, split by capture scale.

### Measured on footage, and the geometric fix is REFUTED

`scripts/eval_name_chrome.py`, 120 frames each at 1 fps, 45 seats per
recording. A is 1436x1052 (1x), B is 2346x1736 (2x):

                              A (1x)        B (2x)
        reads                   2705          3931
          agrees          2114 78.2%   3616 92.0%
          char damage      553 20.4%    301  7.7%
          truncated         29  1.1%      4  0.1%
        affix in modal      3 of 45       5 of 45

**Do not build the split rule lead 3 points at.** The idea was that chrome sits
past a wider gap than the letters of a name, so the dilated column run in
`seats._name_ink` could cut it off. The gap distributions say otherwise, and
they nest the wrong way round: on clean modal names p99 is 29 px at 1x and
41 px at 2x, while on affix seats it is 24 px and **9 px**. Affix seats have
TIGHTER inter-glyph gaps than clean ones at both scales, so any threshold that
cuts chrome off an affix seat cuts real names apart first. `_name_ink` dilation
is not the lever.

The affix count is also smaller than it looks, and the flag is wrong rather
than the names: "any one-character token" catches `G Stepanyan`, which reads at
100% agreement over 342 reads across three tables and is a real initial. The
honest count is 1-2 of 45, and the test has to be something other than token
length.

What the numbers do say is **78.2% against 92.0%**, which is window scale and
is the third independent measurement pointing there. That is a capture-side
fix — record fewer tables, or at 2x — not a thresholding problem.

### How to measure any of this

`scripts/flag_census.py` prints the census per hand — validity, the faults by
what they break, records that witnessed no action, and how many hands get
positioned — and takes EITHER a `dump_frames.py` cache or a parse's own
`out/<video>.notes.jsonl.gz`. The notes hold one `FrameState` per frame, so
every recording in `out/` is re-measurable without going near 60 GB of video;
`railbird/replay.py` is the reader, and it reports the fields it dropped
rather than defaulting them, because a notes file was written by whatever the
dataclasses looked like that day. `scripts/eval_seats.py` is the per-seat read
evaluation and `scripts/eval_name_chrome.py` the chrome one.


## 13. Three flags that were asking the wrong question (2026-12-10)

None of these is a threshold. Each is a rule that did not say what its own
comment said it said, found by reading `_validity` and `_hand` against the
record they produce rather than by measuring a rate. None is measured on the
corpus — there is no footage in the container — so what follows is the
mechanism and the argument, and the numbers to put beside them come from
`flag_census.py` and a before-and-after parse.

**The opening stack was decided by read one.** `_opening_stack` exists because
taking the first readable stack is wrong, and it still took its base from
`vals[0]`. Given `[91, 100, 100, 100]` the opening run ends at the second read
— 100 differs from the base and the next read confirms it — so the run is the
glitch by itself and the seat opens the hand on 91 BB at confidence 1.0. That
number is the ceiling on what the seat can commit (`stacks` into
`actions.reconstruct`) and the baseline behind `committed_pf`, so a wrong one
is not cosmetic.

Direction decides it, and it is a rule of the game. Chips leave a stack during
a hand and nothing puts them back until it is over, so a settled value ABOVE
the first read cannot be a real change and the first read is the misread. A
settled value BELOW it can be, and usually is — it is the blind leaving the
stack — so there the first read stands. That limit was already pinned by a
test (`[23.2, 21.7, 21.7, 21.7]` keeps 23.2) and still is; the first attempt
at this fix broke it, which is how the asymmetry surfaced.

**The fragment detector was unreachable.** The "plate never read" fault asked
for `dealt_in is True and has_cards is None`. `_hand` cannot produce that pair:
`dealt_in` is True only where `any(lit)`, and a non-empty `lit` is exactly what
makes `_still_in` return a bool rather than None. Verified by driving a session
whose seat 4 is never judged through `build_hands` — the seat comes back
`dealt_in=None, has_cards=None` and no fault mentions it. It now asks what the
prose says: a plate nothing ever judged, in a hand that did not watch the
player decline the deal.

It is tagged OUTCOME, not ACTIONS, so it records without demoting. The claim is
about what became of a player, which is what OUTCOME names; the fragments it
was reaching for are demoted by the no-action rule below; and demoting here
again would mostly hit long, well-read hands with one dark plate. Decided by
the user, 2026-12-10: note the hand, do not demote it.

**Only the badge channel got asked whether anything happened.** "No action of
any kind was observed" read `hand.actions` alone — the badge channel, whose
label is unreadable on roughly 60% of lit seat-frames, which is why
`commitments.py` exists. A record whose badges all fell between samples but
whose money reconciles against a separately-read pot caption has witnessed the
hand, and `db/stats.py` already gates `_pfr` and `committed_pf` on exactly that
`trusted` flag. Demoting those hands put them behind `validity = 'ok'` and
discarded the stats the stack channel was built to supply.

`trusted` alone is NOT the gate, and this is the part worth keeping: a record
that opens on a fresh pot reconciles TRIVIALLY — every commitment is zero and
the caption shows the dead money — which is precisely the sliver this fault is
the detector for (section 10). Gating on `trusted` by itself would have hidden
the records it must keep visible. So the money channel must have seen money
MOVE: `raises > 0`, some seat above one big blind. Below that the channel
cannot tell a blind from a limp, so it witnesses nothing there and the record
stays demoted.

---
---

## 14. Pot shape is shipped, and it needs a button after all (2026-12-10)

`railbird/db/potshape.py` writes one row per HAND to `hand_shape`, and
`battery.shape_report` aggregates it. It is section 11.2's item 1, which was
ranked first on stats-per-unit-work, and the ranking held: no new CV, no
detector, no attribution, and it is the only part of the battery that is not
behind the registry seam — nothing in it is keyed on a `player_id`, so it is
the one statistics page that still answers with `--no-link`. It is served at
`/api/shape` (optionally per recording) and shown at `/shape`.

What is computed:

- **Shape shares** — walk / limped / single-raised / 3bet / 4bet+, as a share
  of the hands whose shape is readable, plus the number of limpers.
- **Streets reached** — flop, turn, river, showdown; and the showdown rate
  again over the hands that saw a flop, which is the pool number WTSD is a
  per-player version of.
- **Pot size** in big blinds: median, quartiles and mean, overall and PER
  SHAPE. Per shape is the half worth having — an overall median mixes a walk
  with a 4bet pot and describes neither.
- **Players dealt and players on the flop**, and hands per TABLE-hour.

### The correction to 11.2

Item 1 said pot shape needs "no named raiser or even a button", and the
second half of that is wrong. It was written against `commitments.raises`,
which counts rungs in stack FALLS, and the blind offset found the same day
(section 11, `db/stats._ladder`) says a fall is one blind short of a total for
the two blinds. A big blind that called an open to 3 falls 2, lands on a rung
of its own, and the hand reads as a 3bet pot — in the commonest preflop spot
there is. Rungs are therefore counted off TOTAL commitments, totals need the
blinds located, and that needs the position. So the shape tier inherits both
money-channel gates: the stacks must reconcile with the pot caption AND the
button must have been corroborated.

The board tier does not. `reached_flop/turn/river`, `n_flop` and `n_showdown`
come off the board and the same presence `saw_flop` already uses, so they are
gated on nothing and are filled for every clean hand — the widest-coverage
numbers in the project, and the first ones here that do not shrink when the
money channel has a bad day.

A hand with no shape carries `unshaped_reason` naming the gate that refused
it, and the report lists them by count. That is the same rule as the `None`
third value in `db/stats.py`: the share of hands each gate costs is a number
on the page rather than a silence, so nobody has to guess whether the shares
describe the session or describe the hands that happened to reconcile.

### Not computed, and why

- **Hands per orbit.** It needs the hands at one table to be consecutive, and
  a table drops out of the window whenever it is covered or retiled. The gaps
  are not measured, so hands per table-hour is the honest version — and it is
  a lower bound, since an unmeasured gap sits inside the span.
- **Pot won, bb/100.** Gate C, unchanged: the pot size is read off the felt,
  not attributed to anybody. Section 11.2 item 4 is the way in.

### Measured, 2026-12-10, ten recordings / 1507 hands

656 clean hands. **164 of them (25%) get a readable shape**, and the gates
cost the rest in the proportion section 11.3 predicted: **369 hands failed
the pot reconciliation** and **123 had no corroborated button**. So the shape
tier is running on a quarter of the clean corpus, and the single reconcile
fix in 11.3 would take it past 500.

    shape           k/164     pot median (BB)
    walk              13  7.9%       3.1
    limped            12  7.3%       8.1
    single-raised    128 78.0%      16.6
    3bet               9  5.5%      22.3   under min_n
    4bet+              2  1.2%      34.2   under min_n

    streets (of 656 clean)        pot, all clean hands
    flop      384  58.5%          median 15.6  p25 6.3  p75 39.6
    turn      277  42.2%          mean   140.56  (n=650, 6 captions unread)
    river     200  30.5%
    showdown  110/609  18.1%      players dealt 8.03, on the flop 2.86
    ...of flops seen 110/337 32.6%   pace 56.6 hands per table-hour

78% single-raised against 5.5% 3bet is roughly what 25NL 9-max looks like, so
the shape rule is not obviously wrong on real hands. **The pot captions are.**
Single-raised pots have a median of 16.6 BB and a MEAN of 277.91, which is not
a skewed distribution, it is a handful of misread "Total Pot" captions reading
an order of magnitude high. That is the same caption the commitments are
reconciled against, so it is a live suspect for a share of the 369 reconcile
failures as well -- which makes caption sanity the cheapest accuracy work
pointing at the most stats, ahead of the two leads in 11.3. 3bet and 4bet+ are
too thin to quote at all until the gate is widened.

Caveat on the measurement itself: the artifacts in `out/` were written by a
parser that records four fields this build does not (`SeatCommitment.basis`,
`Commitments.basis`, `Hand.ingest_version`, `Hand.build_version`), and
`Hand.from_dict` raised TypeError on the first line of the first file.
`model._fit` now drops a field this build has no home for, so an artifact
outlives the parser that wrote it; a REQUIRED field the artifact lacks still
raises. Without that, this build could not read its own corpus and nothing
above could be measured.

---

## 15. Gate C is shipped, from the stacks rather than from a showdown (2026-12-10)

`railbird/pots.py` attributes the pot, and **Win %, W$SD, W$WSF and bb/100
are live**. Section 11.2 ranked this fourth and called it "pot attribution
from stack deltas across the hand boundary"; the ranking was right that it
needs no new CV, and section 5.8's listing of the whole money family as
uncosted is now stale.

The quantity is one subtraction:

    net(seat, hand N) = stack(seat, hand N+1) - stack(seat, hand N)

Both stacks are the hand's own opening consensus (`tracker._opening_stack`),
and hands at a table session are already in played order, so adjacency in the
list IS contiguity at the table. `net` is not an approximation of PT3's
*amount won* — it is that quantity, chips in minus chips out with the blinds
included, which is also exactly what bb/100 is the mean of. No showdown
detector, no hole cards, no winner read off the felt.

### 15.1 The blind-phase ambiguity, and why it is not corrected

Hand records begin at the sweep, so a seat's opening run of stack reads can
fall either side of the blinds going up, per hand and per seat. So every
`net` carries an offset of up to one big blind plus one ante in either
direction, and nothing in the record says which.

It is reported rather than corrected, for two reasons:

- **The flags read the SIGN**, and a margin handles a sign honestly: a rise
  that clears `1 BB + ante + read granularity` is a win whatever the phase.
  What that costs is the small pots — a walked big blind rises by one small
  blind, which no margin can separate from a phase shift — and those hands
  are refused rather than half-attributed.
- **The offsets telescope.** Summed over a run of paired hands the net is
  `stack(last) - stack(first)` plus the two end terms, so a mean over a
  session carries the same one-blind uncertainty a single hand does, divided
  by the hands in the run. Correcting per hand would need each seat's posted
  blind, hence its position, hence a corroborated button — throwing away a
  third of the hands (section 10) to fix an error that cancels.

### 15.2 What it refuses, which is the whole design

A stack that rises looks identical whether it was paid a pot, topped up,
rebought, or misread. Three checks, all arithmetic over the same hand, and
`trusted` needs all three:

1. **Every dealt seat's net paired.** A seat missing from the next hand could
   be the one that won, so one hole refuses the hand.
2. **The money conserves**: the nets sum inside `[-10% × pot, +margin]`. This
   is what catches a rebuy — it adds chips the pot never paid out.
3. **Nobody won more than the pot** read off the felt.

Plus a per-seat veto: where both hands resolved a `player_id` for the chair
and they disagree, the chair changed hands and the difference is not a pot.

A failed hand scores **nobody** — the same discipline `commitments.trusted`
applies, and for the same reason: a summed check cannot say which read is
wrong. The nets are still written to the record either way, with the refusal
reason, and `render.py` prints both, because a refusal says the stacks did
not add up and that is a parse worth looking at.

### 15.3 What is still blocked, and what to measure next

`amount_blind` ("Without Blind") needs each seat's posted blind, so it needs
position and is available on strictly fewer hands than the amount won.
`Rake`/`MGR` are not rendered anywhere on the felt; the rake is inside every
net here, as it is in a real win rate, and cannot be separated out.

**Measured 2026-12-10**, 10 artifacts, 1507 hands, on the machine that holds
the corpus. `scripts/pot_census.py` prints all of it and needs no re-parse,
since attribution reads only the opening stacks and the pot caption that every
artifact already carries:

    python scripts/pot_census.py out/*.jsonl

    1507 hands, 656 ok, 656 with a successor at the same table
    attributed: 181 of 656 payable (28%)

    refusals, by what refused them:
       173   26%  did not pair
       172   26%  sum to
        86   13%  margin
        43    7%  top-up or a misread
         1    0%  pot was never read

    hands whose only fault is the ~1.1 BB margin: 21 (3%)
      largest rise in them: median +0.50, max +1.20 BB

    preflop cross-check against the commitment channel: 36 hands
      net minus expected: median -0.40 BB, 34 of 36 inside 1.2 BB
      worst: -5.30 / +0.10 BB

Three readings of that, in the order they matter.

**The cross-check passed, and it is the first non-self-referential check the
money in this project has had.** On the 36 hands that ended before a flop,
where the commitment channel can independently say what the winner should have
netted -- the dead money plus every other seat's chips -- 34 of 36 agree
inside 1.2 BB, which is the blind-phase margin itself. The two channels share
no inputs: one reads commitments inside the preflop span and checks them
against the pot caption, the other subtracts two opening stacks a hand apart.
A median of -0.40 BB is the rake sitting where the rake should be. The single
outlier at -5.30 BB is the one hand to look at before any of this is believed
further, and it has not been looked at.

**28% coverage, so every number here rests on 181 hands.** bb/100 in
particular must say so wherever it is shown; its own `min_n` is tens of
thousands, so the page greys it out, which is the right behaviour rather than
something to route around.

**The refusals are two roughly equal piles, so there is no single gate to
open.** "Did not pair" and the sum check are a quarter each and want
different work. The census now breaks both down -- which of the four pairing
causes, and the SIZE of the sum gap, since a gap inside a blind is a read
while a gap of fifty is a player cashing out -- and cross-tabs attribution
against `commitments.trusted`. That last cell is the question to settle
first: if both gates are the same unreadable chip label, then section 11.3's
accounting leads lift this family too and it is not separate work.

### 15.4 The refusals, broken down (2026-12-10)

The second census run split both piles, and they are two different problems
rather than one:

    seats that did not pair, by cause (seat-hands):
       113  56%  a different player in the chair
        54  27%  seat absent from the next hand
        18   9%  stack unread in the next hand
         9   4%  stack unread in both hands
         6   3%  stack unread in this hand

    nets that did not sum: 172 hands
      gap median +4.05 BB, quartiles +1.50 / +11.90, range -2496.50..+323.00
      19 inside 2 BB (a read), 56 beyond 20 BB

    against the commitment channel's own gate:
      commitments reconciled     96 of 287 attributed (33%)
      they did not               85 of 369 attributed (23%)

**This family does not wait on the money gate.** 33% against 23% is a dip,
not a collapse; if attribution and the commitment reconciliation were the
same unreadable chip label, the failed hands would attribute at near zero.
Section 11.3's accounting leads lift the preflop battery, not this.

**Only a sixth of the pairing loss is CV.** 33 of 200 seat-hands are a stack
that never read; the rest is the chair changing hands or emptying between
hands, which moves with longer continuous observation of one table and not
with a better detector. That has to be said wherever 28% is quoted, because
a coverage number reads as a parser limitation and mostly is not one here.

Two things that follow, and the census now measures both rather than
arguing them:

- **The identity veto may be costing coverage for nothing.** 56% of the
  pairing pile is both hands resolving a `player_id` for one chair and
  disagreeing, between two hands a minute apart. That is either the table
  churning or the registry wobbling on an OCR'd name, and the conservation
  check already catches the first: a genuinely new occupant brings a stack
  unrelated to this pot, so the nets blow out and removing the veto gains
  nothing. The census now re-runs the hands the veto refused ALONE with the
  ids blanked and reports how many then attribute, plus the edit distance
  between the two name reads. A high share attributing means the veto is
  redundant and should go.
- **The +4.05 BB median gap is close to a hand's dead money** -- 3.3 BB at a
  nine-handed 0.25/0.50 with a 0.10 ante. If the gap IS the dead money then
  the stack reads sit on a knowable side of the posts and the offset can be
  taken out of the whole family, which would be a large recovery; if it is
  not, it is read noise and nothing can be done. One ratio settles it and the
  census prints it.

Worth stating plainly about the 181 hands that did attribute: the sum check
is what keeps them honest. A systematic offset of several big blinds would
wreck bb/100, and the hands carrying one are exactly the hands the gate
refused.

Still unmeasured:

- **bb/100 on the hero**, which is the one number in this project that has an
  external check: the hero knows what they won.

---

## 16. The trajectory landed, and the preflop battery came with it (2026-12-10)

Section 11.1 named the representation as the blocker and it was right. The
change is small and the consequences are not: `commitments.reconstruct` now
records each seat's **trajectory** — the levels it passed through and the
frame it reached each (`model.Step`) — beside the final total it already kept.
Nothing about the CV, the sampling rate or the pot check moved.

### 16.1 Attribution stopped being a timing guess

`db/paths.py` **replays** the betting round over those trajectories. Walk the
betting order; at each turn a seat raises if its next level is above the
standing bet, calls if it matches it, checks if nothing is owed and folds if
it has no level left. That is the whole module.

What it buys is that the raiser of every rung is named by the **turn order**,
which is the rules of poker, and not by `settled_frame`, which was measured
naming the 3bettor right 2 times in 4 (section 11). A caller cannot reach a
level before the raise that set it exists, so the seat that acts first and
arrives at 3 opened it and the one that arrives at 3 afterwards called it.
The frames are still read, but only as a **veto**: a raise credited to a seat
another seat was seen reaching earlier is refused, which is the signature of
two of one seat's falls merging between samples.

The replay also has to **close**, and that gate is what makes it usable
rather than merely plausible — it produces a whole story, so the story is
checked against two things it claims to explain:

- every level of every seat's trajectory consumed by a decision;
- every seat's final commitment landed, to within the rung tolerance;
- the standing bet never going down.

A hand that fails is refused and counted (`path_void`), never guessed at. An
all-in for less than the standing bet fails it by construction, which is the
honest answer: the replay cannot represent that seat's money.

### 16.2 What shipped, and what it replaced

Off the replay, all of them previously on the blocked list: **4Bet+, Cold
Call, Att To Steal, Steal Success, Fold BB to Steal, Fold SB to Steal** and
**Fold to PF 3Bet**. The last one is worth separating out: it was blocked as
an *artefact*, not for want of a detector. On the final-totals reading a 3bet
was only attributable when nobody had matched it, so every hand it could be
computed from was a hand where everyone folded, and it read 100% by
construction. The replay attributes a 3bet that was **called** as readily as
one that was not, which is what removes the survivorship and makes the
denominator a real one.

It also settled a contradiction already on the page. `_pfr` could credit only
a seat alone on the top rung, so an opener that got 3bet and called scored
**PFR 0 while scoring RFI 1**, and a 3bettor whose rung was matched scored a
3bet without a raise. PFR now consults the replay first; a test pins that the
three agree.

The final-totals reading stays as the **fallback** for artifacts parsed before
the trajectory existed, so no rate drops to zero before a re-parse.
`path_read` counts the seat-hands on the replay, `path_void` the hands it
refused.

### 16.3 The channel runs on every street now

`commitments.reconstruct_streets` cuts the frames by **board length** — three
cards is the flop, four the turn, five the river — and runs the same
arithmetic per street. Postflop it is *simpler* than preflop, not harder: a
street opens with nobody owing anything, so a stack fall is a commitment
outright, there is no blind to locate and **no position is needed to read the
levels**.

The pot check is the one part that differs, and it is the gate to watch. The
caption is cumulative, so a street reconciles against the **difference**
between its own opening caption and the next street's (the last street
observed uses its own largest caption, the same argument `preflop_span` makes
for a hand that ended preflop). That is a narrower check than the preflop one
and may well be met on fewer hands.

`db/post.py` then replays each street with the standing bet opening at zero,
where a BET is a raise over nothing, and ships **CBet, Fold to CBet and Donk**
for flop, turn and river. The aggressor entering a street is the previous
street's last raiser, and **carries** when nobody bet — a checked-through flop
leaves the preflop raiser as the turn's aggressor, which is what players mean
by a turn cbet. A street the replay refuses drops the aggressor rather than
carrying it on a guess.

Deliberately not shipped with them: raise-cbet, check-raise, float and the
aggression ratios. Each needs a CHECK **positively observed**, and a seat that
was never read looks identical to one that checked — the replay's self-check
catches that when the money disagrees and cannot when it agrees.

### 16.4 The gate ladder, measured; the replay, not yet exercised

`scripts/path_census.py` over the ten stored artifacts (run 2026-12-10 on the
Mac's corpus, 1507 hands):

    clean                                        656
    clean, positioned                            346
    clean, commitments reconciled                287
    preflop: gate passed (both)                  164
    preflop: no trajectory (older artifact)      164
    preflop: replay closed                         0
    preflop: replay REFUSED                        0
    flop / turn / river: reached                   0

**`replay closed = 0` is the replay never running, not refusing.** Every one
of the 164 hands that cleared the gates was written by a parser from before
the trajectory was recorded, so `paths.seat_levels` returns None and the
fallback runs. The same cause reads the streets as never reached. None of this
is evidence about `db/paths.py`; it is evidence that it has not been exercised,
and a re-parse is what exercises it.

Two things are measured all the same, and both are worth more than the zeroes.

**The gate ladder end to end: 656 clean, 346 positioned, 287 reconciled, 164
through both.** That is 25% of clean hands and 11% of everything parsed, and
it is the **ceiling every flag in this section inherits even after a
re-parse**. Which settles the question section 11.3 raised: what limits the
preflop battery is the two money gates, not attribution — the replay can only
ever read the 164. Reconciliation refuses more than the button does (656 →
287 against 656 → 346), so it stays the accuracy work with the best stats
return, exactly as 11.3 said.

**VPIP 25.8% beside PFR 14.3%** on 5266 clean seat-rows is the first time
those two have sat together on real hands, and the pair is a plausible 9-max
population. Mildly reassuring about both, and not a test of anything here.

Also from that run: RFI 15.6% over 617 opportunities, 3Bet 1.3% over 598,
Limp 3.2% over 1077 — all from the FALLBACK reading, so they are the numbers
the replay has to beat rather than its own.

### 16.5 What is still unmeasured, and what would measure it

The replay is pinned by tests over hand shapes (`tests/test_paths.py`,
`tests/test_post.py`), and the rates it feeds carry `NOT YET MEASURED ON
FOOTAGE` on the page itself. Both remaining numbers need **one re-parsed
recording** and nothing else:

1. **How many of the gated hands the replay closes on**, and what the
   refusals look like. The two causes it can name are two of one seat's falls
   merging between samples and an all-in for less than the standing bet.
2. **How many streets reconcile against the caption difference.** The whole
   postflop family rests on it, and the caption is read twice per street
   there — a street's own opening caption and the next one's — so it is a
   stricter check than the preflop one and may well be met less often.

Re-parsing is the user's call rather than a side effect of a measurement; it
is their machine and their hour. `scripts/path_census.py` then answers both
from the artifact alone, with no video and no CV.

---

## 17. The bet-amount check: the span was the bug, and the caption is the noise (2026-12-10)

Section 11.3 named `commitments.trusted` as the accuracy work with the best
statistics return, because every money-derived stat is gated on it and section
9 counted it refusing **51 of 68 clean hands** — later re-counted on the full
corpus at **369 of 656**. Section 9 concluded the amounts were genuinely wrong
and the veto was working. That was half right. Two of the three causes are not
in the pixels at all.

### 17.1 A record does not begin at the deal

`tracker.hand_boundaries` opens a record at the **sweep that ended the hand
before**, which is the only event on the felt that separates two hands. So the
opening frames belong to the previous hand, and the commitment channel was
reading them as this one's:

- its pot was still captioned, and for a hand that ended preflop
  `preflop_span` took the **largest caption in the record** as the target —
  which is that pot, being awarded to somebody else;
- a stack was still falling for chips that went in on its river, and
  `amount = first - last` charged that fall to this hand.

Both inflate the same side of the check, and both are the size of a real bet.
That is the shape section 9 measured and could not place: overshoot median
2.30 BB, ratio to pot a minimum of **1.02x** — small, systematic, and never
zero. OCR noise is not systematic and a misread digit is not small.

`commitments.deal_index` finds the deal where it is visible: the previous pot
is awarded, the caption clears, the blinds and antes go up, and that number is
computable from the table and the dealt ring. The first caption standing
within `POT_SLACK` of it is the deal. The span starts there, and the **caption
read there** becomes the base of the check rather than the theoretical dead
money — which also absorbs a seat that posted no ante, a short blind, or a
dead small blind, the bucket section 9 saw as "18 of 51 overshoot by less than
the hand's own dead money".

Requiring the base to match `dead` within the slack is also what keeps
`db/stats._ladder` true: a caption standing at the dead money means the blinds
are already out of the stacks, so the falls measured from there exclude them
and the ladder is still right to add each seat's blind back. Where no caption
lands there, the whole span is kept and the dead money is assumed, exactly as
before, and the note says which it was.

### 17.2 The caption loses its decimal point, it does not drift

Measured on the real corpus by the pot-shape work: single-raised pots have a
**median of 16.6 BB and a mean of 277.91**. That is not noise on every read;
it is a few per cent of reads coming back exactly ten times high. Three
changes, each resting on corroboration rather than on a looser tolerance:

- **The flop target is voted, not read once.** The caption counts swept chips
  only, so from the flop landing until the street is swept it holds the
  preflop pot and nothing else — a plateau dozens of frames long. The median
  of it beats one frame's reading.
- **The final target is the largest caption a second frame agrees with**, and
  the vote is held only among captions showing more than the dead money (the
  dead-money plateau is corroborated many times over and would win every
  time). One uncorroborated reading is still used when it is all there is.
- **A caption ten or a hundred times high is read back**, but only where the
  stacks — an independent channel on the same money — land within `POT_SLACK`
  of the tenth. The competing explanation needs the stacks to be wrong by nine
  tenths of the pot and then to land on that one number. Repaired hands carry
  `pot_slip`, so they can be put back.

The same vote now bounds every POSTFLOP street. `_opening_caption` took the
street's first readable frame, and a street's opening caption bounds two
streets -- its own money from below and the previous street's from above -- so
one misread frame cost two streets' worth of the ~25 stats that `db/post.py`
and `db/paths.py` ship. It is the street's plateau instead, by the same
argument: the caption does not move until the street is swept. The last
street's award caption is corroborated like the preflop one.

**Closed, 2026-12-10:** `actions.py` asked the same caption for `room` with
nothing checking it, so a 10x reading there did not merely fail the veto, it
INVERTED it -- room looked enormous and `_eliminate_calls` emitted calls
nobody made, at low confidence rather than none.
`actions._corroborated_captions` now hands the close the last caption a
SECOND frame of the hand read within `POT_SLACK` of, and the same test
discipline as 17.4: the caption cannot be checked against `need`, because
`need` is the quantity it is being asked to police and a test fitted to its
own answer is not a test. It is checked against itself, and at 8 fps a
caption that was read once is OCR flicker. No threshold had to be measured,
which is why this went in after all -- the only constant is `POT_SLACK`,
already there. Corroboration deliberately looks FORWARD as well as back: the
caption on a street-transition frame is new on that frame by definition, and
it is the one caption certain to hold everything the street put in, so
confirming only against earlier frames would have reinstated exactly the
staleness that reading it there was built to avoid.

NOT measured on footage. The three cases in `tests/test_actions.py` are
synthetic, and what remains unknown is the share of hands where a flickered
caption was buying calls -- a replay over the stored `.notes.jsonl.gz` would
answer it.

### 17.3 The final close asks a caption that cannot answer

`room` subtracts this street's live bets from a caption that does not contain
them. At a street transition that is fine — the frame the next street's cards
appear on is read after the sweep. At the **final** close it fires on the last
frame of the record, where no sweep has happened, so `room` is short by
exactly what was subtracted and comes out negative on hands where no amount is
wrong. The refusal it then prints is section 9's third row, **"calls refused:
pot cannot cover them", 30 of 68**. A negative room at an unswept close is now
no witness instead of a refutation, which is what it always was.

### 17.4 The first stack read is the one nothing protects

Measured on the ten stored artifacts (`scripts/slip_census.py`, run by the
statistics thread on the Mac): of 618 clean hands with a gap to check, 287
reconcile, **198 overshoot with a median gap of 199.20 BB and 175 of them by
more than 4 BB**, 129 undershoot, and only 4 are a caption that lost its
decimal point. So 17.2 has almost nothing to find in this corpus — which does
not make it wrong, the measurement simply cannot show it paying — and the
overshoot pile is the one that matters. A median of 199 BB is the size of a
stack, not of a digit or of the dead money.

`smooth` leaves the endpoints alone on purpose: they are the two values the
amount is subtracted between, and there is no window outside them to vote
with. That leaves the FIRST read unprotected, and a stack read an order of
magnitude high there becomes a commitment of a hundred big blinds.

So the opening level is believed once a second frame agrees with it —
`_corroborated`, the rule actions.py already applies to a stack and tracker.py
to the button. The reading without the uncorroborated frame is computed and
held aside, **not used**, and swapped in only where the pot agrees with it to
within `POT_SLACK` and no other seat's swap would do the same. A seat whose
stack genuinely steps between the first two frames keeps its commitment,
because the pot accounts for it and nothing is then repaired. Repaired hands
carry `opening_repaired`.

Unverified, like the rest of this section: whether the 198 overshoots are
uncorroborated opening reads is exactly what `eval_commitments.py` answers.

### 17.5 What is NOT changed, deliberately

`POT_SLACK` stays at 0.6 BB. Section 9's conclusion stands for the remainder —
19 of the 51 overshoot by more than 4 BB and those are real misreads, which no
accounting fixes. And nothing here attributes anything from a hand that fails
the check: the only addition is that the note now names the seat when exactly
one seat's series needed repairing, which is a lead for a reader and not
grounds to trust the rest.

### 17.6 How to measure it

`scripts/eval_commitments.py` runs the channel twice over the same frames — as
it stands, and with `deal_index` disabled, which is the accounting the module
had before — and prints the reconciliation rate, the gap distribution, both
repair counts, the hands that changed verdict in each direction, and the
number of ladder rows that carry a flag either way.

It reads the per-parse notes (`railbird.replay`), so the whole corpus is
scored without a video and without re-extracting a frame:

    python scripts/eval_commitments.py $RAILBIRD_DATA/out/*.notes.jsonl.gz --fps 8
    python scripts/eval_commitments.py out/frame_states.json --fps 8

A census over the stored ARTIFACTS cannot measure any of this: `Commitments`
is serialised into each hand and `db/stats` reads what is there, so a census
reports the parser that wrote them however good this module gets. Only a
replay recomputes the channel. The exception is `scripts/slip_census.py`,
which asks a question the stored numbers can answer on their own — whether a
hand's recorded gap is a caption ten times high.

Every number in 17.1 to 17.4 above is a count from the earlier sections, from
the pot-shape measurement, or from the slip census over the stored artifacts.
The replay comparison that separates the four changes from each other has not
run yet.

### 17.7 MEASURED: two of the four did not pay, and what that rules out

`slip_census.py` over the first four recordings of the 2026-12-10 re-parse —
artifacts written by the FIXED channel, so this is the after:

    351 hands with a gap: 138 reconcile (39%), 135 overshoot (38%),
    78 undershoot (22%), 0 lost a decimal in the caption
    overshoot median 191.80 BB, 111 of 135 over 4 BB
    undershoot median 4.45 BB

Against the before, on the ten older artifacts: 287 of 618 reconciled (46%),
198 overshoot (32%) at median 199.20 BB. The populations differ, so 46% → 39%
is not a regression and must not be read as one. What IS comparable is the
overshoot per hand, and it did not move: 199.20 → 191.80, under 4%.

So, written down as refutations:

- **The caption decimal slip is dead.** 4 of 618, then 0 of 351. 17.2 is still
  correct about the caption's failure mode and the vote still costs nothing,
  but it recovers nothing measurable in this corpus either.
- **The uncorroborated opening read is not the cause of the overshoot.** 17.4
  was aimed squarely at it and the reasoning holds — `smooth` does leave the
  first read unprotected — but if it were the cause, 191.80 would have moved.
- **Overshoot and undershoot are two different faults.** 191.80 BB is a
  buy-in; 4.45 BB is ordinary stack-read noise. Fixing one will not touch the
  other, and a single number for "hands that fail the check" hides that.

**The live hypothesis, not yet a result:** something is scoring a seat's whole
STACK as a commitment. A plate that vanishes, reads zero, or loses its leading
digits is indistinguishable from a seat that put everything in, and that would
give a near-constant magnitude rather than a spread, which is what the two
medians look like. If so the fix is a refusal rather than a repair — a seat
whose stack goes absent should contribute nothing, not its balance — and a
real preflop all-in is the case that must survive it, since that is a
whole-stack commitment the pot does account for.

### 17.8 MEASURED: the whole-stack hypothesis is refuted too, and the rule that was missing

`overshoot_census.py` over the same 135 overshooting hands:

    hold a seat in for its whole opening stack     29   21%
    reconcile if exactly one seat is dropped       44   33%
    ...and that seat is the whole-stack one         8    6%
    whole-stack seats: 29, amount/stack median 0.995
      of those: 19 had folded, 0 had a plate nothing judged, 0 were the hero
    dealt seats with no stack on record at all      3

So a vanished stack read scored as a full commitment explains 8 hands of 135,
and **zero** of the whole-stack seats had a plate nothing judged — occlusion
is not the mechanism. 19 of the 29 had FOLDED, which is seat turnover: the
plate reads fine, but the fall belongs to the person who left rather than the
one sitting there now.

**The test itself was the weak part, and this is the lesson worth keeping.**
Dropping a seat removes its WHOLE amount, so "reconciles if one seat is
dropped" only finds a seat whose true commitment was zero. A seat in for 200
BB that really put in 3 fails that test and is still the whole story. Asked
properly — is there exactly one seat whose amount is too big by the gap,
leaving a sane commitment behind — the question stops assuming its answer.
`residual_census.py` asks it that way, along with the shapes a systematic
fault would have: a ratio clustering on a multiple, a constant offset, records
that are longer than the ones that reconcile, and the residual differing by
the table's big blind.

What is now built is the one thing that needed no further measurement, because
it is a rule rather than a guess: **the pot contains every chip committed, so
a seat whose fall exceeds `target - base` is reading money that is not on the
felt.** Nothing enforced that. 191.80 BB is one buy-in at these tables (shawn,
2026-12-10), and a buy-in is exactly what a stack line reads when it goes
wrong. `commitments._cap` puts such a seat back to a level its own trajectory
was SEEN at — not to zero, which is what the drop test got wrong — and accepts
the result only when the pot agrees and no other level would. A real all-in is
untouched, because the pot accounts for it and nothing about it is impossible.
Capped hands carry `capped_seat`.

Unverified: how many of the 135 this recovers. `eval_commitments.py` and
`residual_census.py` both answer it.

### 17.9 MEASURED: what the overshoot is, asked properly

`residual_census.py` over the same four pre-cap artifacts. Its checkable
population is slightly wider than the slip census's (149 over, 89 under
against 135 and 78), so the two are not in disagreement.

    RATIO  money/target deciles 1.08 1.30 2.52 7.35 15.06 20.77 27.85 39.19 62.87
           1 of 149 within 0.05 of 2x, 2 of 10x
    OFFSET overshoot deciles   0.70 1.90 47.00 107.00 179.30 197.50 219.30 269.20 414.70
    ONE TOO BIG  83 of 149 (56%), and what that seat should have committed:
                 0 0 0 0.1 1.0 2.1 3.4 5.8 12.2
    DROPS  one seat fixes 46, two 21, three 9, of 149
    SEATS  in for more than the whole pot ever held: 162 across 149 hands
    SPAN   247 frames over vs 261 reconciling; contributing seats 3 vs 2
    BOARD  82 of 149 have no board at all
    per recording: 70/141 and 49/113 over (medians 183.6, 191.8 BB) against
                   12/47 and 18/50 (57.2, 47.3)

Reading it:

- **Not a scale error and not a constant.** The ratio runs 1.08 to 62.87 with
  nothing at 2x or 10x, so no unit confusion and no doubled pot. The offset is
  bimodal — a bottom fifth under 2 BB that is rounding, then a broad hump
  centred near 200 — so not a fixed offset either.
- **Not two hands in one record.** Overshooting records are if anything
  SHORTER than reconciling ones (247 frames against 261), and 82 of 149 have
  no board, so it is not postflop bleed. That kills the merged-boundary idea
  before it cost anything.
- **It is one seat, charged about a buy-in, that mostly should have committed
  nothing.** 56% of hands have exactly one seat over by the gap, and the
  median of what that seat should have put in is 1.0 BB with the bottom half
  at zero. Against 57 of 135 whole-stack seats having folded, that is seat
  turnover: the plate reads fine and the fall belongs to the player who left.
- **Two of the four recordings carry most of it** (70/141 and 49/113 against
  12/47 and 18/50) at the same per-hand magnitude, which is the same
  mechanism happening more often rather than a different fault.

So `_cap` caps EVERY impossible seat rather than the first: 162 of them fall
across 149 hands, which is a ceiling built into any one-seat veto. Above
`MAX_CAPPED` = 2 the hand is refused instead, because three stacks each
reading more than the whole pot is a record this channel has misunderstood
rather than three bad reads. Nothing is a level like any other, so a seat put
back to zero leaves the hand entirely.

**Declined, with the reason, so it is not proposed again:** voiding a seat's
commitment when its occupant changes mid-hand, detected from the NAME reads.
Seat turnover is the mechanism, so it looks like the clean upstream fix, and
it is not. The caption already answers the question the names would vote on —
a shove's chips are in the pot and a sit-out's are not, which is exactly the
test `_cap` makes — so the name would be a weaker second witness to a settled
question, and on the hands where the caption is unreadable there is no
arithmetic left for it to veto. The numbers agree: name reads match their
seat's modal name 78.2% of the time at a 1x capture, and a mid-hand occupant
change is a one-or-two-frame disagreement inside a span, which is
indistinguishable from the ordinary character damage.

The better second witness, if the cap leaves a residue, is PRESENCE rather
than identity: a seat that stood up loses its plate, a seat that shoved keeps
it, and `has_cards` is judged per frame already. That is a tracker-side
census over the notes files.

One measured detail that shapes the cap: the bad fall is a single step read
steadily over a median 44 frames at 96% of the opening stack. It is not a
glitch frame — the plate genuinely reads the new value for a long time — so
anything hunting read flicker will miss it, and the capped seat's trajectory
holds only two levels, nothing and the impossible one. A seat that genuinely
committed before turning over keeps its real level in that trajectory, which
is how the pot can still pick it out.

`scripts/overshoot_census.py` tests the whole-stack hypothesis from the artifacts alone: how many
overshooting hands hold a seat in for its whole opening stack, whether
dropping exactly one seat's commitment reconciles the hand, whether that is
the same seat, and whether such a seat had folded, had a plate nothing judged,
or was the hero. Those last two answers choose between an occluded stack line
and a seat change, which want different fixes. **Nothing is built for this
until that census has run** — the last change shipped on reasoning alone is
the one measured above.

## 18. Measured on footage at last: what the new flags land on (2026-12-10)

Section 14 ended saying the one thing not known was what share of clean hands
pass the money-channel gates. It is known now. `scripts/eval_preflop_flags.py`
was run over the whole corpus — the ten artifacts in `$RAILBIRD_DATA/out`,
replayed into SQLite with `railbird load` — at `db/stats.py` as of 6611e3f and
91b1a0b.

    corpus: 10 recordings, 1507 hands, 656 clean (43.5%), 5759 seat-rows

### 18.1 The denominators

    flag                   denom  % of rows     set    rate
    limp                    1077      18.7%      34    3.2%
    fold_pf                 3239      56.2%    2187   67.5%
    fold_pf_raise            274       4.8%     202   73.7%
    saw_showdown /vpip_opp  5266      91.4%     378    7.2%

Three of the four are usable and one is not. `fold_pf` and `saw_showdown`
come off presence and the board, so they land on most of the corpus, which is
section 14's board tier doing what it promised. `limp` at 1077 seat-rows is
thin but real. `fold_pf_raise` at 274 is a stat with 274 chances in ten
recordings: it will move on a handful of hands and should not be quoted per
opponent.

The rates themselves are the lower bounds the flags were built to be. A 3.2%
limp rate is far under what these pools actually do, because a limp needs the
whole preflop commitment read exactly and a missed chip label moves the seat
off the one-big-blind rung. 73.7% fold-to-a-raise from the blinds is the
right order; 7.2% showdown over hands dealt is plausible for 9-max.

### 18.2 3Bet% is not void-limited, it is event-limited

    3bet: 8 attributed over 598 opportunity rows = 1.3%
          9 seat-rows voided, on 1 hand, against 8 hands with an attributed 3bet

There is no `p_3bet_k` column; the denominator is `p_3bet_opp` and the hole
is `p_3bet_void`. The hole is small — one hand in nine that held a 3bet could
not be pinned on a seat — so the lower bound in section 11 is nearly tight and
voiding is not what is wrong with this stat. Eight events in ten recordings
is. 3Bet% should not be shown per opponent at this corpus size, and the fix is
more footage, not more attribution.

### 18.3 Where the sample goes

One reason per seat-row, attributed in the order the code tests them:

    limp                                            fold_pf_raise
    2838  49.3%  commitments not trusted            2838  49.3%  commitments not trusted
    1077  18.7%  HAS the opportunity                1077  18.7%  not a blind
    1023  17.8%  no corroborated button             1023  17.8%  no corroborated button
     493   8.6%  seat not dealt in                   493   8.6%  seat not dealt in
     328   5.7%  seat IS a blind                     274   4.8%  HAS the opportunity
                                                      50   0.9%  pot never raised
                                                       4   0.1%  blind made the only raise

Half the sample is lost to one thing: the commitments not reconciling against
the pot caption. That is section 9's finding over 68 hands holding up over
5759 seat-rows, and it is where the work is. Over the 5266 seat-rows actually
DEALT, the two gates partition like this:

    2838  53.9%  the hand's commitments did not reconcile
    1023  19.4%  reconciled, but no corroborated button
    1405  26.7%  through both, and carrying a ladder flag

So reconciliation costs 2.8 times what the button costs, and the chip label is
the lever on both — which is the window-size finding in CLAUDE.md, not a code
change.

Per HAND rather than per seat-row, because two threads have now confused the
two: **287 of 656 clean hands (43.8%) have commitments the pot caption agreed
with, and 369 do not.** The 369 is the figure section 14 quotes. It is not
comparable to 2838, which counts the seats sitting in those hands.

### 18.4 The PFR repair cost 1.5 points of PFR and most of the money channel

Over the 5266 dealt seat-rows on clean hands:

    PFR old    831   15.8%   of which from money:    88
    PFR mid    768   14.6%   of which from money:    25
    PFR new    755   14.3%   of which from money:    12

    old = alone on its own rung, read off the stack FALL   (6611e3f^)
    mid = alone on the TOP rung, read off the stack FALL
    new = alone on the TOP rung, read off the TOTAL commitment

       78  raises the old rule credited and the new one does not
       27  of those, lost purely to the button gate
        2  raises the new rule credits and the old one did not

The 78 split 31 not-a-blind, 25 small blind, 22 big blind. The 47 blind rows
are the bug the repair was for, in exactly the shape predicted: a blind whose
stack fell short of its total sat alone on a rung it never raised. The 31
non-blind rows are the other half of the change — a seat alone BELOW the top
rung, which is as likely the caller a later raise left behind.

Every one of the 78 was a `from_money` row, which follows: a raise the badge
witnessed never reaches the money rule at all. So the money channel went from
88 recovered raises to 12, and 27 of the 78 lost were not wrong — the money
said the same thing and there was simply no corroborated button to place the
blinds. That is the coverage price `_pfr` says it is paying, and it is most of
the channel. PFR is now 14.3% and 98% witnessed; it was 15.8% with a known
false-positive class in the commonest preflop spot there is.

---

## 19. My own stats, keyed on the seat rather than on an identity (2026-12-10)

Item 6 of 11.2, and the last one on that list that was pure wiring. The whole
battery existed and was reachable at `/api/opponents/{player_id}` alone, so
the user's own numbers were a special case of an OPPONENT:

- They went dark with `--no-link`, along with every other page behind the
  registry seam, even though nothing about the hero needs resolution.
- They rested on OCR of the user's own 30px name plate, which is the one read
  in the whole chain that has a free alternative.
- They MOVED. A `player_id` is derived from the cluster, so ingesting another
  recording re-resolves the corpus, mints new ids and abandons the old ones
  (CLAUDE.md, Player identity resolution) — the page was at a different URL
  after every ingest, and a bookmark went 404.

`hands.hero_seat` has none of those properties. GG renders the hero's own name
in orange, so the seat is found by colour and voted on across the frames of the
hand (`tracker._hero_seat`, 60/60 on the true hero against 1-11 for three
neighbours), and joining `hand_player_stats` on it names the subject with no
string read and nothing clustered. It is the only per-player subject in the
project that is not an inference about identity.

### 19.1 One battery, two subjects

`battery.player_battery` is now a caller of `battery._battery(subject, args)`,
and `battery.hero_battery` is the other one. The subject is a SQL predicate
over `s` (the flag table) and `h` (hands) and nothing else differs: same
`validity = 'ok'`, same `vpip_opp = 1`, same single table size, same rates,
same notes, same positional split. `tests/test_hero.py` asserts the two routes
return identical `(k, n)` for every stat in the battery when identity is on,
because the moment they diverge the two pages stop being comparable and the
one that is wrong is unknowable.

`db/hero.py` adds what `queries.player_stats` adds for an opponent — the
denominators and the exclusions — and imports nothing behind the seam. It is
the second module after `potshape.py` to be outside it, and for the same
reason: no name is read, so nothing can be misread.

### 19.2 The exclusion that is new here

An opponent's rows are set aside for not being dealt in. The hero's are set
aside for the hero seat never being established — no seat won a majority of
its own reads — and those hands are counted in `excluded.no_hero` rather than
attributed to a guess. Most of them are already outside the clean set, because
a hand with no hero seat is flagged `incomplete` by `tracker` for exactly that
reason (unless the table session had no hero seated at all, which is the
watching-a-table case that rule exists to tolerate).

`/api/hero?video_id=...` takes a recording, which the opponent page has no
equivalent of: the hero is the one player whose every hand belongs to the
person reading the page, so "how did I play in this session" is a question
worth asking. The web page is `/me`.

### 19.3 Measuring it

`scripts/hero_census.py` prints the coverage, the headline rates and — the
number that says what this was worth — how many distinct `player_id`s carry
the hero's seat in the current database. One means the old route would have
found the same hands; two or more means the hero's own statistics were split
across that many pages; none means they did not exist.

---

## 20. Check Raise and Float were never blocked on seeing a check (2026-12-10)

`db/post.py` shipped CBet, Fold to CBet and Donk and listed raise-cbet,
check-raise, float and the aggression ratios as still blocked, on one stated
reason: each needs a CHECK to be **positively observed** rather than inferred
from "no money and nothing owed", and a seat that was simply never read looks
identical to one that checked.

That reason does not survive how `post.flags` assembles a street, and the
argument matters enough to write down, because two stats now rest on it.

### 20.1 Why a check inside a closed street is witnessed

Three independent things have to hold before a seat gets a decision at all:

1. **Presence.** The walk is `live`, which is the seats whose plate was SEEN
   holding cards on this street (`saw_flop` / `saw_turn` / `saw_river`). A
   seat whose presence is unknown is not in the replay, and a seat with money
   but no presence voids the street outright -- that check was already there.
2. **The money closed.** A street is read only where `commitments.trusted`,
   i.e. where the seats' falls reconciled against the DIFFERENCE of this
   street's opening pot caption and the next one's. A seat whose bet was
   missed cannot pass this: the arithmetic would not add up.
3. **The story closed.** `paths._closes` refuses any replay that leaves a live
   seat short of the final bet, or leaves a level unconsumed, or places a chip
   the totals do not have.

So a CHECK in a closed, trusted street belongs to a seat that was watched
holding cards while the money says it put nothing in. That is an observation,
not an inference.

### 20.2 The one check that genuinely cannot be seen, and who still needs it

On a street **nobody bet**, the final level is zero and nothing is left owing,
so (3) has nothing to bite on and a seat that checked is indistinguishable
from one whose stack was never read. That case is real and it is not papered
over.

It is also not needed by either stat shipped here. A check-raise requires a
bet by definition. A float requires the floater's own bet. Both live entirely
inside the case the replay can close.

What does need the unseeable check is the aggression **frequency** (AFq),
which counts checks in its denominator across every street including the ones
nobody bet. AFq stays blocked, and now for a reason narrower and truer than
the one it carried. AF -- (bets + raises) / calls -- never needed a check at
all; it is blocked for a different reason (`COUNTS_BIAS`) and is untouched.

### 20.3 What shipped

`checkraise_f/t/r` with `_opp` beside each. The opportunity is a seat whose
first turn on the street was a CHECK with `raises_standing == 0`, which then
got a later turn facing a bet; the numerator is a raise at that turn. Fold and
call sit in the same denominator, as with the cbet family: three answers to
one question that sum to the opportunity.

`float_t`, `float_r` with `_opp`. Stated exactly, because "float" is used
loosely: the seat CALLED a bet on the previous street, and on this one it is
asked with nobody having bet yet, **after** the seat whose bet it called has
already acted. A seat asked at `raises_standing == 0` is facing nothing, so
everyone ahead of it checked, the previous bettor among them -- that is what
makes it a float and not a lead-out. A seat asked BEFORE that bettor is
betting into it, and gets no opportunity rather than a loosely scored one.
**The denominator is therefore narrower than PT3's**, which does not ask who
checked first, and the rate is not comparable with a PT3 float. There is no
`float_f`: no street precedes the flop whose bet could have been called.

### 20.4 The false fold, found on the way and closed

A seat whose stack was never read has an EMPTY trajectory, so facing a bet
`_decide` folds it -- and `_closes` is satisfied, because a fold explains
every missing chip. It is the mirror of the false check and the self-check
cannot see it, since the story it produces is internally consistent.

Presence is the independent witness. `post._folded_a_survivor` refuses a
street whose replay folded a seat the NEXT street still shows holding cards.
This is a REFUSAL, not a repair: the two channels disagree and there is no way
to say which is wrong, so the street scores nobody and its `path_<x>_void`
records it.

It also means "folded the flop" and "seen holding cards on the turn" is not a
state a fixture may assert, which is why `tests/test_post._hand` now takes the
last street a seat was seen on rather than one flag for all three.

### 20.5 Not measured

Synthetic tests only -- six new cases in `tests/test_post.py` covering the
check-raise, the check-call that shares its denominator, the checked-through
street that yields no opportunity, the float, the lead-out that is not one,
and the false fold. What is unknown is coverage: how often a street is trusted
AND replays AND contains a bet, which is the conjunction both stats need.
`scripts/flag_census.py` over the stored `out/*.notes.jsonl.gz` would answer
it, and it was not run because the corpus is on the user's machine and a
re-parse of all 23 recordings was occupying it.

## 21. Fold to Bet, Call, Raise and Fold to Raise: ORDER stopped being the reason (2026-12-11)

Four stats per street, twelve in all, were on the blocked list against
`ORDER`:

    Fold to Flop Bet      Call Flop Bet      Raise Flop Bet
    Fold to Flop Raise    ...and the turn and river versions

That reason went stale the moment the betting-round replay landed (section
16). A decision carries `raises_standing`, which IS the order: 0 means
nobody has bet yet, 1 means facing a bet, 2 or more means facing a raise.
It is the same field `_score` was already reading to find a continuation
bet, so these were blocked on a sentence rather than on a missing fact.

### They are worth MORE than the cbet family, not less

The obvious reading is that these are the cbet stats with a looser name, and
that is backwards. A continuation bet needs the previous street's aggressor
named. Preflop that aggressor comes from `ladder.replay`, which needs the
preflop money to reconcile AND a corroborated button — the two gates that
section 16.4 measured as the ceiling on everything, 164 hands of 1507. So
`cbet_f` and its three answers are withheld on every hand whose preflop did
not reconcile, even when the flop's own money reconciled perfectly.

`_any_bet` asks only that THIS street's commitments reconciled against the
difference of two pot captions and that its own round replayed. It still
needs the button, for the walk order, but it needs no preflop ladder and no
preflop reconciliation. Given that the preflop overshoot alone refuses about
38% of clean hands (section 17.7, `/overshoot.md`), that is the larger of
the two widenings; "every bettor rather than one" is the smaller.

So `fold_bet_f` should carry strictly more seat-hands than `fold_cbet_f`,
and the ratio between them is a free measurement of what the preflop gates
cost the postflop battery. `scripts/path_census.py` now reports both.

### Two questions, not one

Fold, call and raise to a bet share `fold_bet_<x>_opp`, for the reason the
cbet family shares its denominator: they are the three answers to one
question and they sum to the opportunity, so a reader sees where the rest of
the mass went instead of one share of it.

Facing a RAISE gets its own denominator. A seat that called a bet and then
faced a raise has been asked twice, and the two answers are different facts
about it — averaging them would describe neither. This is also why the
cbet family deliberately scores only decisions where `bettor == aggressor`:
a fold to a donk bet and a fold to a raise of the continuation bet are
different questions that were never in that denominator either.

### What is still blocked here, and why it is a different reason

`Bet <street>` and the aggression frequencies stay blocked on `CHECKS`, and
nothing in this section touches them. They need a check on a street NOBODY
bet, where the final level is zero, nothing is owed, and a seat that checked
is indistinguishable from one whose stack was never read. Every stat shipped
here requires a bet on the street by definition, so none of them rests on
that check — the same argument as section 20.

Synthetic tests only; no corpus in this container. Four cases in
`tests/test_post.py`, the load-bearing one being
`test_facing_a_bet_is_scored_with_no_preflop_aggressor_at_all`, which runs
the whole family with `aggressor=None` and asserts every cbet column comes
back None while these come back scored. That is the claim above, pinned.

## 22. AF comes off the replay, and only AFq was ever blocked on checks (2026-12-11)

Aggression factor, `(bets + raises) / calls`, is off the blocked list on
every street and preflop. Two different reasons were carrying it, and one of
them was simply wrong:

* **Preflop it was `COUNTS_BIAS`,** and that reason was correct about the
  channel it was describing. `cnt_<x>_bet`, `cnt_<x>_raise` and
  `cnt_<x>_call` count what the BADGE channel saw. A chip label is legible on
  about 13% of lit seat-frames, the three kinds are not under-detected at the
  same rate, and a ratio of three different lower bounds is skewed by an
  unknown factor rather than merely noisy. That is a real objection and it
  still stands against those columns.
* **Per street it was `CHECKS`,** which AF does not touch. AF has no check in
  either term. That was a mis-filed reason, in the same family as the three
  found in section 13.

What makes AF computable is that the replay's counts are not the badge
channel's. A street or a preflop round is READ only where the seats' falls
reconciled against the pot and `_closes` accounted for every chip. A missed
bet or a missed call therefore cannot survive into a round that was read:
the money would not add up and the round is refused. Inside a round that
passed, every raise and every call is witnessed, and the ratio over them is
exact arithmetic rather than a ratio of estimates.

New columns, filled only where the round was read: `af_p_agg` / `af_p_call`
in `db/ladder` and `af_{f,t,r}_agg` / `_call` in `db/post._af`.

### Zero and None mean different things here, and both appear

A seat in a round that was read gets `0` in both terms unless it raised or
called. That is a real zero: the seat was asked and stayed passive, which is
exactly the observation AF is a judgement about. A seat in a street the
replay REFUSED gets `None` in both, because nothing about it was observed.
Writing zero there would read as "was asked and stayed passive" on a street
nobody could read, and it would pull every passive player's AF toward zero
by exactly the hands the channel failed on. Two of the three new tests in
`tests/test_post.py` pin that distinction.

### A ratio is not a rate, and the page had no way to show one

`battery.Ratio` is a third display kind beside `Rate` and `Mean`. It exists
because the page formats a rate as a percentage, and an AF of 2.5 rendered
as "250%" reads as a bug rather than as a number. `Ratio.read` returns the
plain quotient to two decimals, with the DENOMINATOR as `n` — the calls,
which is also the right thing to judge the sample on, since the numerator
can be large while the denominator is two.

Its `min_n` is 30 and is a **stated judgement, not a derived one**. Every
other minimum in this file comes from a binomial interval (section 6), which
a ratio of two unbounded counts does not have. The note on the stat says so
rather than letting 30 look like it came from the same formula.

`Ratio` is also excluded from the positional breakdown, which takes
`kind == "rate"` only. That is the right default: nine AF cells off one
corpus would each rest on a handful of calls.

### AFq stays blocked, for a narrower and truer reason

AFq divides by checks as well, so it counts the one action a closed round
cannot witness: a check on a street NOBODY bet, where the final level is
zero, nothing is owed, and a seat that checked is indistinguishable from one
whose stack was never read. That is the same line section 20 drew for
check-raise and float, and it is now the ONLY thing standing behind an
aggression stat. `Bet <street>` stays blocked on the same check.

Synthetic tests only. 382 pass.

## 23. The rebuild lit the nine dark stats, and ten more came free (2026-12-12)

### 23.1 One gunzip, nine stats

§16.5 said a re-parsed recording was what exercised the replay. That was
stale and it cost nothing to find out: `pipeline.rebuild` re-runs everything
downstream of the frame, trajectory included, from the stored
`out/*.notes.jsonl.gz`. Thirteen artifacts rebuilt in about ten seconds each,
no video touched, and `path_census.py` over them:

    2489 hands -> 1379 clean -> 465 reconciled -> 196 through both gates
    of those 196: 159 replays CLOSED, 8 REFUSED, 29 had no trajectory

95% closure on the hands that pass the money and button gates, and every one
of the nine `PATH_ONLY` flags went from zero rows to a number:

    4Bet+          1 /    93     Fold to 3Bet    9 /  23
    Cold Call     36 /   393     Att to Steal   27 /  42
    Steal Success 12 /    27     Squeeze         4 / 139
    Fold BB/Steal 12 /    19     Fold SB/Steal  17 /  23
    AF Preflop   (counts, no denominator)

The 29 without a trajectory are the artifacts whose NOTES also predate it;
they fall back to the final-totals reading, as designed.

### 23.2 What the gates cost, measured on 13 recordings

    clean, positioned                 629 of 1379
    clean, commitments reconciled     465 of 1379
    both                              196

Reconciliation is still the top block and the button is still second, which
is §16.4's ordering unchanged. The `commitments._cap` overshoot fix cannot be
scored against the old number: that measurement was 10 recordings and 1507
hands, this is 13 and 2489, and the clean rate itself moved (43.5% -> 55.4%).
A before/after on one artifact is the only honest way to price `_cap` and it
has not been run.

### 23.3 Ten stats that were one line each off the same walk

Every one of these is the shape of one `paths.Decision`. No new evidence, no
new gate, no new attribution -- the replay already knew the answer and nobody
had asked. First numbers, same 13 recordings:

    Fold to Open      316 / 369    85.6%   widest denominator in the battery
    BB Defend          30 / 122    24.6%   vs ANY open, not just a steal
    SB Defend          27 / 123    22.0%
    Isolate            24 / 130    18.5%   raise over limpers -- NOT RFI
    Over-limp           8 / 130     6.2%   limp behind a limper
    Call 3Bet          18 /  92    19.6%
    Fold to 4Bet        1 /   1   100.0%   real, and no sample
    Fold to Squeeze     2 /   5    40.0%
    3Bet IP            17 / 376     4.5%
    3Bet OOP            6 / 265     2.3%
    open size        3.26 bb over 144
    3bet size       12.06 bb over  23
    3bet multiple    4.17 x   over  23

Two of them close holes the battery had rather than adding a column. RFI's
first-in window shuts at the first limp, so before `isolate` and `over_limp`
a limped pot produced no preflop decision at all past the first seat. And
`fold_rfi` is the denominator the whole family is measured against: 369
seat-hands where a seat was asked a plain "call, raise or fold" against one
raise, which is three times `cold_call`'s numerator and was not reported.

`p_3bet_ip + p_3bet_oop` is 641 against `p_3bet`'s 666: the difference is the
seat-hands read by the final-totals FALLBACK, which knows the rung but not
the order, so it cannot split them. That is the gap closing as artifacts are
re-parsed, not a bug.

### 23.4 RFI's wrong answer: fixed by the replay, refused in neither reading

The known bug -- an opener that gets 3bet and calls reads as a limper -- is
gone wherever the replay closes, because the trajectory shows the open and
the 3bet as two levels of one seat. `tests/test_paths` has pinned that since
the replay shipped; the rebuild is what made it true of the corpus.

Refusing the shape in the FALLBACK as well was tried and reverted. The
ambiguous shape is "one voluntary rung with company on it", and that is every
ordinary open-and-called hand, not just the open-3bet-call one -- voiding it
leaves only the opens nobody called, which is not a sample of anything. The
undercount stays bounded and counted by `open_from_timing` instead, and it
shrinks to nothing as every artifact gains a trajectory.

### 23.5 Still not measurable, and the reason is unchanged

AFq Preflop (divides by checks, and there are no checks preflop), and
anything needing action timing (v1.5). `relink` is also now the slow step in
an ingest rather than the parse: 21677 observations over 13 artifacts resolve
in 140 seconds, and it runs once per recording ingested.

## 24. The overshoot is a long tail, and three of its shapes are now dead (2026-12-12)

Measured over the 13 rebuilt artifacts, 2489 hands / 1379 clean. The money
gate is no longer the top block and that is worth saying first, because every
ranking above this one assumes it is:

    clean, commitments reconciled     673 of 1379   48.8%
    clean, positioned                 629 of 1379   45.6%
    both                              299

Reconciliation overtook the BUTTON when `_cap` shipped (§23.2 measured 465
against 629). The two gates are close to independent -- 629 x 673 / 1379 is
307 against an observed 299 -- so the binding constraint on the preflop
battery is now positioning, not money, and `both` is what either one moves.

### 24.1 What the residual is made of

`scripts/resid_census.py` over the same artifacts. The 706 clean hands that
fail split almost evenly, and the two halves are different faults:

    plain miss                   380   gap median  +4.30   324 under,  56 over
    cap found no fitting level   237   gap median -197.30  237 over
    3+ impossible seats          43    gap median -506.90   43 over
    no pot caption anywhere      43
    fewer than two frames         3

    OVER  (money > pot)  n=336  |gap| deciles  1.9  23.0  92.2 ... 585.9
    UNDER (money < pot)  n=324   gap  deciles  1.5   2.5   3.2 ...  36.2

The OVER half is the known one-buy-in fall and the cap already catches what
it can: with ORACLE knowledge of which seat to drop, only 28 of 336 reconcile
on dropping one seat and 48 on dropping two, so most of these hands have
several seats wrong at once and no single-seat repair will ever reach them.
Zeroing every impossible seat sends 209 of them UNDER by a median of 1.0 BB,
which is the finding §24.3 acts on: the capped seat did commit, and the list
of levels it could be put back to had no word for it.

The UNDER half is new and it is NOT a repairable misread. On 835 of 1119
dealt-seat-rows in these hands the stack series is FLAT -- the stack never
moves at all -- while the caption says the pot grew. Whole hands look like
this: six seats read 200.00, 199.30, 261.00, 38.50 for 36 frames each and the
flop caption says 7.70. Nothing was misread; the money simply is not in the
pixels this channel reads. 40 seat-rows were never read at all and 6 read
once, so unreadable plates are a few hands of it and not the story.

### 24.2 Two shapes measured and REFUTED, so they are not proposed again

**The dip and return.** The impossible amounts have a visible mechanism and
it is not seat turnover:

    199.30 x11   3.00 x2   199.30 x40      ->  charged 196.30, pot held 17

A stack reads true, dips to a small unrelated number for two to eleven
frames, and comes back. The dip is wider than the 3-wide median window so
`smooth` leaves it, and `monotone_keep` then latches its running floor onto
3.00 and discards every true read after it. 473 impossible seats over five
recordings, 418 of them with the first read as the series maximum.

Chips do not come back to a stack mid-street, so the return looks like proof
that the LOW read is the misread rather than the high ones after it, and the
repair looks obvious: drop a level that later reads rose above. It was built
three ways -- a rise confirmed by two later reads, a return to a level held
before the dip, and a corroboration requirement on the closing read to match
the one `_corroborated` puts on the opening read -- and every one of them
scored WORSE than doing nothing:

    base (monotone as shipped)                335 of 687 clean reconciled
    drop a level two later reads rose above   313
    corroborate the closing level             320
    both                                      287
    drop only a return to a level held before 333

The reason is that these seats were being capped to zero already and ended in
the same place, while the rules cost real falls elsewhere. The dip is a true
description of the overshoot and a dead end as a repair: the pot does not care
how the impossible number was made.

**The two witnesses read at different times.** The stacks are read over the
board-is-empty frames and the target comes from the flop's caption plateau, so
a seat whose chips left after the last preflop frame would be missed. Keeping
the first frames of the flop in the stack span -- nothing has acted on the new
street yet, so a stack there still reads its preflop level -- is worth 2 hands
in 687 at one extra frame and 3 at four. It is not the asymmetry.

### 24.3 What did pay: the cap's candidate list was built from the wrong series

`_cap` put an impossible seat back to a level from its TRAJECTORY, and the
trajectory is built from the filtered series -- so on exactly the seats that
need repairing it holds two levels, nothing and the impossible one, and
capping could only ever charge the seat zero. `_levels_seen` reads the levels
off the RAW series instead. A level the filter discarded is still a level the
frames showed, which is the standard the function already stated; nothing else
is widened, and the pot still has to pick one out uniquely.

    reconciled   673 -> 691 of 1379 clean
    both gates   299 -> 310

Taking the RUNGS the other seats stand on as candidates as well was measured
on the same artifacts and is worth the same 10 hands in 687 and no more, and
it breaks three tests that exist to forbid it: it puts a seat on a level
nothing ever read it at. Declined. Accepting a unique TOTAL rather than a
unique combination is worth six more and closes the pot while leaving two
answers to which seat paid, which is the one thing the replay cannot be
handed. Declined.

### 24.4 What to measure next, in this order

1. **The button, not the money.** It is the top block now and `both` is what
   every PATH_ONLY flag counts. 629 of 1379.
2. **The flat-stack UNDER hands.** 324 hands where the pot grew and no stack
   moved. Before any repair: is the caption right on them? A census of the
   caption series against the dead money on hands whose stacks are all flat
   says whether this is a caption fault or a span fault, and those want
   opposite fixes. Nothing should be built for it until that has run.

## 25. Gate C was refusing hands its own arithmetic could keep (2026-12-12)

Pot attribution stood at 393 of 1379 clean hands over the 13 rebuilt
artifacts, 28.5%, and the refusals were:

    nets do not conserve          321
    no rise beats the margin      280
    a dealt seat did not pair     257
    a rise bigger than the pot    126
    no pot caption                  2

Two of those four are now gone or smaller, and neither needed a detector.

### 25.1 The conservation bound was a one-seat bound on a nine-seat sum

`margin` is ONE seat's blind-phase ambiguity -- a big blind plus the ante plus
the read granularity -- and `_pair` was applying it to the SUM of up to nine
nets. That demanded nine independent uncertainties cancel exactly. Every dealt
seat posts the ante, so every seat's net is uncertain by the ante either way;
the two blinds carry their blind on top; and each net is a difference of two
reads, so each carries the granularity twice.

The corpus shows the shape of what that was refusing. Of the 321 hands, 261
sum POSITIVE and the deciles run

    1.4  2.2  3.0  4.0  6.0  9.1  15.4  31.7

against a bound of 1.3 BB. Per seat that is 0.2 to 1.0 BB, inside one blind.
A hump a few big blinds wide at eight and nine seats is an uncertainty nobody
allowed for, not a rebuy -- and the negative tail of these refusals sits at
-181 BB, which is what the check was written to catch and is nowhere near the
new bound. `pots.conserved` scales it with the seats paired.

    attributed   393 -> 504 of 1379 clean

### 25.2 The hole veto was answered better by the money

`_pair` refused any hand where a dealt seat's stack did not pair across the
boundary, on the grounds that the seat that did not pair could be the one that
won. True, and the arithmetic below it already says so, more precisely than
the veto did:

* if an unread seat had WON, the readable nets would sum the pot SHORT, and
  conservation refuses them;
* if it had LOST, they would sum that much LONG, and conservation refuses
  them too;
* what survives is a hand whose unread seats can be shown to have been in for
  nothing, which is what a seat that folded before putting chips in looks
  like -- and most seats fold.

So the veto is gone and the three checks do the work. A seat whose OCCUPANT
changed is in the same list for the same reason and gets the same treatment.
`tests/test_pots` pins both directions: the hole that leaves +5 BB unaccounted
is still refused, by the check that can name the reason, and the hole the rest
of the table accounts for is attributed with the hole recorded in the basis.

    attributed   504 -> 589 of 1379 clean   (28.5% -> 42.7% overall)

### 25.3 What the money tab gets out of it

The flags were already built (`db/stats._won`, the battery's Money tab); what
they lacked was hands. Over the same 13 recordings, before and after:

    won_hand     397 / 3369  ->  599 / 4949      +47% denominator
    won_sd        65 /  112  ->  136 /  262     +134%
    won_wsf      216 /  588  ->  334 /  897      +53%

W$SD was the one that could not be quoted at all at 112 showdowns across
thirteen recordings; at 262 it is still thin and is now at least the right
order. The pooled mean of `amount_won` is -0.055 BB a seat-hand before and
+0.001 after, and NEITHER is evidence of anything: with nets whose spread is
tens of big blinds the standard error on 4949 rows is about 0.14, so both
readings are the zero that conservation requires. It is a check that passed,
not a bias that was fixed.

### 25.4 Still refused, and the reason is real

`no rise beats the margin` is now the largest refusal at 362. Those are hands
whose whole pot is smaller than one big blind of blind-phase ambiguity -- a
walked big blind, mostly -- and the only fix is a corroborated button per seat
so the blind can be subtracted rather than bounded. That is the same button
§24 names as the top block, which is now two stats families waiting on one
measurement.

## 26. Six more off the same walk: the postflop set nobody had to detect (2026-12-12)

Six stats, one new stored number between them, and no new detector. Each one
is a shape of decision the street replay (`db/paths.read`, run per street by
`db/post.flags`) was already producing and nothing was reading.

    Fold to Check Raise   f/t/r   db/post._fold_to_it
    Probe                 t/r     db/post._after_a_checked_street
    Delayed CBet          t/r     db/post._after_a_checked_street
    <street> bet size     f/t/r   db/post._sizing
    3Bet vs Steal         preflop db/ladder._from_path

### 26.1 Fold to a check-raise is not a slice of Fold to Raise

`fold_raise_<x>` counts a seat folding with two or more raises standing,
whoever made them. Being check-raised is a narrower and more informative
spot: the raise came from a seat that had CHECKED to this bet and could have
bet itself, which is the read players actually act on, and it is not the same
as being raised after a donk bet or inside a reopened pot.

The replay already names it. `_check_raise` finds the check-raiser; the seat
answering is the one whose bet that raise went over, which is
`path.raisers[d.raises_standing - 1]` -- the raise below it on the list is the
one it answered -- and the answer is that seat's next turn. No opportunity is
recorded where there is no next turn.

The check in it is witnessed on exactly the argument section 20 makes: a
check-raise requires a bet by definition, so neither this nor its denominator
ever rests on the one check a closed street cannot see.

### 26.2 Probe and delayed CBet partition one street

Both ask what happens on a street after a street NOBODY bet, which is why
they ship together and why both are withheld unless the PREVIOUS street was
read. Whether it was checked through is the condition the stats are about;
guessing it from a street that was refused would be guessing the stat.

    delayed cbet   the standing aggressor, asked with nobody having bet,
                   bets the street after checking the last one
    probe          any other seat doing the same

They partition the seats asked at `raises_standing == 0`, so the two
denominators sum to the street's openers and neither double-counts the other.
Both need the aggressor NAMED: with none there is no declined continuation
bet to probe at, only a street nobody bet, and the opportunity is withheld.

Delayed CBet is a subset of `cbet_<x>` -- the carry rule already credits the
aggressor's turn on a checked-through street -- split out because players
quote it on its own and because the carried case and the bet-again case are
different decisions.

Position is deliberately not in either definition, as it is not in PT4's: the
one thing the stat needs from the order, that nobody has bet yet when the
seat is asked, is `raises_standing` itself. This is the opposite call from the
float (section 20), where the strict clause about who acted first is what
separates a float from a lead-out -- there, position is the definition.

### 26.3 Bet sizing needed one number kept, not read

`commitments.reconstruct_streets` read each street's opening pot caption to
bound the street, used it, and threw it away. It now keeps it as `pot_base`,
and that is the whole change: a bet as a share of the pot is

    100 * (the level the trajectory already holds) / (that caption)

Only the street's FIRST bet is sized, and that is what makes the denominator
exact rather than modelled: a seat asked with no raise standing faces a pot
holding the earlier streets and nothing else, so the pot before the bet IS
the opening caption. A later raise would need the chips put in since -- the
replay knows them, but raise-sizing is a different stat and is not claimed.

`bet_size_<x>` is NULL on every artifact built before `pot_base` was kept, so
a `pipeline.rebuild` is what fills it. That is a gunzip per recording and no
CV (section 23), which is the reason this was worth storing rather than
re-deriving from a chain of captions.

### 26.4 3Bet vs Steal asked nothing new of the replay

The steal family already names the stealer: a steal is a first-in open from
the cutoff, the button or the small blind, and it is the raise that put
`raises_standing` at one. So 3betting it is the plain 3bet decision with the
denominator restricted to those opens, and it needs no gate the 3bet column
does not already pass. A raise over a steal somebody has already called is
counted here too -- the open being a steal is a fact about the opener and does
not stop being one when a caller arrives -- and `squeeze` is where that shape
is told apart.

Every rate in the battery is already split by position (section 19's
`_positions`), so "fold to a 3bet by position" needed no column: it is
`fold_3bet` in the positional table, greyed out per bucket until its sample
clears `min_n`.

### 26.5 What is left blocked, and the reason is now one sentence

`Bet <street>` and `AFq` only. Both divide by streets NOBODY bet, where the
final level is zero, nothing is owed, and a seat that checked is
indistinguishable from one whose stack was never read. The battery's old
blanket reason ("checks are the worst-detected action there is") was written
against the badge channel and is gone; `battery.UNBET_CHECKS` replaces it and
says which check is the problem. Inter-action timing is still v1.5.

NOT MEASURED ON FOOTAGE. There is no corpus in this container; the six are
pinned by synthetic hand shapes in `tests/test_post.py` and
`tests/test_paths.py`, and `scripts/path_census.py` reports all of them, so
one rebuild plus one census says what they land on.
## 27. The battery against a human: 70 agreed, 2 wrong, and the fix is upstream (2026-12-12)

`truth_compare.py` compares board, actions and names and deliberately nothing
derived, so that one fault is not reported twice. Right rule, and it left the
nineteen flags of §23 checked against nothing but their own arithmetic.
`scripts/truth_stats.py` closes that without breaking the rule: it derives the
expected flags FROM THE TRUTH TRANSCRIPT by the definitions in §5.1 and §5.2
and reads neither `db/paths.py` nor `db/stats.py`, so two independent
implementations of one definition are being made to agree.

    TOTAL  agreed 70   missing 44   WRONG 2        over 2 checked hands

**Two hands.** No percentage is printed anywhere and none should be quoted.
What two hands can do is find a defect, and they did.

### 27.1 What agreed

One of the two hands carries a full three-bet pot -- open to 3, three-bet to
11 from the cutoff, call -- and the parse has the whole sequence, with the
amounts, and every flag on it:

    call_3bet 2/2   fold_3bet 2/2   p_3bet 4/4   p_3bet_ip 1/1
    p_3bet_size 1/1 p_3bet_mult 1/1 p_4bet 8/8   cold_call 4/4
    fold_rfi 4/4    rfi 6/6         pfr 16/16    limp 6/6   open_size 1/1

That is the first independent evidence that the §23 battery computes what it
claims. `p_3bet_ip` agreeing matters more than its count suggests: in/out of
position is the one thing in that family with no arithmetic check behind it.

The 44 `missing` are the gate ladder working. The second hand's commitments do
not reconcile and its button is refused, so it scores NOBODY -- which is why
the steal family, both defend flags and `steal_success` have no reading at
all, even though the hand IS a button steal folded out by both blinds. That is
§24's ordering again, on a hand a person checked by eye.

### 27.2 The defect: a seat recorded calling less than the level owed

Both wrong flags are `vpip`, on the second hand, and both come from one
upstream fault. Two seats that had FOLDED were each recorded calling -- 1.0
and 1.7 BB against 3.5 owed -- and VPIP reads a voluntary action, so both
scored 1 where the person saw a fold. The parse's own transcript contains the
contradiction: `s0 fold` ... `s0 call 1.0`.

A call MATCHES the level owed, so the classifier's `total <= to_match + EPS`
is wrong in one direction: it takes any amount at or UNDER the level as a
call, however far under. The obvious repair is the mirror of the table-stakes
ceiling -- reject a call short of `to_match` unless it is an all-in.

**That repair is REFUTED, and by a wide margin.** Over the 13 artifacts it
rejects 596 preflop calls, a quarter of them all, and VPIP's numerator falls
2907 -> 2645. The rejected amounts are not the suspect ones:

    the amount     deciles  2.0  3.0  3.0  3.0  5.0  6.0  8.0  13.0  32.0
    the level owed deciles  5.0  6.0 12.0 18.0 23.2 40.0 106.3 203.0 225.9
    2442 of 6490 vetoes have more than 50 BB owed

The calls are ordinary poker numbers and `to_match` is the absurd one -- a
third of the time it is larger than a whole stack. So the veto throws away a
real 3 BB call because a phantom 200 BB raise says 200 is owed, which is
exactly the rule §this codebase already knows: the LARGEST amount is blamed
for the money, not the newest
(`tests/test_actions.test_the_largest_amount_is_blamed_for_the_money_not_the_newest`
pins the 1 BB corner of it; this is the whole of it).

So the defect is real and the fix is not here. It is upstream, on whatever
produces a `to_match` of 200 BB, and `to_match` has to be made trustworthy
before anything downstream is allowed to reason from it.

### 27.3 Also not the fix: absorbing folds, on this evidence

The seats in §27.2 could act after folding because `folded.discard` lets a
plate that reads live again put a seat back in the hand. Making the fold
absorbing is the obvious answer and it would fix that hand. It would also
break the other one: there the parse emits a PHANTOM fold for seat 7 before
the betting has reached it, and seat 7 then really does open to 3 and call 11
-- both of which an absorbing fold would discard, losing a correct RFI and a
correct call-three-bet. One hand each way is not a measurement. Whoever picks
this up should score it with `scripts/truth_stats.py` over more checked hands,
not reason about it.

### 27.4 The cheapest thing anyone can do for this project

Check hands on the review page. Every number in this document except §26 is
the parser marking its own homework, and two hands were enough to find a
defect that eight sections of self-consistency had missed.
## 28. The greedy pass, the queue, and the order a hand came in (2026-12-12)

Asked for: the hero's own statistics page (already shipped, section 19 --
`/me`, `railbird/db/hero.py`, nothing to add), that ingest record hand order
and action order, and that ingest survive 50+ recordings rather than the 23 it
has seen. This work landed beside the batch and `_reconcile` work above, which
did the same two things first and on real footage (`railbird ingest` deferring
the corpus pass, and the remembered refusals in the second pass); what follows
is what is left after merging with it.

### 28.1 The GREEDY pass was quadratic too

Section 24's companion work fixed `_reconcile`, which was 92% of resolution on
the real corpus. The first pass -- the greedy one that assigns each
observation to a group -- still scanned every group for every observation,
scored the observation against every DISTINCT name the group held, and asked
its same-session veto by searching a flat set of every (session, seat) pair
the group had ever occupied.

Two indexes, both pure caches:

  * the veto is a session -> seats dict, so it is a lookup rather than a
    search whose cost grows with the group's own size -- and a group is every
    hand a regular was ever seen in;
  * one score per (name, group) pair instead of one per observation, with a
    version counter per group so an entry computed before the group gained a
    spelling is recognised as stale rather than swept. The OCR error is
    systematic per seat (section 12), so a seat-session reads as a handful of
    distinct strings over hundreds of hands and nearly every observation asks
    a question already answered.

MEASURED on a synthetic corpus built to the shape this one has (120 hands a
recording, 4 table sessions each, 6 opponents a session fixed in their seats,
24 new opponents per recording, reads damaged by confusion pairs and
systematic per seat). Resolution, with `_reconcile` already fixed:

    recordings   observations   players   before    after
            16         13,440       245     3.7s     2.9s
            32         26,880       479    12.6s     8.4s
            50         42,000       751    34.2s    21.4s

Every cluster is bit-identical at every size -- same names, same ids, same
hands -- and `test_resolution_indexes_do_not_change_a_single_cluster` pins it
against a reference implementation of BOTH passes written from the rules, as
distinct from the test above it, which swaps `_reconcile` out and so cannot
exercise the greedy pass at all.

REJECTED, and worth not rebuilding: difflib's own `quick_ratio` /
`real_quick_ratio` as a prefilter. They are admissible upper bounds on
`ratio()`, so skipping a pair whose bound is below the merge threshold cannot
change an answer -- and it was 45% SLOWER (47.4s against 32.7s at 50
recordings), because `_ratio` is already memoised and the bound costs more
than the cache hit it saves. The matcher was never the bottleneck; the number
of python-level comparisons was.

### 28.2 A batch queued from the browser also pays once

`railbird ingest` defers the corpus pass and calls it at the end, and that is
section 24's companion work. A batch queued from the Ingest page had no such
owner, so `jobs.run` still paid per file. Its `reload_corpus` default is now
None, which asks the queue: a job with others still pending or running behind
it defers, and the last one standing pays -- the only pass whose answer
survives, since it reads every artifact in `out/` and supersedes each earlier
one.

Two edges that lost the pass entirely, both now covered from `run`'s
`finally`: a job that FAILED never reached it, and a job that deferred to one
that has since gone. And `load_players` grew `replace_aliases=False` for the
mid-batch loads, because its clear is global by design -- a partial call with
the clear on deletes the consensus aliases of every recording it was not
given, which mid-batch is all the earlier ones.

### 28.3 Hand order and action order

Both were already captured, and one of them was not written down.

ACTION order is `actions.seq`, total over the HAND rather than per street (the
primary key is (hand, street, seq), so a seq that restarted per street would
keep every row and lose only the order), plus `order` on every action saying
whether that place was witnessed, inferred, ambiguous or deduced -- section 11
and `model.Action` carry the measured accuracy of each.
`test_action_order_is_total_over_the_hand_and_carries_its_provenance` pins both
invariants.

HAND order was implicit: hands come out of the tracker in the order they were
played, and two readings take that adjacency on trust -- `pots.attribute`
reads a hand's payout off the NEXT hand's opening stacks (section 15) and
`_audit_buttons` checks a button against the PREVIOUS hand's. Neither could
state the order it relied on. `Hand.hand_no` records it, counting from 1
within the table session, written in `tracker.build_hands` before anything
downstream can re-sort: it is in the artifact, in `hands.hand_no`, in the hand
API and at the head of the rendered hand. NULL on an artifact parsed before
today, like every other column added since.


---

## 29. The button gate was one spurious boundary counted twice (2026-12-12)

The button is the top gate. Re-measured on the 13 rebuilt recordings after
§25 landed, the money reconciled on 691 of 1379 clean hands while only 629
were positioned -- so the ordering §16.4 and §23.2 both assume is stale, and
the disc rather than the money is what blocks every positional and preflop
stat. The two gates are near independent (629 x 691 / 1379 = 315 against an
observed 310), so `both`, which every PATH_ONLY flag counts, moves on either
one. This section is what refuses those buttons, and it is one fault with one
shape.

### 29.1 The census: nine hands in ten that lose a position lose it to a neighbour

`stats.ring` has six ways to refuse. Over 22 artifacts, 2439 clean hands:

    POSITIONED                                   1083
    neighbours contradict the button             1056
    button on a seat that was not dealt in        255
    more dealt than the table has chairs           34
    fewer than three dealt                         11

So it is not a reading problem at all. The disc is READ on 2184 of 2439 clean
hands and read onto a dealt seat; what loses 1056 of them is
`tracker._audit_buttons`, the adjacency rule that says the button advances
exactly one occupied seat per hand and never stands still.

And the pairs it judges mostly agree. Of 3746 adjacent pairs, 1898 step by
exactly one and 893 do not move at all -- and a zero step flags BOTH members,
the fragment for sharing a button with its neighbour and the neighbour for the
same reason. One spurious boundary costs two hands.

### 29.2 The zero steps are one hand cut in two, and the board says so

Sorting the 893 by what the two records show on the felt:

    A has no board, B has one (cut inside preflop)      378
    both boards empty                                   268
    A's board is longer than B's                        112
    boards CONFLICT -- two real hands, one misread       94
    B's board EXTENDS A's (cut after the flop)           32
    same board                                            9

Only 94 of 893 are what the audit assumes: two real consecutive hands with a
misread disc. In the rest the board either never contradicts the earlier
record or picks up exactly where it left off, which is one hand's board, not
two.

### 29.3 The repair: rejoin them, do not refuse them

`tracker._rejoin_one_hand` reads the same contradiction the other way round.
Two adjacent records on the same disc cannot be two hands, so they are one
hand cut in two, and the repair is to put the frames back in one group and
rebuild the record from them.

This is NOT the rejoin §10 rejected. That one moved BUTTONS to make room for
slivers and was caught overruling unanimous per-frame reads on 10 of its 15
changes. This moves no read at all: it regroups frames before any record is
built, which is what the boundary should have produced in the first place.

Two guards, each a rule rather than a threshold:

- **The board may not un-deal cards.** The earlier record's board must be a
  PREFIX of the later record's. A fresh deal brings a fresh flop, so two
  records whose boards disagree are two hands and one disc is misread; those
  stay split and the audit refuses them exactly as before. The direction is
  not symmetric, and the first draft had it symmetric and was wrong: a record
  showing LESS board than the one before it is not the same hand continuing.
- **The joined span may hold at most one deal.** A hand is dealt once. A disc
  that reads one seat across a whole orbit -- stuck, or dark and carried --
  would otherwise swallow the orbit, which is the chaining that kept the §10
  rejoin out of the tree.

### 29.4 Measured on the corpus, both gates, before and after

22 artifacts rebuilt from their stored notes at 8 fps, no video:

                                  before   after
    hand records                       5213    4771
    records witnessing no action        928     736
    clean                              2439    2193
    the audit refuses the button       1147     728
    POSITIONED                         1083    1267
    money reconciles                   1189    1040
    BOTH GATES                          530     620

442 records are rejoined, the audit's refusals fall by 419, and positioned
hands rise from 44% of clean hands to 58%. The number that matters to the
battery is the last line: hands passing both gates, which is what every
PATH_ONLY flag counts, go from 530 to 620 -- 22% of clean hands to 28%.

Records witnessing no action fall by 192 on the way, which is the same fault
seen from the other side: a sliver that saw nothing is half of a hand whose
other half saw everything.

### 29.5 The guard was chosen by measurement, and the loose one scored better

Dropping the one-deal guard scores HIGHER on the gate and is still not what
shipped. On four recordings:

               records  positioned  money  both gates  records with 2 deals
    off            400         126    122          59                    41
    one deal <= 1  365         147    113          68                    41
    no guard       335         162    100          74                    62

The loose form buys six more hands through both gates and makes 21 records
that hold two deals, which is two hands in one record -- the exact fault
`_validity` has a rule against. The project's standing rule is to refuse a
hand rather than guess at it, so the guard stays, and the claim it earns is
exact: the rejoin never produces a record holding a second deal, 41 before and
41 after.

### 29.6 The money went DOWN, and that is worth knowing

Reconciled hands fall while positioned hands rise. The likely reason is already written
down in `tracker._validity`: a record that opens on a fresh pot and witnesses nothing
reconciles TRIVIALLY -- every commitment is zero, the caption shows the dead
money, and the sum agrees. Those fragments are exactly what the rejoin
absorbs, so some of the reconciliations it costs were never evidence about a
hand. Not measured, and nobody should quote it as fact; what IS measured is
that the hands passing BOTH gates, which is what every PATH_ONLY flag needs,
went up.

## 30. The check nobody could witness, now witnessed (2026-12-12)

AFq and `Bet <street>` were the last two stats on the postflop blocked list,
and the reason given in section 26.5 was one sentence long: both divide by
streets NOBODY bet, where the final level is zero, nothing is owed, and a seat
that checked is indistinguishable from one whose stack was never read.

That sentence is a statement about ARITHMETIC, and it is still true. What it
is not is a statement about the pixels. A check leaves three marks on the felt
and the money channel was reading none of them:

  * GG paints an action pill over the seat, and the pill is AMBER for the
    passive family -- check, call or post (`seats.CLASS_PASSIVE`). On a round
    nobody bet there is nothing to call and nothing to post, so amber can only
    be a check. The COLOUR is what matters: the word reaches the badge matcher
    on about 60% of badge reads while the colour survives the rounded border
    that ruins it, which is why `seats.SeatRead` has carried `action_class`
    separately all along.
  * the seat is still holding cards, which the presence channel already reads.
  * no money moves, which is the one thing the money channel DID see -- and
    could not tell from not looking.

So the witness is the third of those put beside the first: a seat that was
READ repeatedly and never fell, or one with an amber pill over it, having been
seen holding cards. `commitments.witnessed_checks` records it per round on
`Commitments.checks`, and it is not an inference from the money -- it is the
observation whose ABSENCE was the whole problem.

### 30.1 What it is gated on, and what it refuses

Four things, each forced:

  * **cards seen.** A seat never seen holding cards did not check. A seat seen
    WITHOUT cards before the last frame it was seen with them was gone while
    the betting ran, and is refused. Trailing `has_cards` False reads are
    ignored on purpose: the river span runs to the muck and the sweep, so
    vetoing on one would cost every river witness.
  * **chips behind.** A flat stack at zero is a seat all-in from an earlier
    street. It has no turn and checks nothing, and counting it would put an
    action in the denominator that the seat was never offered.
  * **two reads, filtered the same way.** `_flat` runs the same spike filter
    and monotone walk `_street` runs before it will measure a fall, so the two
    cannot disagree about whether a seat put money in.
  * **the round, not the hand.** The witness is per `Commitments`, so preflop
    and each street carry their own.

Where it was not made, `af_<x>_check` is None and AFq goes UNOBSERVED for that
seat-street -- counted beside the rate, never scored as a passive action. A
denominator short by exactly the seats nobody read would bias AFq upward for
every player, which is worse than not having the number.

`Bet <street>` takes the same gate and only for the ZEROES. A seat that bet is
witnessed by its own money; a seat that did not bet is a seat that checked. So
the 1s were never in doubt and only the 0s were, which is the shape of error
that would have made the rate read far too high.

### 30.2 Measured on 22 recordings, 4771 hands

One `check_census.py` over the stored notes, rebuilt with no video:

    unbet seat-rounds                   3295
      witnessed by both                 1112
      witnessed by the money alone      1609
      witnessed by the BADGE alone        86
      not witnessed                      488   (14.8%)

85.2% coverage, and the split is worth reading twice: the money basis carries
it. The badge adds 86 seat-rounds nothing else could witness -- 2.6% of the
total, real but small -- which is the opposite of what the badge channel's
reputation would suggest and is explained by what each channel is good at. A
stack is painted continuously; a pill lasts about a second. On a round where
nobody acts for long, the stack is the better witness, and the pill only helps
where the stack text was unreadable.

What the two stats land on:

    AFq Preflop   12.7% over 6294 actions, 6003 seat-hands, 0 unobserved
    AFq postflop  12.3% over 2656 actions, 2352 seat-streets, 207 unobserved
    Bet           15.3% over 2116 opportunities

AFq Preflop needs the witness almost never, and the reason is the blinds: the
preflop caption is an ABSOLUTE reading of a non-zero pot rather than a
difference of two, so a blind that raised and went unread leaves the sum short
of the caption and the hand never reconciles. Every preflop check is therefore
witnessed by arithmetic. The one exception is a WALK -- nobody enters, the
caption is just the dead money -- and a walk produces no stack fall for
anybody, so there is no trajectory, the replay never runs and the hand is not
scored at all. The guard in `ladder._witness` stands for the frames that do
catch such a check; nothing in this corpus needed it.

### 30.3 The number is a FLOOR, and the reason is the read rate

This is the finding that came out of the measurement rather than the one it was
looking for, and it belongs on the page rather than in a commit message.
Of the streets this corpus holds, split by whether anybody bet:

                    read      refused    read rate
    bet streets      651        1020        39.0%
    unbet streets   1574         331        82.6%

A bet is one more stack fall to get right, and a missed one refuses the street.
So the streets that survive the gate over-represent the CHECKED ones by about
two to one, and any rate whose numerator lives on bet streets while its
denominator spans both is pulled down by the mix. Correcting crudely for the
read rate puts postflop AFq near 19% rather than 12.3%.

AF is immune and the contrast is the clearest way to see the effect: both of
AF's terms live on bet streets, so the mix cancels out of the ratio. AFq's
does not. Worse, it is not a uniform scale factor -- it is the player's OWN
betting that makes a street hard to read, so AFq is depressed furthest for
exactly the aggressive players the stat exists to find.

Both new stats therefore ship with `battery.MIX_BIAS` on them, saying this in
the page's own words. The fix is upstream, in the street channel's
reconciliation rate, and it is now the highest-value thing left in the
postflop battery: it does not add a stat, it corrects three of them and
roughly doubles the sample under every one.

### 30.4 One guard relaxed, deliberately

`tests/test_opponents.py` asserted that every tab carries something blocked.
The three street tabs now carry nothing, which is a true state rather than a
claim that the whole battery works, so the assertion is now that SOMETHING is
blocked somewhere -- the rake is not painted on the felt and never will be.
Still blocked, in full: the rake, and inter-action timing, which is v1.5.

436 tests pass. The two stats are pinned by synthetic hand shapes in
`tests/test_post.py` and `tests/test_paths.py`, the witness itself by eight
cases in `tests/test_commitments.py`, and the coverage above is from footage.

## 31. Only perfectly clean hands count, and what that costs (2026-12-12)

DECIDED by the user: a hand carrying ANY flag counts in NO statistic.
`tracker.DEMOTES` is now the whole of `BREAKS`, so the five tags that used to
record without demoting -- CARDS, IDENTITY, HERO, OUTCOME, POSITION -- take a
hand out of every denominator. Nothing downstream moved: every stat in
`db/battery.py`, `db/queries.py` and `db/hero.py` already funnels through
`WHERE h.validity = 'ok'`, and the hand browser reads the same column, so the
page and the stats now agree about which hands count.

The per-stat gates are deliberately NOT folded into this. Money reconciling, a
corroborated button and a known pot winner are asked per stat, on top of a hand
that is already clean. A hand with no flag whose money does not reconcile still
counts toward VPIP. The user confirmed that split.

The POSITION tag was queried on the grounds that it duplicates the per-stat
button gate, and it does not: it fires only where the button read
CONTRADICTS its neighbours (not one seat on from the hand before, not one
seat before the hand after). A hand whose button was merely never corroborated
carries no flag at all. So it demotes, because the alternative is scoring a
hand whose button we know to be misread.

### 31.1 The census (`scripts/clean_census.py`, 22 artifacts, 5169 hands)

Measured mid-ingest -- an 11-recording run was writing into `out/` at the
time -- so these are a snapshot and not a settled corpus. Hands with
`validity = 'invalid'` are excluded throughout.

    clean under the old rule (record/actions demote)   2439
    clean under the new rule (any fault demotes)        404   (7.8%)
    hands the new rule removes from every stat         2035

Per fault, counted per hand. `sole` is the number of hands carrying ONLY that
fault family, which is the ranking that matters: fix one of those and the hand
turns clean on its own.

     hands   sole  breaks     fault
      2091    489  outcome    N players still holding cards, no showdown
      1948    234  position   button not one seat on from its neighbours
      1453    193  actions    hand ends after the observed span
      1445    116  actions    hand begins before the observed span
      1037    194  cards      only one of two hole cards read
       882      2  actions    no action of any kind was observed
       546      9  identity   seats present but unreadable
       313     14  actions    board shows N cards, which no street deals
       224     24  actions    button seat never read
       175      6  hero       hero seat never read
       163     11  record     the button settles in N places
       128     21  record     card read in two places at once
        91      0  outcome    plate never read, outcome unknown

### 31.2 What to unflag next, in the order the numbers put it

1. **The record never shows the hand ending (489 sole hands).** The largest
   single block, and it had not been named as a target before. Three causes
   are already known to be mixed into it (section 9): genuine fragments,
   boards never read at all, and plates that never dim. They want separating
   before anything is tuned -- a plate that stays lit is a seats.py fault, a
   board never read is a cards.py fault, and a fragment is a boundary fault.
2. **The button does not march one seat per hand (234 sole).** Already the
   known top gate; section 29's rejoin is pointed at it and this is the
   measurement of what is left.
3. **One of two hole cards read (194 sole).** Pure cards.py, and the only
   item on this list that costs nothing but the read itself.
4. **The hand runs past an edge of the observed span (193 + 116 sole).** Part
   of this is irreducible -- a recording starts and stops mid-hand -- but 309
   sole hands is far more than two per recording, so most of it is a span that
   was cut short rather than a video that was.

Note that the four families overlap heavily: 2035 hands drop, while the
columns above sum far past that. Clearing any one of them moves the clean
count by much more than its `sole` figure suggests.

## 32. A hand's ending is in the next record (2026-12-13)

Section 31 ranked the no-showdown fault -- "N players still holding cards with
no showdown" -- as the biggest single block on the clean-hand count: 2091
hands, 489 of them carrying nothing else. It is now 32 hands, and the clean
count went **404 of 5169 (7.8%) -> 1025 of 5010 (20.5%)**, two and a half
times the scoring sample, off the same footage with no re-parse.

It was mostly asking the wrong question. `hand_boundaries` places a boundary
on the FIRST frame of the run of empty felt, because a hand begins when the
previous hand's board is swept. So the frames that show the felt clear and the
plates go dark are always the NEXT record's opening frames, never the hand's
own: a hand that concluded perfectly ends its own record with the board still
up and two plates still lit, which is exactly what this fault was reading as
"stopped watching early". The same mistake the settled-button count made
before it was taught to start at the deal, and the same repair -- look past
the record's own edge (`tracker._after`).

### 32.1 Three measured steps, and what each was worth

Every number here is a replay of the stored `out/*.notes.jsonl.gz` over 23
recordings, about five minutes a run, no video and no re-parse
(`scripts/ending_census.py`; docs/stats.md 23 is why that is the layer to
reach for).

    rule                                   fault   clean        of ~5000
    (none -- as section 31 measured it)      1700     404  (7.8%)
    felt swept after the record, board>0     1294     620  (12.4%)
    + button moved or cards dealt after        32    1025  (20.5%)

The first step was worth far less than it looked: of 1700 faulted hands only
218 had a felt that visibly cleared, and 104 of those had never read a board
at all -- empty felt is what a preflop hand looks like from start to finish,
so "the felt is empty afterwards" is trivially true there and witnesses
nothing. The sweep has to be a CHANGE: cards on the felt at the record's end,
none shortly after. That guard is why the rule clears ~200 hands rather than
~300 of which a third would be cleared on no evidence.

The second step is where the bucket was: 962 of the remaining 1294 were
boardless records, median 158 frames. Two signals can speak for those, and
both are rules of the game rather than detectors:

    the button MOVED   it advances exactly once per hand, so a button settled
                       somewhere else after this record means a new hand is
                       underway and this one is over.   831 of 962
    cards were DEALT   plates light on a deal, and a hand begins when cards
                       go out, so the one before it ended.   116 more
    neither                                                   15

Both are read over a settling window, not off one frame: `_stable_buttons`
with BUTTON_HOLD_S for the button, PRESENCE_MIN_FRAMES for the rise in lit
plates. A flicker is not an ending. And a half-hand is not cleared by any of
this -- where a record is the first part of a split, what arrives in the
window is more of the same hand.

### 32.2 What the fault MEANS now, and what it must not say

The sweep, the button and the deal all witness that the HAND ended. None of
them witnesses that the board was three cards when it did, because a stalled
read looks exactly like a hand that ended on the flop. So presence keeps the
conservative answer -- `unconcluded` is unchanged and still truncates it, so a
later street is None and not "never came" -- and `closed` stays on
`unconcluded` too. The recovered hands count in VPIP and PFR, which never
asked about the turn, and contribute None rather than a fabricated 0 to Saw
Turn, Fold Turn and WTSD. Writing False there is the bias CLAUDE.md's
occlusion rule exists to stop, and it is the whole reason the OUTCOME tag was
introduced.

`_validity` therefore takes `showed_ending` from `_hand` rather than
recomputing it. A caller with no frames beside the record -- a synthetic hand,
or one read back off an artifact -- gets the conservative answer, which is
what every caller got before.

### 32.3 The result worth acting on: 1262 faults bought 405 clean hands

Two out of three hands freed from this fault are still held back by something
else. That is not a disappointment, it is the next instruction: the clean
count is no longer gated on endings, and whatever those hands are now stuck on
is the top of the ranking. `scripts/clean_census.py` takes `*.notes.jsonl.gz`
as well as a folder for exactly this -- given notes it REPLAYS them, so the
per-fault and sole-reason ranking is of the code in the checkout rather than
of the parser that wrote the artifacts. Rank first, then repair.

## 33. The "[9]" that cost a quarter of every recording (2026-12-13)

### 33.1 The symptom nobody had looked at

A table session is one sitting at one table and should run for dozens of
hands. The corpus held 1618 of them across 23 recordings, **1075 holding
exactly one hand** -- and not one of those hands was clean, because a lone
hand has no neighbour to corroborate its button (section 29). Another 785
hands sat in two- and three-hand fragments and gave up 18 clean between them.
Over half the sessions in the corpus were fiction.

    session length   sessions   hands   clean hands
    1 hand               1075    1075             0
    2-3                   347     785            18
    4-10                  131     719            83
    11+                    65    2431           536

### 33.2 The cause, and it is not the OCR

On the worst recording, 17328 of 67761 window reads -- 26% -- carried no
TableId. Their stored title text:

    9102  'NLHA Red 12 - $0.10 / $0.25 '
    5213  'NLHA Red 04 - $0.10 / $0.25 '
    1746  'NLHA Red 15 - $0.10 / $0.25 '
     648  ''

The text is PERFECT. `TITLE_RE` required the `[N]` group, and with five or six
tables tiled the window is ~620px wide, the title strip stops at the window
edge, and the line is cut after the blinds. So the table lost its name,
vanished from its session, and `SESSION_GAP_S` started a new one three seconds
later: 188 gap-splits, 203 sessions for 16 real tables, 174 of them one hand
long.

`[N]` is not part of a table's identity and `TableId.key()` has excluded it
since it was measured moving while a table is open. The parser was refusing
titles for a field it then threw away.

### 33.3 The fix: three votes and a re-read

1. **The bracket is optional** (`railbird/title.py`). The price, refused where
   it shows: a line cut MID-number now parses, and "$0.10 / $0" divided two
   recordings' hands by a big blind of zero. A blind of zero or a bb under the
   sb is refused at the point a TableId is minted.
2. **The ante is voted** (`tracker._canonical_antes`). The ante IS in the key,
   so a cut read (ante None) and a full read (ante 0.05) are two tables and
   the fragmentation comes straight back. The table states its own ante in
   every frame wide enough to show it; the cut reads take the commonest
   answer, keyed on game/pool/number/blinds, which cannot fuse two tables.
3. **The game name is voted** (`tracker._canonical_games`), the same vote
   `_canonical_pools` already ran on the pool: one recording read "WNLHA" for
   "NLHA" on 574 window reads, plus "NUHA" and "NCHA".
4. **The replay re-reads stored title text** (`replay._retitle`), where and
   only where the stored verdict was None. This is what makes the fix
   retroactive: the notes keep the text beside the verdict, so no video is
   touched. 16575 titles re-read on one recording, 23 recordings rebuilt in
   four minutes.

### 33.4 Measured, whole corpus, before and after

                        before    after
    hands                 5010     4749      -261 fragments
    table sessions        1618     1063      -34%
    one-hand sessions     1075      573      -47%
    clean hands            637      680      +6.7%

Worst recording on its own: 203 sessions -> 50, 356 hands -> 242, clean 22 ->
29. The hand count FALLING is the fix working -- those hands were one hand cut
in two.

Clean hands moved less than the session count because a hand freed from a
one-hand session is still carrying whatever else was wrong with it; what the
longer sessions buy is the button chain every positional stat hangs off.
573 one-hand sessions remain and nobody has looked at those yet.

### 33.5 The rate question, settled in the other direction too

`scripts/fps_above_8.py` over a 900s slice, 71 hands: 12 fps buys no clean
hands and 16 loses one, both CUT the opportunity counts (633 VPIP spots at 8,
586 at 12, 571 at 16) because they find slightly fewer hands, and they cost
1.58x and 2.11x the parse time. The only thing that improves is order
ambiguity (32 -> 22), which nothing gates on any more. 8 fps stands, and the
one decision that could have forced a corpus-wide re-parse does not.

## 34. Two flags down the ranking, and what the capture actually costs (2026-12-13)

Section 32.3 left the instruction: rank the remaining flags by SOLE reason and
repair from the top. The ranking, replayed over the current code on 23
recordings (4749 hands, 1088 clean, 22.9%) rather than over the artifacts'
parser, put the button audit first (1290 carrying, 531 sole) and half-read
hole cards second (1192 / 434). Both were worked. What follows is what the
measurements said, including the one change that made things worse.

### 34.1 The button: two real repairs and one regression

`scripts/button_census.py` splits the 1309 refusals into two shapes that need
different fixes: 976 **contradict** — an adjacent record reads the SAME button
seat, which is not poker — and 333 are **all neutral**, every step bigger than
one in either direction.

- `b76b8d4`: the step is counted over the LATER hand's seating, not the union
  of both hands' seats. A chair that empties between hands stayed in the ring
  and turned the dealer's correct skip over it into a step of two. Right rule,
  43 hands of the 333.
- `877f78a`: `button_seat` was `_modal` over the whole record. Records open at
  the previous hand's sweep, so their opening frames still show the previous
  hand's disc, and a long sweep could outvote the hand's own button — the
  record then reads one seat behind, which is exactly a same-button pair, and
  the audit refuses BOTH hands of it. Now read from `_deal_indices` onward,
  like the settled-button count already was.

`877f78a` as first written **cost 221 clean hands** (1089 -> 868) and is worth
recording, because the headline number was not what revealed it. The button
row went up, which could have been read as the audit catching more. What gave
it away was the HOLE-CARD sole count falling 435 -> 337 while its carrying
count stayed at 1192: a fault that spreads into hands it never used to touch
is a thinner, noisier read, not a better one. Cause: restricting to post-deal
frames can leave two or three readable frames, and a modal over three frames
is noise. `d94ecbf` believes the post-deal read only where it settles —
`_stable_buttons` returns a single value and at least `BUTTON_HOLD_S` worth of
frames actually read a disc — and otherwise falls back to the whole-record
modal. Full recovery: 1088 clean, button 1290 / 531, hole cards 434 sole.

Method note worth keeping: **bisect a validity change over the per-fault table,
not over the clean count.** The clean count moves for reasons two flags away;
the sole column names the flag that moved.

### 34.2 Hole cards: a threshold in seconds, applied at 8 fps

`scripts/holecard_census.py` over the same 23 recordings: 1355 half-read seats
across 1192 hands, and **811 of them (60%) are the HERO's**, whose cards are
face up from deal to muck. Occlusion and showdown explain none of that. Every
such seat had 10+ frames reading a card in that position, and 1075 of 1355
never showed two cards in ANY frame.

Part of the cause was arithmetic, not CV. `MIN_CARD_S = 2.0` was two frames at
the 1 fps the constant was written for and is **sixteen frames at the 8 fps the
ingest now runs** — stricter than every exposure the same note measures as
real (3 frames for a fast showdown, 6-14 for the hero). `262418a` made it
`MIN_CARD_FRAMES = 2`, in frames, deliberately, like `PRESENCE_MIN_FRAMES`, and
refused the case the threshold existed to guard — a flop in flight briefly
looking like a hole pair — with a rule instead: a candidate pair whose cards
are all on the board is not a hole pair.

**Measured, that commit made the fault WORSE: half-read seats 1192 hands /
434 sole -> 1365 / 454, and clean fell 1088 -> 1082.** The duplicate-card row
fell as predicted, 147 -> 114, so parts of it worked. Two mistakes, both
repaired in the commit after, and both worth not repeating:

1. **The threshold is not one question.** Relaxing it for a LONE card admits
   seats that merely glimpsed one card for three frames; such a seat used to
   come back holding nothing and now comes back holding one, which IS the
   half-read fault. The exposures say the same thing: a pair is visible only
   for the flash at a showdown, while a seat that really holds a card holds it
   from the deal. So `MIN_CARD_FRAMES = 2` for a pair and `MIN_LONE_CARD_S`
   (the old two seconds) for a single.
2. **The board rule applies to a pair only.** Applied to a lone card it
   resolves a duplicate in the board's favour, and a duplicate read says one
   of the two is wrong, never which. A lone card matching a board card stays,
   and the hand carries the contradiction — which is a flag either way, so
   nothing is gained by hiding it, and the measurement says something is lost.

Refuted while looking for this, do not rebuild: the hero's cards being misfiled
as board cards. `scripts/chair_card_probe.py` over 200 frames of the one
2346x1736 recording — all 273 of chair 0's cards sit 0.080-0.096 from the
chair against `HOLE_RADIUS` 0.15, with an empty gap out to 0.234 where the
board begins. Nothing is marginal, so no radius or anchor nudge moves a single
card.

### 34.3 The capture: it is the WINDOW, and the advice was wrong once

I told Shawn to record at a higher resolution. That was wrong and the
measurement says so. `scripts/resolution_census.py` (JSONL only, no video)
over all 23: one recording is at the resolution CLAUDE.md's verified findings
were written against (2346x1736), fourteen are ~1440x1050, five ~1920x940, one
3018x1096. But resolution does not predict quality:

- the fourteen recordings within 8 PIXELS of each other (1432-1440 wide) run
  from **7.8% to 38.9% clean** — a five-fold spread at identical capture size;
- the 1920-wide group is the WORST in the corpus on every rate despite being a
  third wider, and all five are 1920x**942**: wide and short, so a tiling
  leaves each window a few hundred pixels high.

`scripts/window_census.py` reads each window's bbox out of the notes and
measures the thing that matters. Half-read seats track window WIDTH almost
monotonically (634px 4.6-6.3%, 715px 1.6-3.8%, 1167px 0.2%, 1502px 0.4%) —
the first footage evidence for CLAUDE.md's 6-8-table open risk, which can now
be closed. But the clean rate tracks table COUNT the OTHER way at identical
window size (four tables tiled 39.5-47.2% clean, three 13.9-28.9%, two
9.5-18.8%), so "tile fewer tables" would be exactly wrong on this evidence.

So the advice is: **a bigger window, which at a fixed desktop means a TALLER
capture, and full stable tiling.** The census now also prints per-recording
span / button / clipped / blocked fault rates to decide what the two-table
recordings are actually losing hands to — occlusion from overlapping windows,
or sessions cut short — which is the next thing to read off it.

### 34.4 Both repairs measured apart (23 recordings, 4749 hands)

Clean hands: **1082 at the parent -> 1161 with the hole-card fix alone -> 1217
(25.6%) with the span fix on top.** Additive, and every other row identical
between the first two runs, so the two commits touch disjoint faults.

- hole cards 1365 / 454 -> **1041 / 383**: not merely back to the 1192 the
  asymmetry was measured against but 151 below it, because pairs the old
  persistence test discarded are now kept. Cost: "card read in two places"
  114 -> 131, the duplicate the over-broad board rule used to hide. 17 hands
  against 324.
- span 1050/197 and 1054/209 -> 990/241 and 800/182. **314 fault instances
  went and only 56 hands came free**, exactly the 32.3 pattern: clearing the
  end flag usually leaves the begin flag standing alone (its sole count went
  UP), and the rest sit under the button, which did not move a single hand
  (1290 in all three runs). The button is the top gate and nothing since
  d94ecbf has dented it.

### 34.5 What the window census actually points at: clipping, not tiling

The new columns separate it. The four 715px recordings that tile FOUR tables
run 43.6-49.6% clean with 4.1-7.7% span faults and 6.3-12.0% window clipping;
the 715px recordings tiling two or three run 14-32% clean, 22-55% span and
25-98% clipping. So the fragmentation and the losses are the same fault: the
windows are drawn wider than the capture frame and are cut at its edge, which
truncates sessions and loses plates. Tiling fewer tables makes it WORSE
because the windows grow past the recording. The `blocked` column sits at
87-100% everywhere and discriminates nothing; re-cut it before trusting it.

**What to tell Shawn: fit every table window inside the recorded region, and
record tall.** That is the whole capture-side finding.

## 35. One playing session, several files: the seam, and the money that proves it (2026-12-13)

A recording gets stopped and started again while the table carries on. Rebuilt
one file at a time the seam reads as the end of a table session, and four
separate things break on it, none of them a fact about the game:

- the hand in progress is cut in two and both halves are flagged;
- the last hand before the stop has no successor, and `pots.attribute` reads
  the payout from the NEXT hand's opening stacks, so nobody is paid;
- `_audit_buttons` has nothing to check the edge hands against;
- `hand_no` restarts at 1 in the middle of a session that never ended.

`railbird/stitch.py` joins the spans. The join is a rebuild, not a re-parse:
everything it needs is in `out/*.notes.jsonl.gz`, so `railbird rebuild out/`
and the web app's Rebuild both do it for the cost of a gunzip, and no
recording has to be ingested again. `pipeline.rebuild_capture` is the entry
point and takes a CAPTURE -- the files of one playing session -- because the
join needs both sides of the seam visible at once, for the same reason
`relink` is corpus-wide.

### 35.1 The test is that a completed hand pays somebody

Time cannot settle it. A two-minute seam may hold three hands played off
camera, and joining those spans invents a `hand_no` sequence and a button
cycle the footage never saw -- worse than the broken seam, because nothing
downstream could tell.

What settles it is the money channel, which is continuous where the badge
channel is a lower bound. Across a seam in which no hand finished, no seat's
stack can have RISEN: bets only take chips away. So any seat holding more
after the seam than before it is proof that a pot was awarded in the gap, and
the spans are left apart. Falling stacks are the opposite -- that is the hand
in progress being bet, which is exactly the case the join exists for -- so
they must not read as a refusal, and a test pins it.

The time bound (`STITCH_GAP_S`, 10 minutes) is therefore secondary, a guard
against the absurd rather than the test. The identity of the table (from the
title, as everywhere else) and the same names in the same seats corroborate;
names are OCR of 30px text, so they vote -- two seats agreeing and more
agreement than disagreement -- rather than veto.

The within-recording rule is untouched. Leaving a table and rejoining it in
the same recording stays a NEW session (CLAUDE.md): there the gap is the
user's own doing and hands certainly were played in it.

### 35.2 MEASURED: the corpus holds no such seam at all

`scripts/stitch_census.py`, 23 recordings, notes only, nothing decoded. It
prints every pair of recordings adjacent in wall clock and, per table seen on
both sides, the seam, the roster agreement and the stack agreement.

**The tightest seam in the whole corpus is 1,727s -- 29 minutes.** The four
shortest are 29-38 minutes. Not one of the 23 files is a stop-and-restart of
another, so the join fires zero times on today's footage and recovers zero
hands. That is the honest number, and the feature is landed for the footage
shawn is about to upload rather than on the strength of a measurement.

One row is worth keeping, because it is the shape the join must refuse:
`a9a92531fc3e24e4 -> e638a92a8c08fedf` on Purple 15, 6 of 8 seats the same
name and 5 of 6 stacks unmoved TO THE CENT -- across a 4,330s seam. That is
the same lineup still sitting there an hour later, and whatever those stacks
say, 72 minutes of hands went unobserved. `STITCH_GAP_S` is what refuses it,
and `test_a_long_seam_is_refused_even_when_everything_agrees` pins that shape
so a later tuning cannot quietly admit it.

The rest of the seams disagree on everything: 0 same-name seats and 0 unmoved
stacks on most of them. Read that as corroboration of the clock rather than as
a measurement of the OCR -- at 12 observations deep into a session edge the
name read is at its least settled -- but it points the same way as the gaps.

### 35.3 What a hand keeps when its session spans two files

`Observation.video_id` carries the recording each frame was read from, so a
stitched session is one table session drawn from two files while every hand is
still attributed to the file it was read from. Consequences:

- the artifacts stay per-recording and canonical; `rebuild_capture` writes one
  per video, as before;
- `t_ms` is left exactly as read, because it means "where in the SOURCE video"
  and is what `truth/` keys a hand on. The one record that spans the seam is
  timed against the file it STARTS in; a min/max over both clocks would place
  it at a moment neither video has;
- the frame index continues across the seam, spaced by the real gap in frames,
  so every wall-clock tolerance in the tracker reads the seam as the pause it
  was and not as a jump cut;
- `table_sessions.video_id` names the file the session began in. A joined
  session therefore has hands whose `video_id` differs from their session's,
  which is new, and it is why that column must not be read as "the recording
  this hand came from" -- `hands.video_id` is.

`started_at` comes off the `videos` row (`db.load.recordings`), which is the
derived layer feeding the canonical one and is the one ugly part of this. It
is bounded: `started_at` is a fact about the FILE, nothing is inferred from it
that the notes could have carried, and a recording without it is never joined
to anything. Writing it into the notes header would be cleaner and would also
mean no recording already parsed could be stitched without a re-parse -- which
is the one thing this must not need.

### 34.6 REFUTED: a two-frame button settle (6fa5006, reverted in 4b025ef)

After the hole-card constant turned out to be seconds where its own note
measured frames, `BUTTON_HOLD_S = 2.0` looked like the same bug: its note says
a single-frame excursion is rejected by "two consecutive reads", and 2.0s is
sixteen frames at 8 fps, while `_stable_buttons` ends a run at any gap — so a
disc read in bursts between occlusions can never settle, the post-deal read is
refused, and the stale whole-record modal stands.

Measured on 23 recordings, like-for-like against 1e3705a, **it halved the clean
count: 1217 (25.6%) -> 662 (13.9%)**, and it moved exactly one fault row:
"the button settles in N places, so this is more than one hand in one record"
went 177 hands / 30 sole -> **1781 / 587**. Every other row is identical to the
hand. At two frames the disc settles on every brief excursion instead of being
rejected, so one record sees several buttons and reads as several hands. The
seconds are load-bearing.

And the hypothesis fails on its own terms, which is the more useful half: the
audit did not move — 1290 -> 1296 hands, contradict shape 979 (75.9%) -> 980
(75.6%), the step histograms the same table. **So the settle test is not what
refuses a stale post-deal read, and the 979 contradicting records are not
waiting on a threshold.** Whatever the button flag is, it is not this, and it
is not `d94ecbf`'s guard either: the row has not moved a hand all day.

## 35. The button flag was two thirds a boundary problem (2026-12-13)

Clean hands **1217 (25.6%) -> 1395 (29.4%)** on the same 23 recordings, by
asking a different question. Section 34.6 records the two repairs that failed
first; this is why they could not have worked.

### 35.1 What the same-button pairs are

Three quarters of the audit's refusals are an adjacent pair of records reading
the SAME button, which two real consecutive hands never do. `step0_census.py`
sorts the 534 pairs by what the two records look like:

    bucket                                        pairs   sole   median frames
    a fragment (no deal observed in one of them)    366    340             212
    unexplained (two whole hands, next seat taken)  150    150             174
    seat turnover (next seat not dealt in B)         12     11             394
    one hand twice (no deal, nothing played in B)     4      3              34
    never played (no board, no action, no money)      2      1             141

`sole` counts hands, two per pair, whose only demoting fault is this one.

Two candidate explanations died here. **"Never played" is 2 pairs of 534** --
the idea that the audit was refusing good hands in bulk because the button
correctly held over a cancelled hand -- and the bucket is genuinely empty
rather than hidden upstream (0 of the 366 fragment pairs are also unplayed).
And the fragments are NOT slivers: a 212-frame median is a full-length record.

### 35.2 The rule: a record that never saw a deal contradicts nothing

"The button advances once per hand" says something only if the later record IS
the next hand, and the evidence for that is its own deal. A record that never
saw the cards go out may be the SAME hand as its neighbour, in which case
reading the same button is correct and the pair is no evidence about either
button. The audit was reading a boundary problem as a button problem and
refusing both hands of the pair for it; where the record really is one hand
split in two, the repair belongs to `hand_boundaries`.

MEASURED (eb94d54): button refusals **1290 -> 857**, contradict 979 -> 587,
all-neutral flat at 247, step-0 pairs 1030 -> 630. Clean **1217 -> 1395**.

This is also why 34.6's two attempts could not move the audit from inside the
records: for two thirds of these pairs there is no post-deal window to vote
over or to settle in.

### 35.3 Two in three freed hands are held by the next flag, again

433 hands left the button flag and **178 became clean**. No carrying count
rose anywhere; what rose is every SOLE column -- hole cards 383 -> 441,
no-action 28 -> 69, ends-after 182 -> 205, settles-in-N 30 -> 42 -- which is
masking lifting, not regression. Those hands were always faulty and the button
flag stood in front of the fault. Same pattern as 32.3 and the span work: the
clean count is gated by whatever is next, so rank again after every repair.

The lead the census now shows: **"step becomes one over the later seating"
went 3 -> 78** of the 247 remaining all-neutral refusals. Those are pairs whose
later record saw no deal but whose disc still moved exactly one seat -- a step
of one is positive evidence that something advanced, whoever dealt it, so
suppressing the CONTRADICTION for a no-deal pair should not also suppress the
CONFIRMATION.

### 35.4 The rebuild changes nothing, and the clock is load-bearing (2026-12-13)

Two measurements on footage, after 35.2 found the corpus holds no joinable
seam at all.

**The new rebuild path is a no-op here, byte for byte.** Old path
(`--no-stitch`) against new, on two pairs of recordings, artifacts compared
with `cmp`:

    ad1336154ff56dd8   21 hands,  6 ok   ->  21 hands,  6 ok   identical
    f8f9af352baa0e17   32 hands, 15 ok   ->  32 hands, 15 ok   identical
    a9a92531fc3e24e4  381 hands, 144 ok  -> 381 hands, 144 ok  identical
    e638a92a8c08fedf  249 hands, 103 ok  -> 249 hands, 103 ok  identical

Not merely equal counts: equal bytes, so no hand id moved. That is the
regression check, and it is all it is -- every seam in the corpus is longer
than `CAPTURE_GAP_S`, so the two recordings of each pair land in separate
captures and `rebuild_capture` never holds both. On this footage the join is
unreachable, and this result would read the same if the rule were broken.

**So the rule was called directly instead** (`scripts/stitch_probe.py`, which
raises `max_gap_s` out of the way and leaves everything else alone). Of 18
candidate seams across the 23 recordings: **17 refused, 1 joined.** Every
refusal names a seat count rather than falling through to a default, and the
two that matter cross-check against the census from a separate code path --
Purple 15 comes back "6 seats and 5 stacks hold", exactly the 6-of-8 and
5-of-6 the census reported, and Purple 25, which shares no seat at all,
refuses on `0 seats agree, 0 disagree`. Absence of evidence is not read as
agreement, and that is a property worth not breaking.

**And the one join is the finding.** The module docstring said the stacks were
the real test and `STITCH_GAP_S` a guard against the absurd. That is backwards
for the only case in this corpus that reaches it: the money rule, on its own,
joins Purple 15 across a 4,330-second seam -- six seats agreeing, five stacks
unmoved to the cent, nothing paid out. The clock is what refuses it.

Stacks that have not moved cannot tell a table nobody PLAYED from a table
nobody WATCHED, which is the whole of it. Both tests are doing work; the
10-minute number is load-bearing and is now documented as such on the constant
itself. Raising it needs a signal this module does not have -- a hand count
over the gap, which only the other side of the seam could supply -- and until
then `test_a_long_seam_is_refused_even_when_everything_agrees` pins the shape.

What still has no footage behind it: `rebuild_capture` with two recordings
actually in one capture. That path cannot be reached on this corpus at all and
rests on `tests/test_stitch.py` alone until the split recordings land.

## 36. The street channel had no ring, and no repair ladder (2026-12-14)

30.3 left one instruction: the bet streets reconcile 39.0% of the time against
82.6% for the streets nobody bet, so the streets that pass the money gate
over-represent the checked ones two to one, and raising that rate corrects
three stats and roughly doubles the sample under every one. This is the first
work on it, and it is two faults rather than a tuning exercise -- both of them
things the preflop round has had an answer to since the overshoot was found,
and neither of them ported to the streets when the channel was extended.

### 36.1 The ring the caller never supplied

`reconstruct_streets`'s own docstring said "the ring is whoever is still here,
which the caller reads off `has_cards`". The caller does not: `tracker` hands
it the frames and nothing else, so every chair at the table was in the sum.
An empty chair, or a seat that folded preflop and then stood up, has its plate
collapse to zero, and `_street` read that fall as chips going in -- the same
~200 BB buy-in mistake `_cap` was written for preflop (section 11 / the
overshoot), with nothing at all standing in its way postflop.

The repair is a rule and not a filter: a plate read repeatedly WITHOUT cards
and never with them cannot have put money in, whatever its stack text did. A
seat with no card reads at all is KEPT -- nothing was observed either way, and
dropping it would refuse real money rather than impossible money.

This is worth more than the gap it closes, because `db/post.flags` already
voids any street whose money comes from a seat the presence channel says was
gone. Such a street was refused twice: once by the caption and once again
downstream even if the arithmetic happened to work out.

### 36.2 The repair ladder, on a street's own pot

`reconstruct` runs `_cap`, then `_repair`, then `_decimal_slip` before it
gives up on a hand. `reconstruct_streets` ran none of them. Two now do, with
the street's own pot as the bound:

  * `_cap`, with `target` the street's money and `base` zero -- a street opens
    with nobody owing anything, so a seat cannot be in for more than the
    caption difference says went in. It is put back to a level its own raw
    series was seen at, and only when the caption then agrees and no other
    level would.
  * `_repair`, the uncorroborated opening read. `_street` now builds `seen`
    and `spare` off the raw series, which is the only place they can come
    from, and returns them alongside the commitments.

`_decimal_slip` is deliberately NOT ported. A street's target is a DIFFERENCE
of two captions, each a median over a plateau dozens of frames long, so a lost
decimal point would have to survive the median in one of them -- and repairing
a difference by scaling it has no reading behind it the way scaling a single
caption does.

### 36.3 Not measured yet, and how to measure it

The ingest of 71 recordings was running when this shipped, so there is no
corpus number against it. `scripts/check_census.py` now reports what to look
at next, beside the bet/unbet split it already printed:

    rescued by the cap / by the opening     what 36.2 is worth
    refused: more money than the caption    overshoot that is left
    refused: less money than the caption    a fall that was never read
    refused: a seat still over the pot      an overshoot the cap could not place
    refused: no caption bounds it           the last street never swept
    refused pair whose gaps cancel          the street boundary, below

The last one is the hypothesis worth testing before anything else is built: a
fall first READ after the next board card lands is charged to the later
street, which leaves +X on one street and -X on the next. If those pairs are a
large share of the refusals, the repair is at the span boundary and not in the
arithmetic. If they are rare, the boundary is not the problem and the honest
next question is the per-fall read rate itself.

439 tests pass. The two repairs are pinned by three cases in
`tests/test_post.py`, including one that must still be REFUSED: a seat over
the street's pot whose levels do not explain the gap stays refused, because
the cap is a bound and not a licence to subtract until it fits.
## 37. The questions the replay was already answering (2026-12-14)

Nothing new was read for this section. Twelve stats went in off columns that
were already being filled, and the only reason they were not there before is
that nobody had written down the second question each of them asks.

### 37.1 The three that are a second answer to a question already asked

`fold_cr_<x>` recorded the bettor FOLDING to a check-raise and nothing else,
`donk_<x>` recorded the donk bet with no column for what happened to it, and
the limp family stopped at the limp. In each case the opportunity was already
located exactly; what was missing were the other answers.

    call_cr_<x>, raise_cr_<x>       beside fold_cr_<x>, one denominator
    fold_donk_<x>, call_donk_<x>,
    raise_donk_<x>                  the answers to a donk bet
    limp_fold, limp_call,
    limp_raise                      what a limper did when it got raised

The donk answers are not a slice of `fold_bet_<x>`, and that is the argument
for having them: Fold to Bet pools every bettor, and the two cases it pools
are opposites. Being bet into by the aggressor is a continuation bet, which
`fold_cbet_<x>` already splits out; being bet into by a seat out of position
that did NOT have the betting lead, in front of the continuation bet you were
about to make, is the other one. Both halves were inside one number.

The limp family is the sharpest of the three and costs the least. A limp on
its own is weak evidence -- most limps are never punished and the seat is
never asked a second time -- so `limp` conflates a station with a trapper. The
answer to the raise separates them, and it is a decision `paths.read` already
walked: first turn a CALL with no raise standing, then a later turn facing a
raise. Only the FIRST such turn is scored; a limper that raised and then faced
a 4bet is being asked Fold to 3Bet's question, not this one. Blinds are
excluded, as they are from Isolate and Over-limp, because posted chips are not
a limp.

It inherits one undercount and does not paper over it: two of a seat's stack
falls merging between samples read as one level, so a limp that later called a
raise can read as an open and leave the denominator entirely. That is `_rfi`'s
known loss (`db/paths.py`), and it biases toward too FEW opportunities rather
than toward a wrong answer.

### 37.2 The barrel, which is not CBet with a smaller denominator

`barrel_t` and `barrel_r`: firing again having fired the street before -- the
double barrel and the triple. It looks like a slice of CBet and the difference
is the question. CBet Turn counts the standing aggressor betting the turn
however the flop went, the flop it CHECKED through included -- by THE CARRY
RULE (`db/post.py`), which is deliberate and is what makes "CBet Turn" mean
what players mean. Delayed CBet already names that checked-through shape. What
had no column was the plainest version of all: having bet, does it bet again.

Both halves come from the cbet columns of this street and the previous one, so
there is no new evidence and no new gate. Where the previous street was not
read it is withheld entirely rather than scored, because whether the seat fired
is exactly what is unknown there.

### 37.3 Pooled AF and AFq, and the NULL that would have ruined them

AF and AFq existed per street and per preflop round, which is not how anybody
reads them: nobody quotes a flop AF. The pooled versions -- AF Postflop, AFq
Postflop, AF Total, AFq Total -- are sums over the same counts, and the whole
of the work is in what a NULL means.

A round that was not read is NULL in every one of its columns, and a plain
`af_f_agg + af_t_agg + af_r_agg` is NULL if any term is. That would have
restricted AF Postflop to the seat-hands where EVERY street replayed, which is
mostly hands that reached the river with nothing refused on the way -- a far
narrower and much more selected sample than the question needs, and selected
by precisely the thing 30.3 says is already skewing these numbers. So each
round contributes what it has, a round that was not read contributes nothing,
and the expression is NULL only where NO round was read, which reports those
seat-hands as unobserved rather than as a silent zero (`battery._pooled`).

AFq needs that kept per ROUND rather than per seat-hand, because its check
term is NULL where the check was not witnessed (section 30). A street whose
checks went unwitnessed contributes to NEITHER half while its neighbours still
count (`battery._pooled_afq`). Three tests pin the three cases.

Read AF Postflop in preference to AF Total: preflop is dominated by folds and
by blinds matching an open, so Total reads lower without being about anything
different. Both inherit 30.3's mix bias on AFq and neither inherits it on AF.

### 37.4 What this did NOT do

It added no stat that needed a detector, closed no flag, and moved the clean
hand count by nothing -- the gates are the same gates. The blocked list is now
"Fold BB to SB Steal" (sample, not evidence), Without Blind and Rake.

Every one of these twelve inherits its tab's gates, so the work that is worth
more than any of them is section 36's: each point of street reconciliation
lands on forty stats at once, these included, and the barrel and the donk
answers need TWO streets read rather than one.

## 38. A step of zero names a pair, not a hand (2026-12-15)

`_audit_buttons` refused BOTH hands of every pair reading the same button.
The rule it applied was deliberate, and it is written in the function: "a step
of zero outranks any confirmation from the other side: the button cannot stay
put between two real hands, so one of the pair is wrong whatever its far
neighbour says." The first half of that is the rules of poker. The second half
is a guess about which hand, and the function takes the loudest one available:
both.

Its own defence names the condition under which that is right -- "a rule that
merely declined to confirm would let every one of them through, since each
hand of such a pair is still confirmed on its outer side" -- and that
condition is BOTH. It was applied to the case where exactly one is, which is
exactly the case the question is decidable in:

    hand      n-1      n        n+1      n+2
    button     1       2        2         9
    step         one      ZERO     (incomparable)

Hand n's disc agrees with the chain it sits in. A misread at n would have
broken the step into it as well, so the read at n is corroborated by evidence
from outside the pair, and the error is at n+1. The audit is already built on
that principle -- "blame is localised rather than spread. A hand sitting
between two neighbours it both contradicts is the wrong one" -- and step zero
was the one relation it was not applied to.

So: for each contradicting pair, a step of exactly one on the OUTER side of
exactly one of the two localises the fault to its partner, and only the
partner is refused. Where both outer sides corroborate, or neither does,
nothing distinguishes them and both are refused, as before
(`flagged([h(1), h(2), h(2), h(3)]) == [1, 2]`, unchanged). Four cases are
pinned by tests, including the commonest real shape -- a session's first
record reading the previous hand's stale disc, where the second hand is
confirmed by the third and only the first loses its positions.

This is a ceiling of one hand per localisable pair, not a repair of the read.
It is worth stating what it is NOT: the button at n+1 is still wrong, that
hand still cannot be positioned, and nothing here recovers it.

### 38.1 The residue is still 150 pairs, and it is now asked INSIDE the records

Section 35 left ~150 step-0 pairs that nothing explains: both records saw
their own deal, both played a hand, the next seat was occupied, median 174
frames. `scripts/unexplained_census.py` (new, replays the notes, no re-parse)
splits them by what is wrong inside the records, because the four candidates
want different repairs and all four are visible in the artifacts:

  - **two deals in one record.** `from_deal` then spans both discs, never
    settles, and `button_seat` falls back to the modal over the WHOLE record
    -- the stale-read failure 877f78a fixed, reintroduced for a record that
    covers two hands. Repair: boundaries, or a modal from the LAST deal.
  - **the disc never settled after the deal**, so the modal stands and the
    pre-deal frames are voting. Repair: the read.
  - **the right seat was read as the disc and outvoted.** Repair: the vote.
  - **the right seat was never the disc in any frame.** Repair: the detector.

It reports `local` beside each bucket -- the pairs the localisation above
halves -- so the two numbers are measured in one run. NOT yet run: the Mac is
mid-reingest. Run it and `scripts/clean_census.py` over
`~/railbird-data/out/*.notes.jsonl.gz` from a /tmp clone when it finishes.

## 39. The half-read hole card was a dedupe, not a detector (2026-12-15)

Top of the ranking after section 35's button work: **one of two hole cards
read, 1041 hands, 441 of them with no other flag.** The census
(`scripts/holecard_census.py`, 23 recordings) had already narrowed it to
something that could not be flaky detection -- 1355 half-read seats, **811
(60%) the HERO's**, whose cards are face up from the deal to the muck; every
one of them had ten or more frames reading a card at that seat; and **1075 of
1355 never showed two cards in ANY frame**. A card in plain view, missed over
dozens of chances, at one particular seat, is a rule firing, not a coin
landing the same way fifty times.

### 39.1 What it was

`cards.read_cards` reads a card twice over: the big glyph on the face, and --
for a card whose face is clipped, which for the hero is every hand, because
the seat plate's badge and flag cover the bottom of the big glyph -- the small
rank in its top-left corner. The second pass has to skip any corner whose card
the first pass already read. It asked:

    if any(abs(c[0] - cx) < 0.045 and -0.01 < c[1] - cy < 0.09 for c in claimed)

`cx, cy` is the CORNER. A corner sits 0.0319 left of and 0.0720 above its own
face (`CORNER_TO_FACE`, section 34's measurement, sd 0.0038/0.0035). The
hero's two cards sit 0.050-0.058 of the window apart. So for the right-hand
card of a pair:

    its corner to the LEFT card's face:  0.054 - 0.0319 = 0.022   < 0.045
    its corner to its OWN face:                           0.0319  < 0.045

Both satisfy the test. Whenever the left card's big glyph read and the right
one's did not -- the normal case at the hero's seat -- the left card's face
claimed the right card's corner and the right card was thrown away as a
duplicate of its neighbour. One card of two, in every frame of the hand.

Board cards are 0.084-0.087 apart, so a board corner sat 0.053 from its
neighbour's face and cleared 0.045 with room to spare. The bug could only bite
at hole-card spacing, which is exactly why the board never showed it and why
the fault concentrates on the one seat whose cards are read from the corner.

### 39.2 The repair

Project the corner to where its OWN face would be, and ask for a claimed face
THERE: `abs(c - (corner + CORNER_TO_FACE)) < CORNER_FACE_TOL` on both axes.
`CORNER_FACE_TOL = 0.015` is four standard deviations of that offset and a
third of the closest the hero's two cards ever sit, so a real duplicate is
still caught and a neighbour can never be one. The reported `rel` is the same
projected point it already was. Commit 7196f05; the test
(`test_a_neighbours_face_does_not_claim_a_cards_corner`) builds the two-card
geometry synthetically and fails against the parent.

NOT yet measured on footage -- the reingest is running. Re-rank with
`scripts/clean_census.py` when it finishes; the hypothesis predicts a large
fall in the half-read row AND no new duplicate-card flags.

### 39.3 What this does NOT explain

The 340 illegal-board hands were the other candidate cause of the same census
row: a second card found and then MISFILED onto the board by
`frame.split_cards`, which assigns a run of cards to the nearest chair within
`HOLE_RADIUS` and everything else to the board. That is not what happened
here. The card never reached `split_cards` at all -- it was dropped inside
`read_cards`, before any assignment -- so illegal boards remain unaccounted
for, and `scripts/second_card_census.py` is still the tool for the remaining
280 seats that DID show two cards in some frame.

## 40. The session-edge flags are a census of SESSIONS (2026-12-15)

"Hand begins before the observed span" and "hand ends after the observed
span" are carried by about 1,800 of the 12,360 hands now in the database,
~450 of them with no other fault. They look like two detector faults. They
are not: both are decided in `build_hands` by POSITION in a table session --
the first group gets one, the last group gets the other -- and `_hand` then
clears each where the record holds its own evidence (a deal observed for the
start, section 32's `showed_ending` for the end). What survives is one flag
per session edge that saw nothing. **So the count of the fault is, to within
the clearing rate, a count of table-session edges, and the way to cut it is
to have fewer sessions, not a better detector.**

That reframing is the whole of this section, and it says where to look:

- **Across files.** `railbird/stitch.py` (section 35) already joins a table
  across a stop and restart. It fires only in `rebuild`, never in `parse`,
  so the 2026-12-15 ingest of 71 recordings produced per-file sessions with
  every seam open. The corpus now holds 70 recordings in 34 captures, where
  the 23-recording corpus the join was measured on held none -- a `rebuild`
  is the first thing to run, and it costs a gunzip.
- **Inside one file.** `tracker.SESSION_GAP_S` is three seconds: a table
  absent for longer starts a new session when it comes back. At the near end
  of that, what blanked the table was a dialog, a raised window, the mouse or
  a retile -- the detector lost it, the user did not leave it. Both halves of
  such a split are then flagged at a seam that is an artifact of the
  detector.

CLAUDE.md's rule that rejoining within one recording is a NEW session is kept
and is right for a table that was LEFT; its stated reason is that "stacks,
seating and opponents have all moved on", and that is precisely what the
stitch stack rule tests. `stitch.continues_within` therefore asks the
file-boundary question at a within-file seam -- same roster vote, same "a
completed hand pays somebody, so no stack can have risen" refusal -- with the
gap read off the frame index, which inside one file is exact rather than two
container clocks. `stitch.rejoin_within` applies it; `track(rejoin_gap_s=...)`
and `railbird rebuild --rejoin-gap SECONDS` turn it on.

**It is OFF by default and must stay off until measured.** Nothing here has
seen the distribution of within-file seam gaps, and CLAUDE.md forbids adding
a heuristic for a miss rate that has not been measured.
`scripts/edge_census.py` is that measurement, over stored notes with no video
and nothing written: it splits every session edge into "at the video's edge"
(only the cross-file join can close it) and "interior" (this one can), prints
the seam-gap quantiles, prints why each candidate was refused however long
the gap, and then rebuilds the hands at each candidate limit and reports what
it did to the edge flags and to the clean count. `REJOIN_GAP_S` is a
provisional 60s and should be set from that curve, with this section rewritten
to cite it.

What the synthetic tests pin (`tests/test_stitch.py`, 5 new): a five-second
dropout with the money holding becomes one session and takes the edge flags
from 4 to 2; a stack that ROSE across the dropout keeps the spans apart; a
gap past the limit keeps them apart; FALLING stacks -- the hand in progress
being bet, which is the case the rejoin exists for -- must never read as a
refusal; and the join keeps the `table_session_id` the span already had, so a
rejoin never mints a session id for a span that already existed.

### 40.1 MEASURED, and the rejoin is ON (2026-12-15)

`scripts/edge_census.py` over all 70 recordings' stored notes, no video
decoded and nothing written:

        as parsed   2,990 sessions   5,003 edge flags   3,758 clean  12,382 hands
          rejoin 10s  2,557            4,253            3,807       11,952
          rejoin 60s  2,356            3,884            3,847       11,759
         rejoin 300s  2,352            3,877            3,848       11,758

Section 40's claim is confirmed by the first line of the census rather than
by the repair: of the session edges, only **214 sit at the video's first
frame and 173 at its last**, against **2,776 interior starts and 2,817
interior ends**. The flag is ~93% a within-file fragmentation fault. The
cross-file join, run the same day over 34 captures, closes 24 seams of 170 --
real, and two orders of magnitude smaller than this.

`REJOIN_GAP_S` is 60s and `track` now applies it by default (`--no-rejoin`,
`--rejoin-gap`). The curve picked it: 60 -> 300 buys four joins and one clean
hand, 10 leaves two hundred joins unclaimed. Seam gaps run p25 7.4s, p50
20.5s, p75 49.9s, p90 90.1s, so 60s sits just past the third quartile.

Worth reading the two columns together rather than one: **1,119 edge flags go
and only 89 more hands come out clean**, because the families overlap exactly
as section 31 measured. The 623 hands that vanish are the point, not a loss --
a join turns the tail half and the head half of one hand back into one
record.

**The next tranche is the roster, and it is bigger than what was just taken.**
Of 2,558 seams, 1,279 are refused by `the roster does not corroborate` at any
gap, against ~400 refused by the money. The money refusals are the honest
ones -- a stack that ROSE proves a pot was paid off camera. The roster
refusals are OCR of 30px text being scored as disagreement, and two shapes
stand out in the cross-file log, which is the only one with the counts
printed per seam: **`0 seats agree, 0 disagree`** (22 of 138 there), where
neither side had a readable roster and absence of evidence is being counted
as absence of agreement, and the **near-ties** (`3 agree, 3 disagree`), which
`len(agree) <= len(differ)` refuses. Rung 3 of CLAUDE.md's identity ladder --
edit distance with the confusion pairs cheap -- is the fix for the second,
and it is measurable before it is built. Do NOT relax the `0/0` rule without
that measurement: section 35 kept it deliberately.

One incidental find in the same log: a seam listed under `NLHA|Pusple|17`.
`tracker.canonicalise` is supposed to fold a mis-OCR'd pool back onto its
neighbours and did not here, which splits one table into two TableIds and
manufactures sessions and edge flags of its own. Unquantified; it appears
twice in 170 lines.

### 40.2 Applied to the corpus, and the prediction held (2026-12-15)

`railbird rebuild ~/railbird-data/out --db out/railbird.db` at 6ed9b53, then
`railbird load` on the same directory. Stored validity over the 70 artifacts:

                      before    after   delta
        hands         12,360   11,737    -623
        clean (ok)     3,761    3,850     +89
        partial        8,303    7,606    -697
        invalid          296      281     -15
        table sessions 2,966    2,332    -634

**+89 clean is exactly what section 40.1 predicted**, and -634 sessions is
exactly the 634 joins the 60s row promised. Sessions land 24 below the
prediction because the cross-file stitch ran in the same rebuild, which the
rejoin-only census did not model. `scripts/clean_census.py` over the same
artifacts puts the two edge faults at 2,683 -> 2,075 and 1,988 -> 1,492, a
drop of 1,104 against 1,119 predicted.

The rebuild log did NOT show any of this: only the 24 cross-file joins print,
and the 634 within-file ones were invisible. `StitchReport.within` and a line
in `cmd_rebuild` fix that.

**The edge fault is no longer the top of the list, and the next move is not
more seam work.** Per `clean_census.py` on the rebuilt corpus, by hands
carrying the fault / hands where it is the SOLE reason:

        only one of two hole cards read        3,030 / 1,102
        button not one seat on from before     2,432 /   994
        hand begins before the observed span   2,075 /   408
        board shows N cards, no street deals   1,452 /   346
        hand ends after the observed span      1,492 /   332

The hole-card read alone would clear 1,102 hands on its own -- more than this
whole exercise bought. The 1,279 roster-refused seams of 40.1 are still real
and still worth having, but they sit behind a fault whose sole-reason count is
nearly three times the edge faults' combined.

## 40. The pot caption jumps mid-street, and we were averaging across it (2026-12-15)

The biggest single fault in the money check, and it was on the CAPTION's side
of it rather than the seats'. One change, measured read-only over the stored
notes of 70 recordings:

| | before | after |
|---|---|---|
| clean hands whose preflop money reconciles | 909 / 2702 (33.6%) | **1067 / 2695 (39.6%)** |
| all parsed hands with a pot target | 2105 / 7254 (29.0%) | **2479 / 7127 (34.8%)** |
| streets somebody BET that reconcile | 39.0% | **72.4% (1727/2384)** |
| streets nobody bet that reconcile | 82.6% | 83.1% (3471/4177) |
| clean hands SHORT of the pot | 579, median 4.90 BB | 484, median 3.25 BB |

### 40.1 The mechanism

`frame.py` has said this, measured, since the caption was first read: GG's
Total Pot leaves out chips sitting in FRONT of players until the street ends
and they are swept in. The consequence nobody drew from it is that a street's
caption is not one number. It JUMPS, by the whole street's betting, partway
through the street -- at the sweep, which happens before the next board card
lands, so the frames after it still show the same number of cards.

Both targets were taking `plateau`, the median over the street's frames. On a
long street with action that median is the POST-sweep value, which is a whole
street too high. `preflop_span` took the flop street's median as the preflop
pot, so the preflop target was a street too high whenever the flop got action;
`_opening_caption` did the same on every later street.

30.3's own symptom was the fingerprint and went unread for three sections: a
street somebody BET reconciled 39% against 83% for a street nobody bet.
Nothing is swept mid-street when nobody bets, so the plateau was right exactly
where there was no jump to average across. The split was never about the bet
being one more fall to measure.

`_opening_pot` takes the street's SMALLEST corroborated caption -- what the
middle held when the street opened -- with the two guards that keep a caption
misread low from becoming the target: a second frame must agree within
POT_SLACK, and it cannot sit below what the pot already held (the previous
street's opening, or the money in at the deal).

### 40.2 How it was found, and the five things it is not

`scripts/overshoot_variants.py` (new, replay-only, no video and nothing
written). The hands landing SHORT of the pot were the lead, and the shape of
them refused every explanation on the seats' side before pointing here:

- short by a median **51% of the pot**, flat across both target regimes;
- **504 of 579 had every dealt seat read** (`Commitments.unread`);
- the deal locator's trimmed money IS the shortfall on **0.5%**;
- a seat that saw the flop and was charged nothing sits on 18% of
  RECONCILING hands against 24% of short ones -- repair won 33, cost 203;
- a seat first read once its chips were out (`late_open`): 19% short, 20%
  reconciling, 20% over -- repair won 25, cost 201;
- short hands' series are CLEANER than reconciling ones (a rise on 25%
  against 43%) and hold more flop (median 119 frames against 98).

Half a pot, reliably, on hands that look clean, is a STREET and not a misread
digit. 40.1 is the only thing that produces that.

### 40.3 Measured and rejected on the way, do not rebuild

Two independent readings of a seat's money were added to `SeatCommitment` and
kept for provenance, but NOTHING may be built on them: `chips` (the white
"N BB" label bets.py reads on the felt, present on 22% of seats, and the MAX
over the span so a later unread raise makes it too low) and `amount_live`
(the commitment measured only while the plate was seen holding cards; plates
go dark a frame early). As blanket ceilings they cost 76 and 120 reconciling
hands to win 3 and 22. As a wider trigger for `_cap`, with the pot still
choosing what goes back, 886 against 888 -- it finds nothing, and it was
built, measured and reverted. Bounding `_cap`'s candidate LEVELS by them as
well is worse again, 842. The whole result is in `_cap`'s docstring.

### 40.4 What is left

- **1144 clean hands still OVERSHOOT**, median 224.60 BB. Untouched by any
  of this, and now the whole of the problem.
- 333 flop-checked hands still short, median 3.50 BB.
- 151 that ended PREFLOP, short by a median 50% share. They have no flop
  street, so 40.1 cannot reach them: `_final_target`'s award caption is the
  thing to look at.
- The residual shortfall is smaller and more structured than it was: 23.3%
  of short hands are short by exactly one big blind, up from 14.3%, which
  points at the stack-ladder blind offset of 15 rather than at this.

## 41. A gap is not a change: the button's settle test (2026-12-16)

Section 38 localised blame on a step-0 pair; it did not repair a single read.
`scripts/unexplained_census.py` then ran on the rebuilt corpus (70 artifacts,
12,382 hands, 2,772 clean) and said what the reads are:

    304 step-0 pairs with no other explanation
    bucket                                             pairs  sole  local  median
      the disc never settled after the deal              201   139     75     138
      two deals in one record (it covers two hands)       55    39     29     164
      the right seat WAS read as the disc, and outvoted   33    28     18     314
      the right seat was never read as the disc at all    15    17     10     192

Two thirds of the residue is one thing, and it is not the detector: the disc
was read, and the record declined to believe it. `_hand` believes the post-deal
span when one value SETTLES there -- `_stable_buttons`, one seat held for
BUTTON_HOLD_S -- and `_stable_buttons` counts a run by exact equality, where
`None` is a value like any other. So an unread frame breaks a run exactly as a
different seat would. A disc read twenty times after the deal, every read the
same seat, with a blank frame between each, never settles; the record falls
back to the modal over the WHOLE record, the long pre-deal sweep outvotes the
hand's own disc, and it reads one seat behind -- 877f78a's exact failure,
surviving wherever the reads flicker.

`_runs` steps over gaps already, and its docstring says why: "the button is
occluded by the dealing animation at precisely the frame it moves, so treating
a gap as a change invents the transitions being looked for." The settle test
was never taught it.

So the unanimous case is added BESIDE the settle, not in place of it: where
every readable frame after the deal names ONE seat and there are BUTTON_HOLD_S
worth of them, that seat is the hand's disc.

### 41.1 Why unanimity and not a modal

A plain modal over the post-deal span is not a new idea here -- it is 8e17081,
measured and refuted (2 clean hands lost, 14 refusals added). It fails
differently from this: a modal picks a winner between two candidate seats,
which is a judgement about which read is wrong, and the span is exactly where
the next hand's disc shows up when the deal is detected late. Unanimity cannot
pick a winner. It fires only where the span holds no disagreement at all, and
the `readable >= hold` floor -- unchanged, and the measured guard that is worth
221 clean hands -- keeps the late-deal tail out, because a handful of frames
is not two seconds of reads.

Both cases are pinned in `test_the_disc_before_the_deal_is_the_last_hand_s_button`:
a gappy unanimous span now reads the hand's own disc, and the same span with
two seat-3 frames on the end still falls back. The first assertion fails
against the previous tracker (checked, not assumed).

### 41.2 Not measured yet, and what to run

501 tests green; no footage in the container. Re-run from a /tmp clone on the
Mac, no re-parse:

    python scripts/clean_census.py      ~/railbird-data/out/*.notes.jsonl.gz
    python scripts/unexplained_census.py ~/railbird-data/out/*.notes.jsonl.gz

The numbers to beat: button audit 2,417 hands / 986 sole, clean 2,772 of
12,382, and the 201-pair bucket above. A read that moves should SHRINK that
bucket and the audit together; a read that got noisier shows up as the fault
spreading into hands it never touched, which is how 8e17081 was caught.

### 41.3 MEASURED, and it bought nothing: +2 clean hands

71 artifacts, 12,382 hands. Clean 2,772 -> **2,774**. Button audit 2,417 ->
2,415 hands, sole 986 -> 983. The bucket it was aimed at: 201 pairs -> 201.
Nothing grew. (Two artifacts appeared in `out/` mid-run, one of them a
truncated gzip from a different parser version, so ±2 is noise either way.)

Two separate lessons, and the second is the useful one.

**The census could not have measured it.** `unexplained_census.settles` was a
copy of the tracker's settle test, so when the tracker's test changed the
census went on asking the old question. A census that duplicates the rule it
is measuring reports the rule, not the code. It now calls one helper that
asks `_hand`'s current question.

**The gap was not the reason the span fails to settle.** The repair was right
about `_stable_buttons` -- an unread frame does break a run that a gap should
not -- and that defect is real, pinned by a test, and worth keeping. It is
simply not what these 201 pairs are made of, or the clean count would have
moved. So the question "why was the post-deal span not kept" is now asked
properly, per record, with four answers that want four different repairs:

  - the disc was never read after the deal at all -> the detector
  - one seat, too few readable frames -> the `readable >= hold` floor, which
    is a measured guard worth 221 clean hands and does not move without a
    replacement for what it protects
  - several seats and too few frames -> both at once
  - several seats read, no run of `hold` -> the vote, and the only one of the
    four that a smarter read of the span can answer

Run `scripts/unexplained_census.py` for that table before building anything
else here. Guessing which of the four it is has now cost two attempts.

### 41.4 What the 303 records are made of, and the floor that conflated two things

The breakdown 41.3 asked for, per record whose post-deal span was not kept
(72 artifacts, 309 unexplained pairs, 303 records):

    one seat read, refused on frame count alone        69   median 4 readable
    several seats AND fewer than 16 readable frames   144   median 10
    several seats, 16+ readable, no run of 16          71   median 28
    the disc never read after the deal at all          19

Three quarters of it is the same shape: the disc was read a handful of times
in a record of 139 frames. It was not contradicted and it did not flicker
between seats -- it was simply rarely legible, and `readable >= hold` turned
that into a refusal.

That floor is a measured guard worth 221 clean hands and it is NOT being
removed. But read what it protects against: "where the deal is detected late
the TAIL is a handful of frames and can hold the NEXT hand's disc." That is a
statement about how much record follows the deal. The code asked it of how
often the disc was legible in that record, which is a different question, and
a long hand whose disc is readable four times fails a test aimed at a
three-frame tail.

So the two are now asked separately: the post-deal SPAN must cover
BUTTON_HOLD_S, which is the late-deal guard restated as what it means, and
within it the reads must be unanimous with at least PRESENCE_MIN_FRAMES of
them -- two agreeing and none disagreeing, the same floor presence uses. A
single read is still a misread. The late-deal tail still falls back, and
`test_the_disc_before_the_deal_is_the_last_hand_s_button` pins both.

Targeted: the 69. Not touched: the 144 and the 71, where the span holds more
than one candidate and choosing between them is a vote -- the thing 8e17081
refuted. The rules can choose there without a vote (the disc advances one
occupied seat, so exactly one seat is legal, and asking whether THAT seat was
read is a prediction rather than a preference), but it borrows the audit's own
rule to set a value the audit then confirms, so it is a separate change and a
separate measurement, not this one.

### 41.5 One rule, one place

41.3 caught the census carrying a copy of the settle test and reporting the
old rule after the tracker's changed. The copy was fixed; the duplication was
not, so 41.4 landed and the census again reported the rule as it had been --
"one seat, but only 4 readable frames (needs 16)" on records the tracker had
by then started keeping. Twice is a pattern, and the pattern is the copy.

`tracker.post_deal_button` is now the only place the question is asked. It
returns the seat, the reason it could not be read, how many frames read a
disc, and the settled set `_validity` counts; `_hand` and
`scripts/unexplained_census.py` both call it. A census that duplicates the
rule it measures reports the rule.

Nothing about the decision changed here, so the A/B in flight (ce661a4
against its parent 80faefb, over a frozen 70-artifact subset) still measures
41.4 and is the number that says whether to keep it.

### 41.6 The split frame floor is REVERTED: A/B says it buys nothing

Measured properly this time -- both commits over the SAME frozen 70-artifact
subset (the two artifacts written mid-ingest excluded), same interpreter, one
commit apart, `clean_census.py`, which replays the tracker rather than reading
the stored records:

    rule                                   clean    button hands   button sole
    41.4, the split floor (ce661a4)         2773            2427           982
    its parent (80faefb)                    2774            2415           983

So it costs one clean hand and puts TWELVE more onto the button fault. Every
other row moved by 1 to 5 hands, which is tie-break noise in which read wins a
vote, and nothing spread.

Reverted. What is worth keeping is the reason, because it generalises: those
twelve hands are newly BELIEVED thin reads that then contradicted a
neighbour. A disc read three times in a 139-frame record is often read wrong,
so believing it creates fresh contradictions about as fast as it clears old
ones. "The disc was read and we refused it" is not, on its own, an argument
that the read was right.

That is now the third refuted attempt on this surface (8e17081 the post-deal
modal, 6fa5006 the two-frame settle, this), and they fail the same way:
**nothing that rests on the record's own reads alone can improve this button,
because the reads are what is thin.** The remaining 215 of 303 records -- two
or three different seats read after the deal -- are worse on that measure, not
better, so a vote among them is not the next thing to try.

What has not been tried is evidence from outside the record. The rules give
one: the disc advances exactly one occupied seat, so given the previous hand's
button exactly ONE seat is legal, and asking whether THAT seat appears among
this record's post-deal reads is a prediction the pixels can refute, not a
preference between candidates. It is also the audit's own rule, so a hand
repaired that way is corroborated by construction and the audit's later
agreement with it means nothing -- which is a real cost and has to be written
on the hand, not forgotten. Worth one measured attempt; not worth shipping
unmeasured.

An earlier reading of this change -- "the sole rate got worse, 7.9% -> 14.5%"
-- came from the growing corpus, and is WITHDRAWN. It was entirely the two
mid-ingest artifacts: on the frozen subset the same commit gives 2427/982
against 2415/983. Do not measure a continuity change against an artifact that
is still being written.

### 41.7 Where the button work stands

Shipped and kept: blame localisation on a step-0 pair (38), the gap-tolerant
settle (41, +2 clean, principled and free), one rule in one place (41.5).
Shipped and reverted: the split frame floor (41.6).
Refuted earlier, on `BUTTON_HOLD_S` itself: the two-frame settle, the
post-deal modal.
Open, in order of what the census says is left: the 215 multi-candidate
records (hostile to any vote), the 57 two-deal records (a boundary problem,
not a button one), 22 records where the disc was never read after the deal at
all (a detector problem).

### 41.8 Why 41.4 bought nothing: it was aimed at three records

The last census run (e6b030a, i.e. WITH the split floor, same frozen 70) says
what the A/B could not. The one-seat family -- records refused although the
disc was never contradicted -- fell from ~78 of 303 to 60 of 291, and in all
but THREE of those 60 the post-deal SPAN itself is under sixteen frames,
mostly one to twelve. So the leg that refuses them is "the span covers two
seconds", not "two reads agree", and the rarely-legible disc the change was
built for is three records out of three hundred.

That is the whole explanation of 41.6's null result, and it also says where
this fault actually lives. A record whose span after the deal is four frames
long is a record that is almost entirely PRE-deal: the cards go out at its
very end. That is a boundary sitting too early, not a button misread, and the
same reading applies to the 55 two-deal pairs from the other direction. The
residue of the button audit is mostly boundary-shaped.

What remains that is genuinely about the disc: 70 records where it was read
in two to six different seats after the deal and never held one for sixteen
frames, and 20 where it was never read after the deal at all. The first is
hostile to a vote (41.6), the second is a detector question.

So the button audit is done as a rules problem. The next move on it is either
`hand_boundaries` -- which belongs with the ingest work, not here -- or the
disc detector in `seats.py`.

## 42. A stack that grows is a hand that ended (2026-12-17)

The money channel refuses about a third of flag-free hands for summing to
MORE than the pot caption. Nine measurement rounds went at it from the seats'
side and every one of them failed; this one came from the records' side and
is the biggest single gain on clean hands in the thread: **3,257 -> 3,991**,
measured by `clean_census.py` replaying the same 74 artifacts with and
without the change.

### 42.1 What it is

`tracker.hand_boundaries` had four signals -- the button, the board, the
lit-seat count and the pot -- and none of them reads the STACKS. A seat's
stack can only FALL while a hand is being played: chips leave it for the
middle and nothing comes back until a pot is awarded. So a stack seen to grow,
and hold the higher value, is a hand that has just ended.

Every way a stack can grow is a between-hands event, which is what makes it
safe to believe as a boundary: a pot won, a top-up (GG will not allow one
mid-hand), or a different player taking the chair. None can happen while
cards are out, so a boundary at a rise cannot land inside a hand.

`_risen` believes a rise the way the board clearing is believed, because the
failure mode is the same -- a misread pops straight back. The higher value
must be corroborated by a later read, nothing inside `STACK_HOLD_S` may fall
back to the level it came from, and reads are compared to the running MINIMUM
rather than to the neighbouring frame. `RISE_TOL = 0.02` keeps the big-stack
case honest: 100 BB read as 101 is a damaged glyph, not a pot. An unread
frame is left as a gap and stepped over rather than carried forward, unlike
the board and the lit count -- those are carried because a missing reading
there reads as a positive statement (empty felt, nobody holding cards) and a
stack has no such default.

### 42.2 What pointed at it

The strongest discriminator found in nine rounds. Overshooting hands carry a
rise in some seat's series on 77% of hands against 40% of the hands that
reconcile and 23% of those that come up short; they have three or more seats
paying on 69% against 26%; and they hold a median 68 frames of their own flop
against 107.

Note the argument that is NOT load-bearing, having been stated wrongly once:
"two seats grew, so two pots were awarded, so two hands" is false. A split
pot grows two stacks in one award. The signal rests only on the rule in 42.1.

### 42.3 Trimming the MONEY at the rise: measured and refused

The obvious repair is to charge a seat only what it had committed before its
own stack grew (`SeatCommitment.amount_before_rise`). Scored over 72
recordings it wins 6 flag-free hands and costs 229; applied only to a seat the
pot already calls impossible, 3 against 54. Both reconcile fewer hands than
reading the fall as it stands. **Do not rebuild it.** The arithmetic says why:
the pot target is read over the same frames, so trimming the seats while the
target still spans both hands leaves the hand SHORT instead of over. The
record has to be cut, not the money.

### 42.4 Where the cut goes, and the placement that was reverted

At the rise, the ended hand loses the frames showing its pot being awarded.
That costs something real and it is recorded rather than hidden: "players
still holding cards with no showdown" goes from 1.1% of hands to 10.4%. For a
hand that never saw a flop, the award caption is also the only reading of the
pot it ever gets (`commitments._final_target`).

Returning the CORROBORATING read instead was built to fix that, measured, and
REVERTED (685b7f2, undone in 3f86715). It made the fault it aimed at WORSE,
10.4% -> 13.5%, and cost 117 clean hands (3,991 -> 3,874). The reason rules
out the whole family of placements taken from the stack series: a plate goes
unread for long stretches, so "one read later" is not one frame later, and
the boundary lands past the NEXT DEAL -- the record then holds its own hand's
end plus the next hand's deal, which is the same fault from the other side.
One event early, or two events late, with no read in between.

If the ended hand is to keep its award, the fix belongs in where a candidate
SLIDES to. The empty-felt rule walks a candidate BACKWARD to the sweep before
it, which is right for a button read recognised late and wrong for a pot
award, since an award already sits at the sweep. That is a change to the
placement rule, not to which read the candidate is taken from.

### 42.5 Method, which cost an almost-revert

**Measure a tracker change against its own PARENT over the same files.** The
first reading of this change compared 3,835 clean against the 3,850 from the
last corpus rebuild and called it a regression. It was not a comparison: a
`railbird ingest` was running on the same machine throughout, and the corpus
gained artifacts and thousands of hands between the two measurements. Against
its own parent on the same glob the change wins by 578, and over a frozen
copy of the corpus -- the only way to A/B while an ingest is writing -- by
734.

## 43. What the overshoot is not, after eleven rounds (2026-12-17)

Section 42's boundary work bought 734 clean hands and did NOT move the money.
Measured over a frozen copy of the corpus, 74 artifacts: 1,149 of 3,284
flag-free hands with a pot target reconcile (35.0%) and **1,557 still
overshoot, at a median 245.20 BB**. It remains the top block on every preflop
statistic. This section is the list of what it is not, so none of it is
measured a second time.

### 43.1 The shape, which every candidate has to fit

- three or more seats paying on 59% of them, against 23% of the hands that
  reconcile;
- each impossible seat charged a median 78% of its opening stack (the floor
  sits at 0.22 of the opening read, and the bottom four deciles are under
  0.08 -- bet-sized, not stack-sized);
- against a median 3.90 BB of room in the pot;
- in a record spanning a median 165 frames against 316, with a similar NUMBER
  of readings (about 40 either way);
- holding a median 70 frames of its own flop against 105;
- checked against the award caption, not the flop's, on 76% against 56%;
- containing a stack seen to grow and hold on 63%, against 29%.

Several players each losing four fifths of a stack inside twenty seconds, for
a pot worth four big blinds, is not poker and not one misread digit.

### 43.2 Refuted this round, with numbers

- **A target with no room in it.** Real but small: 9.4% of overshooting hands
  against 1.7% of reconciling ones. The award caption standing in the next
  record's pre-deal frames is not the repair either -- `pre_deal_pots` is only
  recorded where a deal was located, 68% of these have no deal caption, so the
  test fired on 4 of 140 and reconciled none.
- **The whole ring read one chair along.** 0 of 1,557 hands have every
  impossible seat sitting on its neighbour's stack in the same direction. The
  per-seat figures invite the opposite conclusion and must not be trusted: the
  floor is the next seat's opening stack on 4.4% and the previous seat's on
  4.6% against 10.7% for ANY other seat, but the median hand has three paying
  seats, so both "others" ARE the neighbours.
- **A few bad recordings.** The top 3 of 37 hold 30% of it and the top 10 hold
  54%; every recording has some. The per-recording table is bimodal -- one
  band at 70-95% over with 3-15% reconciling, another at 14-35% over with
  50-82% -- and the bad band is not the small recordings (two of the largest,
  540 and 449 hands, sit at 78.0% and 74.4%).
- **Trimming the money at a stack rise.** 4 wins against 204 costs; 0 against
  56 when applied only to seats the pot calls impossible. See 42.3.
- **Thinly-read long records.** Inverted: these are the SHORT records, 165
  frames against 316, read once per 4.2 frames against 6.8. The thin-reading
  tail is not where the overshoot lives -- its top decile is 14.5 frames per
  read against 14.2 for hands that reconcile. Capture sparseness is not the
  explanation.
- **Two windows filed under one table.** The density gap made this the only
  candidate that PREDICTED a doubled reading rate rather than merely
  coexisting with it, and it is flat zero: no outcome has a single hand whose
  session read its table twice in one frame, verified a second time straight
  off the notes over the three worst recordings. The density is not a doubling
  at all -- the read COUNT is about 40 either way and it is the span that
  halves.

### 43.3 Where it has to go next

Every lead the stored notes can answer is now spent. What is left is a
question about pixels: for roughly half the impossible seats the floor is
bet-sized rather than stack-sized, which is what reading a seat's CHIPS label
in place of its stack would produce, and `SeatCommitment.chips` cannot test it
-- the label is read on only 19% of seats, so "the floor is what this seat's
chips were read at" measuring 0.2% is a statement about the label's read rate
and not about the hypothesis. Deciding it needs the frames, which means
evidence crops or a re-parse rather than a replay.

## 44. One table, two windows: 357 hands sharing an id (2026-12-17)

Found while chasing two anomalies that turned out to be one bug. After the
validity fix (section 43's round), the corpus loaded `23,773 hands` and the
`hands` table held `23,416` — 357 short, the same number twice — and 35 hands
were still `validity = 'ok'` while carrying a demoting fault.

**Both are one cause.** GG lets a table be open in two windows at once, and
`table_sessions` groups observations by the TABLE's identity, so both windows'
readings of one frame land in the same session **with the same frame index**.
`build_hands` cut a group wherever an observation's frame was a boundary and
tested every observation, so the second reading of a boundary frame opened a
second group: a one-frame phantom hand whose `frame_start` is the real hand's.
`hand_id` is `sha1(video_id, table_session_id, frame_start)` — so the phantom
and the real hand got the SAME id.

Downstream, `db/load.py` upserts `hands` on that primary key and inserts
`occlusions` rows plainly, so one row survived with whichever validity loaded
last while BOTH hands' faults piled under its id. That is how a hand with
nothing wrong with it came back `ok` carrying its twin's `incomplete record`.

Measured on the corpus before the fix:

    duplicated ids            357   (of 23,773 hands)
    extra rows                357
    all in one recording      ce5375402ccd65cd
    pairs sharing frame_start 357 of 357
    pairs with one one-frame hand  357 of 357
    pairs with consecutive hand_no 357 of 357
    the 35 `ok`-with-a-fault hands that are such a pair:  35 of 35

So every duplicate had the predicted shape, and the 35 are a strict subset.

**Fixed in `tracker._one_per_frame`:** one reading per frame per session. Which
reading survives is decided by what the window shows and not by its slot — a
window cut off at the capture edge loses plates and cards (docs/capture.md), so
an unclipped reading wins, then the one that read more stacks, more seats, and
a pot. A synthetic test draws one table in two windows across a boundary and
asserts the hands and their spans are identical to the one-window parse, with
unique ids; it fails against the parent.

**`load_hands` now returns the number of ROWS written** rather than the records
offered. Counting the records reported a total the table does not hold, with
nothing to say where the difference went — the loader could not have surfaced
this, and now it would.

Two things this does NOT say. It is not the "two windows filled one table
session" hypothesis the overshoot census tested and found flat zero (section
43): that asked whether a session's spans came from two windows and was
measured per hand, which is blind to two readings of the same frame. And the
duplicate readings were doubling the per-frame series feeding the money and
action channels on that recording — `actions sampled at 34 frames over 25` is
its signature — so anything measured on `ce5375402ccd65cd` before this fix is
suspect, and that recording is recent (the `new4` batch).

## 45. Why a clean hand scores nothing postflop, by reason (2026-12-23)

The postflop half of the battery sits below its own `min_n` even for the
hero on the whole corpus (CBet Flop n~61 against 93), and the diagnosis
stopped at four counts per street: reached, bounded, reconciled, replayed
(section 16.4, `scripts/path_census.py`). Those say a street was lost. They
do not say to what, and the two halves of "to what" were both invisible:

* **`path_void` is one number covering eight clauses.** `paths.read`
  answered Path-or-None, so a street refused for an all-in it cannot
  represent and a street refused because the frames contradict its raiser
  were the same fact. They want opposite repairs.
* **Most ways a street is lost never reach `path_void` at all.** It is
  written only where `paths.read` was CALLED. A street whose money did not
  reconcile, whose presence flags show fewer than two seats, whose money
  comes from a seat the cards say was gone, or a hand with no corroborated
  button, all drop out above it leaving no mark.

So the instrument first, no repair yet:

* `paths.read_why` returns `(path, reason)` with the reason named from
  `paths.REFUSALS`; `read` is unchanged and still answers Path-or-None, so
  nothing downstream moves.
* `post.flags` takes an optional `trace` list and appends one row per street
  saying how far it got (`post.DROPS` plus the refusal names). Diagnostics
  only -- no column, no schema change.
* `scripts/postflop_census.py` ranks the reasons over the stored JSONL. No
  video, no database, no re-parse.

One distinction the census makes that the funnel could not: a street with no
money channel is split into a hand that ENDED earlier, which is not a loss,
and a street the presence flags say was PLAYED with no channel on it, which
is a board-read loss and is counted.

NOT YET MEASURED -- there is no corpus in the container this was written in.

## 46. PT4's two narrower fold questions (2026-12-23)

Two cells of the popup were drawn empty because our nearest stat was not the
one PT4 names. Neither needed a new read: both are the existing replay asked
a narrower question.

**Fold to Raise After CBet.** `fold_raise_<x>` is folding to a raise from
anyone for any reason -- after calling a donk bet, in a limped pot, as the
fourth bet of a street. PT4 means the continuation bettor folding to a raise
of its OWN bet, which is a different spot and the one players read off.
`fold_raise_cbet_<x>` is that subset (`db/post._raised_cbet`): the seat whose
`cbet_<x>` is 1, answering the first raise over it. Only the FIRST raise is
scored -- a cbettor that called a raise and then folded to a re-raise was
asked twice, and ORing the two turns into one flag would record a fold it did
not make to the raise this stat names. The wider stat stays beside it.

**Fold to Flop/Turn Float Bet.** The float itself was already identified
(`db/post._float`); who faced it was not recorded. `fold_float_<x>`
(`db/post._vs_float`) is every seat asked after the float with that float
standing as the only raise. Once somebody raises it, `raises_standing` is 2
and the next seat is answering the raise instead, which is Fold to Raise. The
flag is named for the street the float was BET on, as the float itself is, so
our `fold_float_t` is PT4's "Fold to Flop Float Bet" -- the same one-street
shift section 38 records for the float.

Both inherit the street's own gates and nothing more: the street's money had
to reconcile against the difference of two pot captions and the replay had to
close. NOT YET MEASURED ON FOOTAGE -- these are new columns, so they fill on
the next load, not on the database as it stands.
## 47. The hands behind a number (2026-12-22)

Every value on the stats page is now a link to the seat-hands it counted.
`db/battery.stat_hands` answers it and `server.app` serves it at
`/api/stat-hands/{key}`; the panel is `HandsBehind` in `web/src/components.jsx`
and opens over the page rather than inside the grid.

Three things about it are deliberate.

**The list is the DENOMINATOR's rows, not the numerator's.** A rate is only
checkable against the opportunities it declined: a list of the hands somebody
3bet says nothing about whether the other hands were really chances to 3bet,
which is where a flag-model bug would be. Each row says what it contributed —
yes or no for a rate, its two counts for AF, its value for a count or a mean.

**It is gated from the same terms as the aggregate.** `_hand_terms` builds the
`IS NOT NULL` pair that `Rate.select` filters on, and the query repeats
`validity = 'ok'`, `vpip_opp = 1` and the table size that `_battery` uses, with
the same subject predicate (`player_subject` / `hero_subject`, factored out of
the two batteries for this). The rows therefore sum back to the `k` and `n`
printed above them, and `test_stat_hands_lists_the_hands_behind_a_number`
pins the two together. A hand list that quietly disagrees with its number is
worse than none, because both look authoritative.

**A positional cell passes its raw buckets, not its PT4 column.** Our
`position` is seats off the button and PT4's columns are groups of those
(section 38, `lib/pt4.POS_GROUPS`); the browser already knows the mapping, so
the click sends the bucket list and the server filters `s.position IN (...)`
rather than learning the grouping a second time.

## 48. 3Bet VS Position: the same 3bets, grouped by who opened (2026-12-23)

The last empty row of PT4's preflop matrix. 3Bet BY Position says what a
player was willing to 3bet WITH; 3Bet VS Position says who it was willing to
do it TO, and the two read differently -- 3betting a button open is the
ordinary play, 3betting an early open is not.

It needed no new read. `db/ladder._three_bet` already names the opener -- the
opportunity itself rests on naming it -- so the opener's position is written
onto every seat-hand of that opportunity as `p_3bet_vs`, a DIMENSION beside
`position` and not a statistic. Both readings fill it: the replay
(`_from_path`, off `path.raisers[0]`) and the final-totals fallback
(`_legacy`). `db/stats.rows` passes its own seat->position map down rather
than letting ladder.py re-derive it, so the blind pinning stays written in one
place.

`battery._positions_vs` is the second split, over the 3bet alone -- it is the
one decision of ours whose opponent the replay names, and the popup asks for
no other. Same numerator and denominator as the BY row, so the two Total cells
agree and the buckets of each sum to the same n; a test pins that.

On the page, a row in `web/src/lib/pt4.js` marked `vs: true` reads its cells
from `positions_vs` (`components.jsx` `Matrix`). Those cells are not
click-through to the hands behind them: the drill-down filters on `position`,
which for this row would name the wrong seat.

New column, so it fills on the next load. Nothing in it is gated beyond what
3Bet% already is -- a seat-hand with a 3bet opportunity has a corroborated
button, which is what gives it a position to record.

## 49. A street read without knowing who had the button (2026-12-23)

Section 45's census, over 4,318 clean hands:

```
  no ring (button not corroborated)    1531    35.5%
  preflop aggressor named               662    15.3%

FLOP  2787 street-hands reached the funnel
  hand ended before this street        1682   60.4%
  SCORED                                661   23.7%
  money refused                         179    6.4%
  fewer than two seats seen             127    4.6%
  folded a survivor                      64    2.3%
  street played, no money channel        57    2.0%
  level unconsumed                       14    0.5%
  chips unplaced / all-in for less        3    0.1%

RANKED over all three streets -- street-hands lost
  money refused                         295
  street played, no money channel       276
  fewer than two seats seen             254
  folded a survivor                     110
  level unconsumed                       18
  chips unplaced / all-in / absent seat    7
```

Three findings, in order of size:

1. **The biggest loss in the postflop funnel is the BUTTON, and it is not
   postflop.** 1,531 clean hands (35.5%) score nothing after the flop because
   `stats.ring` refuses, before any street is looked at.
2. **The replay itself is not the problem.** 25 street-hands over the whole
   corpus fail its self-check, against 295 to the money and 276 to a street
   played with no money channel. The pt4-gap note that "the replay refuses as
   many reconciled streets as the money channel refuses streets" is from
   2026-12-13 and no longer holds: `refused by presence` (110) is most of
   what `path_void` now counts, and that is the `_folded_a_survivor` veto
   doing its job rather than a defect.
3. **60% of clean hands end preflop**, which is normal poker and not a fault.
   The census separates it from a street the presence flags say was PLAYED
   with no channel on it, which is a board-read loss and is counted.

### Unique closure: REFUTED, with numbers
The postflop replay does not need to know who the button is. It needs to know
where the lap starts, and that is one of a handful of rotations of the live
seats (dealt seats sorted ascending are already clockwise). The first rule
tried was: accept the street where exactly ONE rotation closes.

`scripts/rotation_probe.py`, over the 1,208 streets that score today with a
corroborated button, where the true rotation is known:

```
  unique + right                    0    0.0%
  unique + WRONG                    0    0.0%
  ambiguous, flags AGREE          663   54.9%
  ambiguous, flags DIFFER         545   45.1%
  none                              0    0.0%
```

Zero in both directions. EVERY rotation closes EVERY time, and the reason is
structural rather than a tuning failure: postflop every seat starts owing
nothing, so any starting seat tells a legal story, and `_deferring` reads who
moved first off the FRAMES, not off the order. Do not re-run this rule.

### What replaced it: fill the cells the button cannot change
The same run says 54.9% of those streets come out with the same flags
whichever rotation is taken. On those the button is not a missing input: it
cannot change the answer. So `post._invariant` replays every rotation and
keeps a column where they all agree, withholding one where they differ.

Column by column, not all-or-nothing. All-or-nothing was tried first and is
worse for no gain in honesty: an ordinary bet-and-call disagrees only on
`af_<street>_check`, because the seat that did not bet either checked first or
was simply not asked before the bet landed, and voiding the street over that
throws away the fold and call columns every rotation agrees on.

Withheld entirely on a buttonless street, by construction: everything needing
the preflop aggressor (the whole cbet family, donk, probe, delayed cbet) and
everything carried from the street before (float, barrel), because those ask
WHO did something, which is what this reading does not claim to know. Nothing
is carried out of such a street either.

## 50. One blank board read ends every street after it (2026-12-23)

Section 49 left three board-shaped reasons ahead of the money check.
`scripts/street_gap_census.py` splits them over the 74 stored recordings:

```
FLOP   no channel 95   (length never read 87, board went back 8)
       under two seats 222 (seats never read 101, everyone else folded 121)
TURN   no channel 147  (length never read 73, board went back 74)
       under two seats 118 (57 / 61)
RIVER  no channel 142  (length never read 0, board went back 142)
       under two seats 90  (49 / 41)

WHERE street_spans STOPS            595 breaks
  back to nothing 388   back to 3 135   back to 4 66   back to 5 6
  board returns higher 484
  run of 1 173   run of 2 58   run of 3 37   run of 4+ 327
  frames lost 83,127
```

Three things fall out:

1. **The two causes trade places down the streets.** The flop's missing
   channel is the card detector (87 of 95). The river's is entirely the
   stitch (142 of 142, zero detector). The turn is half and half. A stop
   costs every LATER street, so the further down the hand, the more of the
   loss is inherited rather than its own.
2. **`under two seats` is mostly not a loss at all.** 223 of 430 are
   `everyone else folded` -- a street that really was heads-up. The real
   loss is the 207 where seats were never read.
3. **Two thirds of the stops are a board read that came back EMPTY.** 388
   of 595, against 207 for a genuine regression to 3, 4 or 5 cards. And 484
   of 595 see the board come back higher afterwards, so four times in five
   the record goes on to show the street that was thrown away.

### The fix: zero cards is a failed read, not a return to preflop
`BY_BOARD` maps 0 to `preflop`, so an empty board read once the board has
come down looked like the hand rewinding and `street_spans` stopped. One and
two cards were ALREADY skipped as unreadable -- the asymmetry was not a
decision, it is that 0 happens to be a legal board length. So zero is now
skipped too, once a later street has begun.

No frame threshold, deliberately. A "tolerate a run shorter than N frames"
rule was the obvious alternative and the census argues against it: 327 of
595 runs are 4+ frames, so a short-flicker tolerance buys under half of them
and needs a number nobody can defend. The empty-read rule needs no number.

What stops this merging two hands that the boundary detector missed: the
money. A street is read only where its commitments reconcile against the
DIFFERENCE of two pot captions, and two hands' chips in one span do not.
A real board regression (4 cards then 3) still stops the walk; a test pins
both halves.

### 50.1 The census was reporting the old rule

A/B of cc5c143 against its parent over the 74 recordings, `board went back`:
flop 8 -> 1, turn 74 -> 2, river 142 -> 67, **224 -> 70**. Netting out
`everyone else folded`, the genuine street losses fell on every street:
flop 196 -> 189, turn 204 -> 135, river 191 -> 128, **591 -> 452**.
`seats never read` rose by 15 on the turn and river: streets that used to
die at the stitch now survive far enough to be judged on their seat reads,
and some fail there. Reclassification, and paid for many times over.

The `WHERE street_spans STOPS` block did not move at all, because
`scripts/street_gap_census.py` carried its OWN COPY of the walk. This is the
third time a measurement has been made against a copied rule in this
project (`tracker.post_deal_button`, twice). `street_spans` now takes an
optional `stops` list and the census asks the real walk. One rule, one
place -- do not copy it into a script again.

## 51. The slow load is name matching, not the loader (2026-12-23)

Loading the corpus after the section 50 rebuild was killed twice at a 2-hour
cap, against about 13 minutes before. Profiled on three artifacts rather than
guessed at:

```
  cmd_load 3.512s -> pipeline.relink 3.041 -> registry.resolve 2.885
    builtins.max        153,780 calls   1.753 cumulative
    registry.similarity 101,877 calls   1.677
    difflib.ratio        74,583 calls   1.168
    find_longest_match  187,634 calls   0.518 tottime  <- largest leaf
  db/load.py:load_hands  0.456s of 3.512   _load_hand 0.449 over 374 hands
```

**The loader is not the cost. Identity resolution is.** Three facts settle
what it is and is not:

1. **It is not any change made today.** Same three artifacts, same
   interpreter: cc5c143 1.51s, its parent 0078527 1.48s, 703ee67 1.52s. The
   blank board read and the other threads' new stat columns cost nothing
   here.
2. **It is superlinear in PLAYERS, not hands.** files/hands/players/seconds:
   3/816/243/3.56, 6/1856/505/13.24, 12/3222/690/35.55, 24/4705/947/70.62,
   48/6581/1040/115.04. Between the 6- and 12-file runs the players rise 37%
   and the time 169%; hands per second falls from 229 to 57.
3. On that curve the full 2,177-player corpus is 8-20 minutes, which matches
   the 13-minute load that worked. **So the 2-hour runs are not explained by
   the curve** and something further bites above ~1,000 players.

### What was done about it
`resolve`'s greedy pass asked `ratio()` of every distinct name of every
group. `_at_least` already had difflib's two exact upper bounds for
`_reconcile`'s verdict question, but the greedy pass needs a SCORE and so
could not use it. `best_similarity` is that question with a floor: every
caller compares the score against a threshold it can never fall below, so a
pair the bounds rule out needs no number, only a small one. The bounds are
`real_quick_ratio`/`quick_ratio` -- exact, not approximate -- and a test
asserts the bounded answer equals a plain max over every pair, or is under
the threshold on both sides.

Measured on a synthetic 5,400-observation corpus in the cloud container, 897
players out both ways: **71.4s -> 53-57s**. That container is noisy and
few-cored, so read it as "about a quarter off", not as a figure. It does not
touch the superlinearity, which is `_reconcile`'s group scan.

The test for the next attempt is the curve above, not a full load: the
48-file point takes two minutes and shows any improvement immediately.

### 50.2 APPLIED, and what it cost the flop

Corpus rebuilt and loaded 2026-12-23 at 01c3d44. 23,037 hands, validity
unchanged again (18,306 partial / 4,318 ok / 413 invalid) -- like the
buttonless read, this recovers no hand from `partial`, it was never a
validity question. Seat-hands with a street read:

```
                  before    after   change
  path_f_read      5,309    4,862     -447
  path_t_read      2,648    2,845     +197
  path_r_read      1,349    1,572     +223
```

Street-hands SCORED moved the other way: flop 766 -> 733, turn 410 -> 441,
river 211 -> 253, net +40. The two disagree because the flop's loss is
spread over more seats than the river's gain.

**The mechanism, and it is not a regression in the replay.** A record that
used to stop at the blank board had the flop as its LAST street, so the
flop's pot target was `TARGET_LAST` -- its own largest caption. Now a turn
follows it, so the target is `TARGET_OPENS`, the turn's opening caption less
the flop's. Same frames, same money, different question, and where the two
caption readings disagree the flop no longer reconciles. The flop's 33
street-hands went almost exactly to `money refused` (265 -> 295).

KEPT, for a reason that is about which stats are starved rather than about
the totals: the turn and river are the cells below `min_n`, the flop is the
one with a usable sample already, and the river's ENTIRE missing-money loss
was this stitch (142 of 142). Trading flop sample for turn and river sample
is the trade this whole section exists to make.

OPEN, and not answerable by more counting: whether the flops that stopped
reconciling were always wrong to reconcile. A handful of them on the manual
review page settles it. Backup before this: `~/railbird-data/before-blank-board`
(75 files, 465 MB).

### 51.1 MEASURED: 1.76x, and the 2-hour load is gone

48-file A/B at 01c3d44 against its parent, same artifacts, scratch database
deleted between runs: **115.07s -> 65.40s**, with 6,581 hands and 1,040
players BOTH sides -- exactness preserved, which is what the test asserts
and what a clustering change has to show. The full corpus then loaded in
**about 10 minutes** at 100% CPU, resolving to 2,177 players, the same count
as the database it replaced. Two runs before it were killed at a 2-hour cap
having written nothing.

Still open: the superlinearity itself (`_reconcile`'s group scan). The test
for it is the 48-file point, two minutes, not a full load.

## 52. Eight workers were doing the same OCR twice (2026-12-25)

The parse farms frames out to a process pool and the pool was capped at
`min(8, cpu_count - 1)`, which on this machine is 8 of 12 cores. The obvious
question was whether to use the other four. The answer is no, and the real
finding is underneath it.

MEASURED over one 30s span, 240 frames, identical output digest both ways:

```
  workers   wall    CPU (user)
     1     81.6s      92.5s
     8     25.7s     178.3s
```

**Eight workers burn 1.93x the CPU of one worker for byte-identical output.**
The pool was not doing extra work, it was doing the SAME work twice.
`ocr._CACHE` lives in a process; 75% of the crops on a frame are
byte-identical to one already read (`ocr.ocr_batch`); and frames were handed
out four to a batch, so worker k saw frames 32i+4k..32i+4k+4 and between its
batches the footage moved on 28 frames -- three and a half seconds at 8 fps.
The repeats were in another worker's cache. That is why eight workers bought
3.2x wall and not 8x, and why adding efficiency cores did nothing: 11 workers
ran 26.4s and 12 ran 24.4s against 8 at 23.5s-25.7s, inside the noise.

### The repair: a worker opens the video at its own span
Each task is now a contiguous span of footage, and the worker decodes it
itself with `iter_frames(start=, duration=)`. The parent decodes nothing.
A/B over one 300s span of recording 2026-12-16 9.07.46 PM, 2400 frames,
digest `caf119ab1e511b477312a7a1` both ways:

```
                   wall     CPU
  frame batches    311s    1788s
  spans            223s    1271s     -28% wall, -29% CPU
```

Three details that are not free choices:

* **Boundaries land on the sampling grid.** A span holds a whole number of
  frames at `fps`, so the next begins exactly where this one's samples stop.
  VERIFIED against ffmpeg -- 128 of 128 frames identical in `t_ms` and in
  pixels across a split -- and pinned by a test that tiles four shapes.
* **Four spans per worker, not one.** Seven spans over eight workers ran 249s
  against a 178s average: 40% of the wall waiting on one straggler. Fifteen
  spans over the same footage ran 223s for the same CPU. Shorter spans do not
  cost the cache, because a pool process is reused and `_CACHE` outlives the
  span that filled it (30 spans: 1329s CPU, 213s wall).
* **A span is capped at 240 frames** -- thirty seconds of footage -- because
  it is also the step the progress bar moves in. A span's frames all arrive
  together, so at 1600 frames the first tick came 253s into a recording with
  nothing on screen before it, and a parse that looks hung is the one failure
  this project has already been caught by (the Mac asleep mid-parse).

### Three repairs measured and refuted -- do not rebuild them
* **Raising `BATCH_BYTES`.** 128 MB a batch read 22.6s against 24.0s, inside
  the noise, and 256 MB read 26.8s -- worse. It cannot reach span-length
  locality anyway: a batch is held in memory twice, so 64 frames a batch is
  768 MB a batch and ten in flight is the machine.
* **Pinning tesseract to one OpenMP thread.** `OMP_THREAD_LIMIT=1` with 8
  workers read 23.6s against 23.5s. This build is not thread-parallel, so
  there was no oversubscription to fix.
* **Using all twelve cores.** Above. The extra four are efficiency cores.

### Also: one reduction instead of two
`windows._bottom_edge` took each row's mean as `.mean(axis=2).mean(axis=1)`,
which materialises a float64 array the size of the band and throws it away at
once. Reducing both axes in one call is 5.4x on that step (11.3ms against
2.1ms on a 1000x1170 band stack) and the two forms differ by 4e-14, which no
threshold in that function can see. It is 1% of the parse on its own -- the
profile that pointed at it was inflated by the profiler -- and it is in
because it is free.

### What is left
At 8 workers the machine is saturated: 199s of CPU against 27s of wall is
7.4x on 8 workers. The remaining gap to a single process's CPU/frame is span
boundaries, and the way to close it is a longer span, which trades against
the progress bar. Past that, the work itself has to shrink -- tesseract is
~90% of a frame -- and the cache is already removing three quarters of the
crops.

## 53. The two-deal residue is 0.1% of records (2026-12-25)

Section 38.1 named "two deals in one record" as the bucket of the button
audit's residue wanting a BOUNDARY repair rather than a read repair, and
measured it at 57 pairs on 2026-12-15. `scripts/two_deal_probe.py` asks what
became of the second deal in each such record. Over a fixed 25-artifact
subset, 7,431 records and 4,877 hands:

```
  10 records hold two or more deals inside their own span   (0.1%)
     an edge IS within MERGE_S of the second deal                 4
     empty felt at the deal, collapsed into the sweep             3
     dropped: board not empty, no empty felt behind it            3
```

Three dropped candidates in 4,877 hands. `clean_census.py` over the same
subset agrees from the other side: the fault "the button settles in N places,
so this is more than one hand in one record" is the SOLE reason 27 hands are
dirty, against 489 for the button audit.

**The 57 was real and has been paid off since**, by the stack-rise boundary
signal (41), the blank-board fix (50) and the buttonless-street work (49) --
not by anything aimed at it. Do not open it again without re-running the
probe.

### The trap in measuring it
The dealing animation lights the plates in two steps and reads as two rises
about a second apart, so `_deal_indices` returns two deals for almost every
ordinary hand. A probe that does not coalesce them reports nearly every
record as a two-deal record: on the twelve smallest artifacts, before
coalescing, every single "two deal" record was such a pair 8 to 12 frames
apart with its boundary correctly placed. The probe coalesces anything closer
together than MERGE_S, which is the same distance `hand_boundaries` merges
candidates at.

### The ranking it leaves, same 25 artifacts, 4,714 hands, 1,234 clean (26.2%)
Hands where the fault is the SOLE reason the hand is dirty:

```
  button read as seat N, not one seat on from the hand before      489
  only one of two hole cards read                                  282
  seats present but unreadable                                     158
  button seat never read                                           123
  hand begins before the observed span                             117
  hand ends after the observed span                                106
  board shows N cards, which no street deals                        61
  N players holding cards with no showdown                          60
  no action of any kind was observed                                55
  hero seat never read                                              45
  card read in two places at once                                   28
  the button settles in N places (two hands in one record)          27
```

The button is still the top gate and is now worth more than twice the next
thing (`the-button-is-the-top-gate`). The two session-edge flags together are
223, but they are a census of SESSION EDGES rather than of hands (40), and
the 60s rejoin has already taken the cheap part of them (`edge-rejoin-census`).

## 54. The postflop ranking on the whole corpus, rebuilt (2026-12-30)

Section 45's census had never run on footage and section 49 ran it over the
74 recordings as their artifacts stood. Both of those read the STORED JSONL,
which is written at parse time, so they report the parser that wrote the
artifact rather than the code in the checkout -- which is why the numbers did
not move when the blank-board fix (50) landed. This is the census after a
`rebuild` of every artifact from its notes through current code, over 112
recordings: 27,372 hands, 5,122 clean.

```
  no ring (button not corroborated)     299     5.8%
  preflop aggressor named               824    16.1%

RANKED over all three streets -- street-hands lost
  money refused                         589
  fewer than two seats seen             519
  street played, no money channel       287
  folded a survivor                     143
  level unconsumed                       41
  chips unplaced / all-in / absent seat   11
```

**The button gate has collapsed.** 35.5% of clean hands could score nothing
postflop in section 49 because `stats.ring` refused; it is 5.8% now. That is
the buttonless-street work (49) doing what it was built for, and it is the
largest single movement the postflop funnel has recorded.

What that promotes: the money check is the top loss at 589, and the presence
read is second at 519 -- though section 50 splits the second roughly in half
into streets that really were heads-up, which cost nothing, and seats that
were never read, which do. So the honest order is the money check, then about
250 presence-read misses, then 287 board reads.

**The rebuild did not move the clean count**: 27,410 hands and 5,124 clean
before, 27,372 and 5,122 after. It was never going to -- the blank-board and
buttonless-street fixes change what a clean hand can SCORE, not whether a
hand is clean. Both numbers belong in any report of a rebuild, because the
clean count alone reads as "nothing happened".

### The new footage reads like the old
38 recordings from Dec 16 to Dec 27, ingested 2026-12-25 to 30: 4,373 hands,
806 clean, 18.4%, against 18.7% over the 74 recordings to Dec 15. The two
frame-read fixes that have never been measured on the corpus -- the half-read
hole card and the window bottom border -- are in the parser that read the new
footage and are not in the artifacts of the old. If they were worth much, the
new recordings would come out visibly cleaner. They do not. It is a
comparison between different sessions and not proof, but it is evidence
against a reingest being the next thing to spend a day on.

## 55. The reingest pays, but in hand COUNT and not in the clean rate (2026-12-30)

Section 54 closed with the new footage reading 18.4% clean against the old
18.7% and called that evidence against a reingest. This is the same question
asked three ways instead of one, and the conclusion reverses.

### 55.1 Which parser read what, from the database rather than the docs
`videos.parser_version` settles the attribution the comparison rests on:

```
  v1-5a8c0a07  70 recordings  run Dec 14-15   NEITHER fix
  v1-b02b73a6   4 recordings  run Dec 16      hole-card fix only
  v1-9ec7ddfd  17 recordings  run Dec 26      both
  v1-9ae0ab00  21 recordings  run Dec 28-30   both
```

So "the old 74" is 70 + 4, and 70 of them have neither the hole-card corner
dedupe (7196f05) nor the window bottom border (1a8c60b).

### 55.2 The clean rate is flat because the two sets are not comparable
Replayed through current code, 74 old against 38 new: 18.7% against 18.4%,
which is section 54's number. But the captures differ -- 2634x1041 mean
against 3041x1026, and 1701s mean duration against 594s. Restricted to the
captures that match (OLD 41 recordings at ~3294x1036, NEW 33 at ~3208x1038):

```
  OLD  10644 hands  1637 clean  15.4%
  NEW   3463 hands   632 clean  18.3%
```

The flat rate was a mix of capture sizes. Matched, the new footage is three
points cleaner, and the per-family deltas point at ONE of the two fixes --
sole-reason flags per 1,000 hands:

```
  button not one seat on (position)    114.5 -> 88.9
  seats present but unreadable         48.6  -> 23.7
  hero seat never read                 17.0  -> 7.8
  only one of two hole cards read      36.6  -> 80.9   WRONG WAY
```

The first three are the window-height signature exactly: a squashed window
loses the ring match, `assign_seat_indices` falls back to RANKING plates, and
the table is renumbered (`seat-numbers-shift-on-a-missed-plate`). The fourth
is the fix that was supposed to help.

### 55.3 The same-footage A/B, which is the only one that proves anything
Four old recordings (881121bc, 88aa0597, 532c2972, 820eeb2e; 203-297s,
~3294x1036) re-parsed from video at HEAD into a scratch directory, censused
against their own stored notes. Identical frames and identical table-reads --
6592 both on the first -- and 13% more SEAT reads. Hands CARRYING each fault,
absolute:

```
                                       before  after
  seats present but unreadable            129     60
  button not one seat on                   97     19
  button seat never read                   54     41
  hand begins before the observed span     54     41
  only one of two hole cards read          53     57   <- flat
  no action of any kind observed           46     23
  board shows N cards no street deals      42     28
  N players holding cards, no showdown     34     10
  hero seat never read                     19     10
```

Every family falls except the hole card, which does not move. **The corner
dedupe buys nothing measurable on this footage and the window border buys a
great deal.** Do not spend another day on the corner rule.

### 55.4 What the reingest actually recovers: the hand count
The headline is not in the table above. On those four recordings the stored
notes replay to **355 hands and the re-parse to 165**, over the same 7,936
frames, with table SESSIONS almost unchanged (15 -> 14, 9 -> 7). The split is
inside the session, not between sessions.

165 is the right number. Clean hands in the database average 28.1s end to
end, and 992 video-seconds at ~5 tables is 4,960 table-seconds, which at 28s
is about 177 hands. 355 is twice the hand rate the corpus itself measures.

Two things follow, and they matter more than the clean rate:
- **The old corpus over-counts hands by roughly two to one.** Every
  denominator taken from those 74 recordings is inflated by records that are
  fragments of one hand. The clean COUNT is inflated the same way -- 61 of
  355 before against 20 of 165 after, and some of that 61 is a fragment
  wearing no flag.
- **It is not fixable in the tracker.** The 355 came from replaying the old
  notes through CURRENT code, boundaries and all. The over-split is in the
  frame reads, so no tracker change reaches it. For the old 74 the boundary
  problem needs the video; for the 38 new ones it does not.

### 55.5 Cost, and how far this can be trusted
Measured at 1.6x realtime per worker with four recordings parsed in parallel
at `--workers 1` (the per-process OCR cache makes that the right shape --
`ocr-cache-is-per-process`). The old 74 are 35 video-hours, so roughly 10 to
14 hours of machine time, plus the corpus relink.

Limits, stated plainly:
- The A/B is 4 recordings and 165 hands. The direction is unambiguous and the
  magnitudes are not.
- It compares HEAD against 5a8c0a0, which is sixteen commits, not two. The
  per-family signature is what attributes it to the window border; nothing
  here isolates a single commit.
- 55.2's comparison is still different sessions on different days.

## 56. One hand, one deal: the boundary that fires a second too late (2026-12-31)

41.4 found that three quarters of the button audit's residue is a record
whose post-deal span is a handful of frames, and read that as a legibility
problem. It is not. Over the 38 new recordings `scripts/unexplained_census.py`
says 115 of the refusals have ONE uncontradicted seat after the deal and
**107 of those fail on the SPAN** -- the record simply ends before
BUTTON_HOLD_S is up. A hand does not end two seconds after the cards go out,
so the boundary is wrong, and the question is which signal placed it.

### 56.1 The measurement, which names two causes and not one
`scripts/short_tail_probe.py` (new) takes every record that ends inside
BUTTON_HOLD_S of its own first deal and keeps no button, and asks what the
NEXT record looks like. Over four recordings, 272 such records:

```
  successor deals again within MERGE_S      101
  successor has NO deal of its own          102
  successor deals again later                65

  deal-to-next-deal gap, frames
    10  #####
    11  ##################
    12  ####################
    13  ##################
    14  ###############
    15  ################
    16  #####
    ...
    40+ ###################################################
```

A tight peak at 11-15 frames against a long tail at 40 and more. The peak is
the DEALING ANIMATION, which lights the plates in two steps (53); the tail is
real next hands.

Asking the other half -- which SIGNAL places a boundary within BUTTON_HOLD_S
after a deal, over 12 recordings, 2,163 boundaries, 381 of them:

```
  button+stack      157   median gap 10 frames
  stack              96               10
  button+dealt+stack 37               11
  button             23                9
  ... 357 of the 381 carry a stack rise
```

### 56.2 Two rules, each in the one place it belongs
**A hand is dealt once.** `_deal_indices` counted RISES, so the animation's
second step was a second deal. It now coalesces rises closer together than
MERGE_S, and the boundary candidate loop reads it rather than repeating the
test. This cannot live in `collapses_into`: that guard refuses a collapse
with a deal between the two boundaries, and for the second rise the
intervening deal is the animation's own first rise, so the bound that stops
an orbit of preflop hands from chaining is exactly what kept the sliver.

**The pot can land after the next deal.** "A stack rise cannot occur inside a
hand" is true of the award and false of when it is SEEN: GG deals while the
pot is still sliding, and the disc advances over the same second.
`collapses_back` is the mirror of `collapses_into` -- a boundary within
MERGE_S after a deal is that deal's own hand start, read late. Three guards,
all rules: the window is measured from the DEAL so it cannot chain; no second
deal may lie between; and the deal and the boundary must share one run of
empty felt, because a board between them is proof that poker was played
(`test_two_hands_whose_boards_disagree_stay_two_records` catches that at
2 fps, where MERGE_S is four frames and spans a whole synthetic hand).

### 56.3 A/B, 12 recordings, same files, one commit apart
```
                                    before   after
  hand records                        1846    1644
  median record duration             18.0s   22.6s
  records under 8s                     656     472
  boundaries within 2s of a deal       462     117   (21.2% -> 6.0%)
  the button audit refuses             489     340
  button seat never read               302     270
  seats present but unreadable         227     199
  the button settles in TWO places      85      87
  clean                                362     322
```

**The clean count falls by 40 and that is the honest headline.** What the
rule removes is 202 records, 184 of them under eight seconds -- slivers that
witnessed a deal and nothing else, and a sliver carrying no flag counted as a
clean hand in every denominator it entered. The clean RATE is unchanged at
19.6% and the records are hand-shaped where they were not.

What says this is not over-merging: the two-deals-in-one-record fault holds
at 85 against 87. Every earlier attempt here traded one fragment shape for
the other (the "last empty frame" placement, the fresh-pot veto); this one
does not. Position, the top gate, falls 114.8 to 73.6 per 1,000 sole.

### 56.4 What it does not fix
32 short-tail records survive on those 12 recordings, 27 of them a genuinely
truncated record rather than a late signal, and `hand ends after the observed
span` does not move at all. This is the within-record repair; the session
edges are a different census (40, `edge-rejoin-census`).

### 56.5 A rebuild does NOT substitute for the reingest
The obvious hope once 56 landed: the boundary rules target splitting, 55.4's
over-count is splitting, so perhaps a `pipeline.rebuild` of the old
artifacts recovers what the reingest was for. It does not. The same four
recordings, both sides replayed through e141efb:

```
                              stored notes   re-parsed
  hand records                        342         155
  median record duration             6.8s       19.2s
  records under 8s            193 (56.4%)  47 (30.3%)
  the button audit refuses             92          10
  seats present but unreadable        130          60
  clean                                54          17
```

The rules take 13 records off the stored side (355 -> 342) and 10 off the
re-parsed side (165 -> 155). The gap is untouched. 4,285 table-seconds at the
re-parse's own record length is about 155 hands, so 155 is right and 342 is
still more than double it.

The reason is in 55: the old artifacts' splitting is seat RENUMBERING in the
frame reads, and a median record of 6.8 seconds is what that leaves. No
boundary rule reaches a read. The recommendation is unchanged, and stronger:
a rebuild is the cheap layer and it recovers 7% of this.

## 57. White text is not white, and three faults were one gate (2026-12-31)

Three of the top read faults -- the half-read hole card (39, 55.2), the board
of one or two cards, and `SeatCommitment.chips` reading almost nothing (43.3)
-- turn out to be the same mistake made in two files. Every reader that looks
for white text gates on the pixel being nearly unsaturated, and on this
footage almost no pixel of white text is.

### 57.1 The cards: a spade reads, a diamond does not
A rank is white print ON the card, and GG's deck is four-coloured, so where
the stroke meets the body the pixels blend and the blend is saturated. A
spade's blend is toward near-black and loses nothing. Measured over 955
coloured cards, the bright pixels inside a rank's own box run S 29 at the
median, 78 at the 90th and 125 at the 99th, so `WHITE_HI`'s cap of 60 threw
away 18% of the glyph's own ink -- enough to break a thin stroke into pieces
that fit no template.

That is the half-read hole card, and it explains the shape 39 could not: the
hero holds two cards side by side, the dark one reads and the coloured one
does not, in every frame of the hand. Swept over three recordings, old
capture and new, at S<=60 against S<=95:

```
  hero read BOTH cards       1 -> 490 of 762 seat-frames
                            39 -> 724 of 843
                           296 -> 321 of 764
  SPADE hole cards read    321 -> 321,  0 -> 0,  236 -> 236
```

The spade column is the control: the looser mask adds coloured cards and
nothing else. Above about 110 it reverses as neighbouring ink merges, so 95,
which keeps 95% of the ink.

**This retires the corner dedupe as a suspect.** 39 found a real bug and 55.3
measured it as worth nothing on footage. Both stand; the fault underneath it
was the mask. When a fault concentrates on one seat and never flickers, the
next suspect is a threshold, not a rule.

### 57.2 The felt: the chips channel was dark, not thin
`bets.BET_S_MAX`/`BET_V_MIN` were set from one 2x frame -- "label glyphs peak
at V 251-253 with S 0". A 1x recording draws the same text half as tall, so
nearly every pixel of it is white blended with green felt: dimmer, and
saturated. Over 965 windows of one 1x recording the old gate read **one** chip
label and never once read the pot pile. 43.3 read `chips` at 19% of seats and
concluded the field could not test its own hypothesis; on this footage it was
1.6%.

At V>=150, S<=130 the same 965 windows give up 1,296 labels. The cost is real
and is why the veto is not optional: at V>=170 no label is ever a seat's own
cyan stack line, and at V>=150 a further 724 are. **That is "a bet read as a
stack" exactly** -- and it lands on that seat's own ray, where `assign_bets`
cannot tell it from a real bet. `label_boxes` now refuses any box overlapping
a `seats.stack_candidates` box: the cyan lines are already found from the
pixels, so the two channels separate by position rather than by a threshold
neither can hold.

### 57.3 A/B, four recordings, three arms, same frames
b7cfbc9b, d7d007c1 and a370bd4d (new, 1x) and ad133615 (old), re-parsed from
video at each arm: before, the card gate alone, and both gates.

```
                                        before  cards  both
  hand records                             105    101   101
  clean                                     11     21    21
  only one of two hole cards read (hands)   38     12    12
  board shows N cards no street deals       17      5     5
  no action of any kind observed            11      9     7
  button not one seat on                    17     13    13
  card read in two places at once            6      9     9
  the button settles in TWO places           3      6     6
  SCORED street-hands (flop/turn/river)  3/2/0  8/4/3 8/4/3
  chips in front read                    2,418      -  30,452
  pot pile read                          4,486      -  17,934
```

**Clean hands double, 11 to 21.** The impossible board was the same fault:
a flop whose coloured cards did not read is a board of one. The cards arm and
the both arm are identical on every validity flag, which is the check that the
bet work changes the money channel and not what a hand is.

What got worse, stated plainly: `card read in two places` 6 -> 9 hands and the
button settling in two places 3 -> 6. Some of that is newly VISIBLE rather than
newly wrong -- a card misfiled onto the board could not contradict a hole card
nobody read -- but it is not measured, and it is 3 hands either way against 10
clean ones gained.

### 57.4 What this does NOT say
The money did not move. 3 of 11 clean hands overshot the pot before and 8 of
21 after, and the two fix arms are identical, so the chips channel going from
1.6% to 20% of seat reads bought nothing measurable **on 21 hands**. It is far
too small a denominator for the money check; that measurement needs the
corpus. And 4,242 readings land on no seat's ray against 591 before -- refused,
not misattributed, but a reminder that a loose mask finds text that is not a
bet.

### 57.5 The one thing that got worse was the showdown, and it is fixed
57.3's cost line -- `card read in two places` 6 hands -> 9 -- is a real read
fault and not just newly visible. Per duplicated card, with where the two
copies sat:

```
                        before  cards+bets  + radius
  board + a seat             4           6         2
  two seats                  0           2         2
  twice at one seat          1           2         2
  twice on the board         1           2         2
  hands flagged              6           9         7
```

**`board + a seat` is the showdown animation.** When a hand ends GG slides the
board upward, and the two chairs at the top of the ring are what it slides
toward. The notes show the trajectory outright -- the same card, the same x,
y falling 0.5139 to 0.4132 over eighty frames, read as a board card the whole
way and then as chair 4's hole card for the last seventeen. 70 of 152 such
readings sat 0.146-0.149 from a chair, just inside `HOLE_RADIUS`'s 0.15.

Nothing has to track the movement. Over 17,168 hole-card readings only 73 sit
above 0.13 and 70 of those are the drift, against a real spread topping out at
0.119 (1,437 assigned cards) and 0.1237 at the 99.5th percentile. `HOLE_RADIUS`
is 0.13. Re-parsed on the same four recordings: `board + a seat` 6 -> 2, below
where it started, with clean hands, scored streets and every other flag
unmoved.

The residue is two shapes that are newly VISIBLE rather than newly wrong, and
both are small: a pair given to two adjacent chairs, and a card read twice in
one place. The second has a known cause worth stating and not worth fixing
yet -- `split_cards` gives a run of more than two cards to the board wherever
it sits, so a seat's own pair plus one stray grouped with it puts a player's
card on the board. It is 74 of 32,247 board readings, and it was 86 before
any of this work.

## 58. The load's superlinearity is the greedy pass, not `_reconcile` (2027-01-01)

Measured in a cloud container with no corpus, on synthetic stand-ins: an
observation set of up to 1,200 players over 144,000 observations, and a
SQLite database at corpus scale (112 recordings, 27,328 hands, 178,059
seats). Synthetic names are random strings, which is a HARDER case than
real OCR variants of one name, so what these numbers support is the shape
of a curve and not a constant.

### What was believed, and what the profile says

`/improvement-scope.md` and 51 above both name `registry._reconcile`'s
group scan as the superlinearity left in the corpus load. Profiled at 400
players: of 45.0 seconds inside `resolve`, the greedy clustering pass is
40 and `_reconcile` is 5.3. The belief was the wrong way round.

It matters because the load is not paid once. `railbird ingest` relinks
every `RELINK_EVERY = 10` recordings and again at the end, so a
112-recording batch pays for a full corpus resolution TWELVE times, and
every `railbird load` and every Rebuild button pays for one.

### Why the greedy pass was slow

For each observation it asked "how well does this name read like each
group's?" of every group, in order. That is the corpus times the players:
160,000 observations against 2,177 groups is 350 million turns of a Python
loop. The `scores` cache already on it removed the ARITHMETIC from nearly
every one of those turns and left the walk, which is what the cost was.

### What replaced it

`_NameIndex`. The two bounds `_upper_bound` uses — difflib's
`real_quick_ratio` on lengths and `quick_ratio` on character multisets —
are arithmetic, so they are computed for every group name at once as two
numpy expressions. Group names are appended and never change, so a string
already scored only looks at the names added since it was last asked.

EXACT, not approximate. The prefilter keeps every name whose bound is
strictly above the threshold, which is a superset of the names
`best_similarity` looked at: a name it skipped had a bound at or below the
running floor, so its ratio cannot beat the best either way. `_ratio` then
decides every surviving pair, the same call on the same two folded
strings. The old pass walked groups in index order and took the best with
`>=`, so the LAST group holding the best score won; that tie-break is
reproduced explicitly rather than left to dictionary order.

        players    observations     before     after
            400          48,000      18.9s      4.1s    4.6x
            800          96,000      91.7s     13.3s    6.9x
          1,200         144,000     232.6s     27.4s    8.5x

Output compared against the old code field by field — player_id, name,
confidence, is_hero, hand ids — identical at every size and at three seeds
each. The corpus at 2,177 players is past the right-hand end of the table.

After the change `_reconcile` is the larger half, as it was always going
to be once the other half moved. Its own cross product (`_names_match`
over two groups' name tuples) is the next thing in that file, and a
group-level character bound would cut it; it was NOT built here, because
random synthetic names make that bound look useless and real ones would
not, so it cannot be judged without the corpus.

### Three other things the machine was doing twice

1. **Every parse span re-probed the video.** `_read_span` called
   `iter_frames` without the parent's `VideoInfo`, so each worker probed
   the file — and `probe` SHA-256s the whole recording. At one span per
   30s of footage that is ~120 full reads and hashes of a multi-gigabyte
   file per hour of footage, in the workers, against the OCR. Hashing
   measured here at 1.2 GB/s.
2. **`queries.session(video_id)` built the whole sessions list** and kept
   one row: 83ms to answer a question about one recording, growing with
   the corpus. 0.6ms now.
3. **The opponents list walks `hand_players` whatever is typed**, because
   LIMIT cannot shorten an aggregate. A covering index on
   `(player_id, hand_id, is_hero)`: `search_players('')` 636ms → 244ms, a
   typed search 320ms → 140ms. No rebuild; the schema runs on every open.

### Ruled out, do not retry

**ffmpeg thread oversubscription.** Decode moved into the workers with the
span change (52 above), so eight workers each run their own ffmpeg, each
threading its own decode. Eight parallel decodes of the same span finished
in 10.2s with default threading and 10.1s with `-threads 1`. There is
nothing there.

### What the phase clock is for

Ingest speed is priority one and exactly one of a parse's five phases has
ever been timed. `railbird parse` and `railbird ingest` now print seconds
and percent per phase. The next claim about ingest speed should quote it.
The one already visible from the code: `evidence.collect` re-decodes the
recording from the start, single process, and decoding a 2346×1736 file at
8 fps measured here at 8.7x realtime — about seven minutes per hour of
footage, spent on crops.
## 59. The dealer button was being refused at 0.16 (2027-01-01)

Ranked over the WHOLE corpus rather than the four test clips -- `clean_census`
replaying all 112 stored notes through current code, 25,361 hands, 4,703 clean
(18.5%) -- the top fault by sole reason is the button:

```
  button not one seat on            5957 hands   sole 2079   [position]
  only one of two hole cards read   5402        sole 1671   [cards]
  seats present but unreadable      4808        sole  835   [identity]
  hand begins before the span       4429        sole  583   [actions]
  button seat never read            3960        sole  884   [actions]
  board shows N cards               3783        sole  541   [actions]
```

**The four clips rank differently and should not be trusted for this.** They
hold 44 table SESSIONS for 107 hands -- 2.4 hands a session -- so 69 of 107
hands are first or last in their session and the two session-edge flags top
that ranking by an artefact of clip length (docs/stats.md 40). The corpus
ranking above is the one to work from; the clips are for A/B only.

### 59.1 Every miss was a button, on screen, scoring 0.16
`find_dealer` masks the yellow disc, gates it on size and shape, and matches
the dark 'D' against a 24px template at `DEALER_ACCEPT = 0.15`. That number
came with its own measurement: "over 240 window-frames, 465 candidate blobs, a
D scores 0.000-0.084 and everything else 0.214-0.299" -- a wide empty gap.

It was measured on 2x footage, and only one side of the gap moves with the
capture. A 1x window draws the disc 7-21px across, so `_disc_ink` UPSCALES it
to the 24px template instead of shrinking it and the fit loosens by a fixed
amount, exactly as a board-harvested card template under-fits a hero corner
(docs/stats.md, cards.py). Over two 1x recordings and ~3,100 windows, best
candidate in each:

```
  the D            0.11 (919)  0.12 (711)  0.13 (527)  0.14 (199)
                   0.16 (299)  0.17   (9)  0.18 (121)
  everything else  nothing under 0.23; the mass is at 0.28-0.29
```

So 0.15 was not in the gap, it was inside the D's own spread. Every single
miss on those clips -- 514 of 514 -- was a real button, visible on screen and
through the shape gates, scoring 0.16, 0.17 or 0.18. `DEALER_ACCEPT` is 0.20,
which is in the gap that now exists, 0.20 to 0.23.

### 59.2 A/B, the same four recordings
```
                                    radius   + dealer
  dealer button seen            86.3%        97.3%  of 20,510 table reads
  button seat never read (hands)    13            1
  button not one seat on            13           13   sole 5 -> 4
  the button settles in TWO places   6            8
  clean                             21           24   of 101
```

**No false buttons.** `button not one seat on` is the check that would catch
them -- a button invented on the wrong seat cannot advance by one -- and it
did not move. The two extra `settles in two places` are the same evidence
working: a record that really holds two hands now shows two button positions
where before it showed one and nothing.

Cumulative over this thread's work, same four recordings, same frames: clean
hands 11 of 105 -> 24 of 101.

## 60. The evidence pass decoded the whole recording whatever it wanted (2027-01-01)

The second pass that saves cropped source regions re-opened the video and
read it from the start to the last frame anyone asked for, in one process,
piping every sampled frame to Python and discarding most of them. Measured
in a container on a 2346x1736 H.264 file: decoding at 8 fps runs at 8.7x
realtime, 11.15 of those 13.78 seconds being the decode itself. That is
about seven minutes per hour of footage, spent again, for crops.

The old docstring defended it: "seeking repeatedly into a long recording
costs more than reading through it once". MEASURED, on a file with an 8s
keyframe interval: reading through costs 99ms per second of footage and a
seek costs 430ms. So the claim is true and the conclusion does not follow --
the break-even is about four seconds of footage, and whether the wanted
frames are closer together than that depends on the recording, not on the
argument.

They are usually not. `plan` takes at most `PER_HAND = 8` crops per hand and
prefers the EARLIEST frame that shows the problem, so a hand whose seat
reads badly all the way through contributes ONE frame out of its forty.

### What it does now

`video.keyframe_interval` reads the median gap between keyframes from packet
flags over the first two minutes -- headers only, nothing decoded, so it
costs the same on a three-hour file. `evidence._plan_reads` groups the wanted
frames into spans, joins any two less than one keyframe interval apart, and
then compares the two plans by how many frames each decodes. The single pass
wins ties and wins outright whenever the wants are dense, which is the case
the old code was right about. An unreadable keyframe spacing falls back to
the single pass.

Whatever plan is chosen, the spans are then cut across the same worker count
the frame pass uses, because one ffmpeg threads its own decode but not the
whole machine -- 3.4 threads of it on the container measured here, which is
why no parallel gain is visible on four cores and why one is expected on ten.

### Identical pixels, and that is the whole safety of it

A frame reached by a seek is the frame a single pass gives: verified by
digest at four offsets, and pinned by a test that cuts the same boxes out of
a sequential read and compares the written PNGs byte for byte. An
end-to-end comparison against the code this replaces, over a synthetic
recording at four want densities with three workers, matched every crop and
every `Evidence` row, in the same order:

        wants   spans     before      after
            8       4     11.80s      3.98s    3.0x
           40       1     14.18s     14.51s    1.0x
          150       1     15.93s     15.10s    1.1x
          400       1     14.75s     14.91s    1.0x

Uniformly scattered wants are the worst case for this: real ones cluster,
up to eight to a hand, which makes the spans fewer and longer. What the
table shows is that the planner does not lose when it cannot win.

### A broken pipe is this side hanging up

Every span stops as soon as it has its crops, which leaves ffmpeg writing
into a pipe nobody is reading. It reports a broken pipe and a failed
trailer, and `iter_frames` raised that out of its `finally` -- so it
surfaced during garbage collection as a page of "Exception ignored in:
<generator object iter_frames>" over a parse that was perfectly fine. The
error is now only raised when the caller read to the end.

### What is still open, and what it would take

The principled fix is to cut the candidate crops during the FIRST pass and
never decode twice: `_seat_wants`' test (name unread, stack unread) is known
at frame-read time, and only the per-hand filter needs the tracker. Not
built, for two reasons. Holding the candidates costs about 1 GB an hour of
footage, so they would have to go to a temp directory -- ~200,000 small
PNGs a recording -- and a RESUMED parse has no pixels for the frames it took
from the notes, so the decode pass has to stay as a fallback anyway.

To price any of this, run one recording with the phase clock from 58 and
read the `timing` block, then run it again with `--no-evidence`.

## 61. A seat wrongly called hero loses its name (2027-01-01)

Third on the corpus ranking of sole reasons a hand is flagged, behind the
button and the half-read hole cards, is `seats present but unreadable` --
835 hands where fixing nothing else would make the hand clean, 4,808 hands
carrying it at all.

### 61.1 It is not a brightness gate
The obvious reading is that the opponent name gate (`NAME_V_MIN = 90`) is
set too bright for a 1x capture, exactly as the white card and chip gates
were (57). Swept on the four A/B clips, it is not:

    NAME_V_MIN    lit plates read    dim plates read
      90 (now)         97.4%              83.3%
      70               88.9%              79.9%
      55               88.6%              75.9%
      45               78.8%              70.7%

Every lower floor is strictly worse, on dim plates as much as lit ones:
below 90 the plate's own background joins the mask and the connected
components stop being glyphs. Do not sweep this again.

A census of the same arm says the fault is rarer per seat than it looks:
21 of 844 hand-seats (2.5%) never give a name in any frame, and 19 of the
21 sat on a plate that was never lit -- an empty chair, not a read failure.
What flags the hand is the OTHER half, a seat that reads on most frames and
not on the ones that matter.

### 61.2 The hero vote is wrong about 1 read in 12
Measured over 20,219 window reads of the 1x recordings:

    reads reporting exactly one hero    16,240
    reads reporting TWO hero seats       1,744
    reads reporting none                 2,235

`tracker._hero_seat` votes across every frame of a hand, so the hand's hero
is safe. The name is not. A seat called hero has its name read with the
orange ink mask (`HERO_INK_LO`), and on a seat that is merely ringed or
glowing that mask returns the glow and not the glyphs: one component the
full width of the plate, which the chrome filter drops, so `_name_ink`
returns None and no crop ever reaches tesseract. That failure mode was
already written down beside `HERO_CENTRE` for the acting seat; what was not
known is how often it fires. Over 152,999 seat readings:

    plain seat read      132,885      named  124,821   93.9%
    true hero read        17,708      named   17,580   99.3%
    FALSE hero read        2,414      named    1,704   70.6%

The 29.4% gap is about 710 name readings thrown away on this slice alone.

### 61.3 The fix reads the crop twice, and does not touch the vote
Tightening the 1x hero thresholds was the obvious move and is the wrong
one: the same sweep that set them (the table beside `HERO_LO_SMALL`) says
1x already finds no hero at all in 4 windows of 20, so tightening trades
1,744 double reads for more of the 2,235 blind ones, and a true hero read
is named 99.3% of the time -- there is nothing to win on that side and a
hero seat to lose.

So `plan_seats` now falls back: when the orange mask finds nothing
name-shaped, the crop is read again with the ordinary desaturated gate. A
real hero never reaches that line, because the orange mask works on a real
hero, so the fallback costs nothing where the vote was right. `is_hero` is
not changed by it, deliberately -- the hero vote is a separate question and
this is only about which mask reads the glyphs.

`tests/test_cv.py::test_a_seat_wrongly_called_hero_still_gives_up_its_name`
paints a white name under a gold glow at 1x geometry: the hero test fires
at 0.77 against a floor of 0.03, the orange mask returns None, and the
parent sends zero crops to OCR where the fix sends one and reads the name
back.

### 61.4 Measured on footage: right, and nearly worthless
Four clips, parsed from video against the same parent as 57-60:

                                        parent (59/60)   + fallback
    hand records                               101            101
    clean                                       24             24
    hand-seats with a name                  787/799        788/799
    distinct names read                         255            256
    mean name confidence                      0.794          0.792
    seats present but unreadable (hands)         11             10

One seat. The frame-level gap is real -- 710 readings -- but it is
REDUNDANT: `registry`'s per-seat consensus votes a name across every frame
the seat is held, so losing the reads on the frames where the hero vote
misfired costs the hand nothing as long as one frame got it. The fault it
was meant to attack is a seat that reads on MOST frames and not the ones
that matter, and this was not it.

Kept anyway, because it is free, it cannot lose a name it would otherwise
have read, and it removes a known wrong-mask path from the code. But it is
not a lever, and `seats present but unreadable` is still not explained:
2.5% of hand-seats never give a name and 19 of 21 of those sat on a plate
that was never lit, which is an empty chair being counted as a seat, not an
OCR failure. That is where to look next -- `plate_lit`, not the name gate.

## 62. A chair that declined the deal was voiding whole hands (2027-01-01)

Section 61 could not explain `seats present but unreadable`, third on the
corpus ranking at 835 sole-reason hands, and ruled out both the brightness
gate (61.1) and the hero mask (61.4). The answer was not in the reading at
all. Characterised over the four A/B clips, of the 11 hand-seats with no
name:

    dealt_in   has_cards   stack read   seats
      False      False        yes          8
      None       False        yes/no       2
      True       True         yes          1

Ten of eleven were never dealt a card, and eight of those were WATCHED
declining the deal -- a player waiting for the blinds, or sitting out,
whose plate read its stack cleanly and was simply never lit. Such a seat
puts no money in, takes no action, wins no pot and appears in no
denominator of any statistic. Whether its name read is not a fact about the
hand, and the rule was voiding the whole hand -- every other player's money
and position with it -- over a name nothing needed.

`dealt_in is False` is knowledge, not a gap. That is the same distinction
the "plate never read" fault beside it already draws, and only the watched
decline is dropped: a plate nothing ever judged still flags, because then
we do not know whether they were in.

### 62.1 Measured, by replaying the stored notes
Four clips, 101 hands:

                                        parent      gated
    clean                                  24         26
    seats present but unreadable           10          6
      ... where it is the SOLE reason       2          0

And the whole corpus, 112 artifacts replayed from `out/*.notes.jsonl.gz`:

                                        parent      gated
    hands                               25,361     25,361
    clean                                4,703      5,284
    clean rate                            18.5%      20.8%
    unreadable seats, SOLE reason           835        254

581 hands, and no video: this is a tracker rule, so a `pipeline.rebuild`
lands it. It is the first of the read-fault ranking's top five that did not
need a re-parse, and the reason is that it was never a read fault.

The residue of 254 is the other two shapes in the table above -- a plate
nothing judged, and the one seat that really was dealt in and never read.

### 62.2 The ranking after it
The top five sole reasons a hand counts in no statistic, over the same
25,361 hands, now read:

    button not one seat on from its neighbours     2,327   needs a re-parse, partly
    only one of two hole cards read                1,765   FIXED (57), needs a re-parse
    button seat never read                         1,140   FIXED (59), needs a re-parse
    board shows N cards, which no street deals       608   FIXED (57), needs a re-parse
    hand begins before the observed span              583   rebuildable

Three of those five have measured fixes that can only land on the corpus by
parsing the footage again. Nothing else in the list is larger than what a
rebuild can already reach.

## 63. The button audit's big steps are not a gap (2027-01-01)

`button read as seat N, which is not one seat on` is the top of the
sole-reason ranking after 62, at 2,327 hands. Re-censused over all 112
artifacts (`scripts/button_census.py`), 5,961 hands of 26,223 are refused:

    all neutral     3,546 (59.5%)
    contradict      1,805 (30.3%)
    incomparable      610 (10.2%)

    steps over the union, 4 means 4 or more
    step 0  1,968   step 1  753   step 2  1,554   step 3  752   step 4+ 3,282

3,282 pair-steps of four or more is the striking number. No player shortage
moves a disc four occupied seats, so either the read is wrong or the two
records are not consecutive hands -- hands the tracker never built would sit
between them, and over one hand of absence the disc advances twice.

### 63.1 Measured and REFUTED: there are no missing hands
`ab-fixes/probes/button_gap.py` measures, for every all-neutral refusal, the
frame gap between the earlier record's end and the later one's start against
that session's own median hand length. Over a 25-artifact subset, 3,788
hands, 748 refused, 690 comparable pairs with a step of two or more:

    step 2   219 pairs      step 3    89      step 4    92      step 5+  290
    hands that would fit in the gap: median 0, p90 0, MAX 0, at every step

Every pair is contiguous. Not one gap in 690 is as long as a hand. The
records are adjacent in play, not merely adjacent in the list, so the
absence theory is dead -- do not build a gap-aware audit.

What that leaves is the read: between two contiguous records, a disc that
moved five occupied seats means one of the two button seats was misread.
290 of 690 are that shape, which is close to a uniform draw over a nine-seat
ring. So the largest remaining flag is mostly a READ fault after all, and it
needs the footage -- which is where 59 already moved `button seat never
read` from 13 hands to 1 on the A/B clips.

## 64. Identity checkpoints are a budget, not a count (2027-01-02)

`railbird ingest` ran the corpus-wide identity pass every ten recordings and
again at the end. The pass reads EVERY artifact in `out/` and resolves them
together, so what it costs depends on the corpus, not on the recording that
triggered it -- and a fixed count ignores exactly that.

Measured on synthetic artifacts at corpus scale in a container: 112
recordings, 27,328 hands, 2,081 players resolved. Artifacts here carry seats
but no actions or commitments, so these are a floor.

        files  hands   players   read  resolve  apply  database    total
           10   2440       993  0.13s    2.87s  0.01s     1.0s     4.0s
           20   4880      1552  0.35s    8.06s  0.02s     2.1s    10.5s
           40   9760      2066  0.75s   30.50s  0.03s     4.1s    35.4s
           60  14640      2180  0.89s   48.97s  0.19s     6.2s    56.2s
           80  19520      2161  1.19s  102.54s  0.17s     8.2s   112.1s
          112  27328      2081  1.90s  163.28s  0.17s    11.5s   176.8s

A pass is 4 seconds at ten recordings and nearly three minutes at a hundred
and twelve. Eleven checkpoints over a growing corpus is **16.8 minutes** of
a 112-recording batch, against **3.0 minutes** if the pass ran once.

Note what the middle column says about 58's fix: with the player count flat
from 40 files on, resolution still goes 30s to 163s. Whatever is left in
there now scales with OBSERVATIONS, not with players, which is not where
either 51 or 58 was looking.

### Dropping them outright is wrong, and it is worth saying why

Only the LAST pass does lasting work; every one before it is insurance
against the batch dying. That insurance is not nominal. Resolved one
recording at a time -- which is what a recording carries when the pass has
not run since it was parsed -- the same 112 artifacts give **14,716 player
records where there should be 2,081**, 7.1x. A dead batch with no checkpoint
does not leave a slightly stale opponents page, it leaves a wrong one. This
project's batches do die: five of the first fifteen recordings died
mid-parse, and the 12-29 ingest was killed by an idle pause.

A crash at recording 97 under the old rule left 2,139 joined players plus
1,055 unjoined rows from recordings 91-97.

Recovery either way is one command -- `railbird load <out dir>`, about three
minutes -- and re-running the ingest does it too, because the final pass
runs even when the re-run parses nothing.

### What replaced the count

A checkpoint is taken while the checkpoints so far have cost less than
`RELINK_BUDGET` (0.5%) of the parsing they protect, and never after the last
recording, where the unconditional final pass is moments away. Cheap passes
are taken freely and dear ones rarely, which is the right way round, and
there is no constant to re-tune as the corpus grows.

Simulated over the measured curve, 112 recordings at seven minutes each
(a 13.1 hour batch):

        rule        checkpoints   cost    share of the batch
        every 10             11   16.8 min          2.14%
        budget               19    8.9 min          1.14%

MORE checkpoints for about half the time, because it front-loads them while
they are cheap: 1..11, then 13, 16, 20, 25, 33, 46, 65, 99. The honest cost
is the tail -- the widest gap goes from 10 recordings to 34, so a batch that
dies at 98 leaves 33 recordings unjoined instead of 7. Three minutes of
`railbird load` either way.

8 minutes of a 13-hour batch is 1%, and that is not the reason to do it. The
reason is that a count has to be re-guessed every time the corpus doubles
and a budget does not.

## 65. Three things the pages could not do (2027-01-02)

Not a measurement. Three gaps in the web app, from the 2027-01-01 scope
(sections 4 and 5 of `status/improvement-scope-0101.md`), and what each one
turned out to rest on.

### 65.1 Every 6-max hand was invisible

`/api/opponents/{id}`, `/api/hero` and `/api/stat-hands` have taken
`max_seats` since the battery was written; `queries.table_sizes` has returned
the per-size counts for just as long. Nothing in `web/src` ever sent the
parameter, so every page asked for 9 and nothing else could be reached. The
selector is `components.TableSize`, drawn from those counts and placed above
the battery on `/me`, on the opponent page and over the opponent list.

The control carries the one caveat that matters: `seats.KNOWN_LAYOUTS` is
`{9: NINE_MAX}`, so a size that is not 9 came from counting the chairs the
classifier could see. A "7-max" row is usually a 9-max table with two empty
chairs, not a 7-max game. The sizes are shown with their counts rather than
hidden, because the hands are real either way and the exclusion count on the
page is the thing that was lying by omission.

### 65.2 The opponent list had no rates

`/opponents` showed hands, clean and flagged: nothing to scan for who is
worth opening. It now carries PT4's own list columns -- VPIP, PFR, 3Bet, AF,
WTSD, W$SD -- from `battery.summaries`, one grouped query over
`hand_player_stats` for every row on the page rather than a battery each.

The gate is copied from `_battery` verbatim (clean hand, `vpip_opp = 1`, one
`ts.max_seats`) and a test pins the list against the profile key by key,
because a list column that disagrees with the page it links to is worse than
no column. A player with no hands at the selected size gets an empty summary
rather than a row of zeros: nobody watched is not the same as never did.

### 65.3 `identity_decisions` was schema-only

The table has been in `schema.sql` since v1 and nothing read it. Identity is
the one subsystem built on OCR of 30px text with no ground truth to check
against, so it is also the one where the person has to be able to overrule
the machine -- and could not.

- `railbird/db/identity.py` is the store. Verdicts are keyed on NAMES, not on
  player ids: an id is derived from the cluster it came out of, so the next
  resolution mints a new one and a verdict keyed on it would expire exactly
  when it mattered.
- `registry.Decisions` is how resolution reads them. A not-same pair vetoes a
  merge in the greedy pass and again in `_reconcile`; a same pair is joined
  after `_reconcile`, on whole groups, so one verdict carries every hand
  behind both names. The no-verdicts path is the clustering exactly as it
  was, and `_reconcile`'s output is still pinned against the naive pass.
- **One thing a verdict cannot overrule: two seats filled in the same hand.**
  Both chairs were occupied at one instant, so that is two people whatever
  the names say. `_join_pinned` leaves such a pair unmerged.
- The page is `/identity`. It leads with what the records can PROVE is wrong
  -- a player holding two seats in one table session -- then the pairs the
  clustering refused but nearly joined, sorted by hands faced, because
  resolving the handful of regulars who make up the volume is the job
  (railbird/CLAUDE.md, manual review).
- A verdict changes nothing until the corpus is resolved again, so the page
  ends with the rebuild button. `relink` now takes the verdicts; the database
  is still derived, and `rebuild()` does not touch this table.

Where one name is read at two seats in one session there is no pair to
separate, and no verdict fixes it: the seat ring was renumbered and only a
re-parse moves it. The page says so on the row rather than offering a
control that would do nothing.

### Two crashes found while checking the pages

Both predate this work and both were found by loading every page with a
console listener attached, which is worth doing again.

- `/settings` crashed every time its data arrived. Two `useState` calls sat
  BELOW the early returns, so the loading render ran three hooks and the
  loaded render ran five, and React refuses a component whose hook count
  moves. The rebuild button was unreachable.
- `/shape` crashed on load: `sessionName` returns `{date, time}` and the chip
  rendered the object. The same call on `/me` returned null instead -- its
  query never selected `started_at` -- so every recording chip there was
  blank and unclickable. Both now go through `format.sessionLabel`.
