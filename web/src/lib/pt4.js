// The PokerTracker 4 player popup, as a layout.
//
// This file is presentation only: it says which of our statistics goes in
// which cell of PT4's grid, and nothing here computes anything. The battery
// itself is `railbird/db/battery.py` and is unchanged by any of it.
//
// Why copy PT4's layout rather than list our stats in our own order: the
// reader already knows this page. A poker player reads `3Bet BY Position`
// across a row of positions without being told what the columns are, and the
// same numbers under our own headings have to be learned first. Where we have
// no stat for one of PT4's cells, the cell is still drawn, empty, with the
// reason in its tooltip -- the gap is information, and hiding the row would
// make the page look complete when it is not.

export const TABS = [
  { key: 'tools', label: 'Tools' },
  { key: 'preflop', label: 'Preflop' },
  { key: 'flop', label: 'Flop' },
  { key: 'turn', label: 'Turn' },
  { key: 'river', label: 'River' },
]

// The band across the top of PT4's popup.
export const HEADER = [
  { label: 'BB/100 Won', key: 'bb_100' },
  { label: 'Won When Saw Flop', key: 'won_wsf' },
  { label: 'Went to Showdown', key: 'wtsd' },
  { label: 'Won At Showdown', key: 'won_sd' },
  {
    label: 'All-In Eq Adj',
    key: null,
    why: 'An all-in adjusted win rate needs both players’ hole cards and '
      + 'the equity at the moment the money went in. We only ever see hole '
      + 'cards at showdown, and not reliably then, so there is nothing to '
      + 'adjust against.',
  },
]

// PT4's preflop matrix: these rows against the position columns below.
export const PREFLOP_ROWS = [
  { label: 'VPIP', key: 'vpip' },
  { label: 'PFR', key: 'pfr' },
  { label: 'Raise First In', key: 'rfi' },
  { label: '3Bet BY Position', key: 'p_3bet' },
  {
    label: '3Bet VS Position',
    key: null,
    why: 'Splits the same 3bets by the OPENER’s position rather than the '
      + '3bettor’s. The replay names the opener, so this is a grouping we '
      + 'do not yet store, not a read we cannot make.',
  },
  { label: 'Fold to 3Bet After Raising', key: 'fold_3bet' },
  { label: '4Bet+ After Raising', key: 'p_4bet' },
  { label: 'Fold to 4Bet After 3Bet', key: 'fold_4bet' },
  { label: 'Squeeze', key: 'squeeze' },
  {
    label: 'Limp & Call Raise',
    key: null,
    why: 'Limped, then called a raise behind. Both halves are in the '
      + 'commitment trajectory; the pair is not stored as one flag yet.',
  },
]

// The rest of our preflop battery, which PT4 keeps on other screens. Shown
// under the matrix on the Preflop tab so nothing is lost by adopting the
// layout.
export const PREFLOP_EXTRA = [
  'limp', 'over_limp', 'isolate', 'cold_call', 'call_3bet', 'fold_pf',
  'fold_rfi', 'fold_pf_raise', 'fold_squeeze', 'defend_bb', 'defend_sb',
  'steal_att', 'steal_success', 'fold_bb_steal', 'fold_sb_steal',
  'p_3bet_ip', 'p_3bet_oop', 'p_3bet_steal', 'af_p', 'afq_p',
  'open_size', 'p_3bet_size', 'p_3bet_mult',
]

// PT4's three postflop columns, exactly as the popup orders them.
export const POSTFLOP = [
  {
    title: 'Flop',
    rows: [
      { label: 'CBet Flop', key: 'cbet_flop' },
      { label: 'Fold to CBet', key: 'fold_cbet_flop' },
      { label: 'Call CBet', key: 'call_cbet_flop' },
      { label: 'CBet in 3Bet+ Pot', key: null, why: THREE_BET_POT() },
      { label: 'Fold to CBet in 3Bet+ Pot', key: null, why: THREE_BET_POT() },
      { label: 'Call CBet in 3Bet+ Pot', key: null, why: THREE_BET_POT() },
      { label: 'Raise CBet', key: 'raise_cbet_flop' },
      { label: 'Fold to Raise After CBet', key: 'fold_raise_flop' },
    ],
  },
  {
    title: 'General Post Flop',
    rows: [
      { label: 'CBet Turn', key: 'cbet_turn' },
      { label: 'Donk', key: 'donk_flop' },
      { label: 'Fold to Donk', key: null, why: VS_DONK() },
      { label: 'Call Donk', key: null, why: VS_DONK() },
      { label: 'Raise Donk', key: null, why: VS_DONK() },
      // PT4 names a float for the street whose bet was CALLED; we name it
      // for the street the float was BET on. Same stat, shifted one street,
      // so the mapping is deliberate and said again in the tooltip.
      { label: 'Float Flop', key: 'float_turn', hint: FLOAT_SHIFT() },
      { label: 'Float Turn', key: 'float_river', hint: FLOAT_SHIFT() },
    ],
  },
  {
    title: ' ',
    rows: [
      { label: 'Check Raise', key: 'checkraise_flop' },
      { label: '3Bet Check Raise', key: null, why: VS_CR() },
      { label: 'Call Check Raise', key: null, why: VS_CR() },
      { label: 'Fold to Check Raise', key: 'fold_cr_flop' },
      { label: 'Fold to Flop Float Bet', key: null, why: VS_FLOAT() },
      { label: 'Fold to Turn Float Bet', key: null, why: VS_FLOAT() },
    ],
  },
]

function THREE_BET_POT() {
  return 'The same cbet stat with the pot shape as a condition. Pot shape is '
    + 'already computed per hand (railbird/db/potshape.py); it is not yet '
    + 'joined onto the per-seat postflop flags.'
}

function VS_DONK() {
  return 'The answer to somebody else’s donk bet. We record the donk '
    + 'itself and the generic fold/call/raise to a bet on the street, but not '
    + 'which of those bets was a donk.'
}

function VS_CR() {
  return 'The answer to somebody else’s check-raise. Fold to Check Raise '
    + 'is recorded; the call and the re-raise are not yet separated out.'
}

function FLOAT_SHIFT() {
  return 'PT4 names the float after the street whose bet was called; this is '
    + 'our flag for the bet that followed it, one street on.'
}

function VS_FLOAT() {
  return 'The answer to somebody else’s float. We record the float; who '
    + 'faced it is not stored as its own opportunity.'
}

// Which of our street stats are NOT already in the PT4 grid above, per
// street, so a street tab can show its whole battery.
export const STREET_EXTRA = {
  flop: ['saw_flop', 'bet_flop', 'fold_flop', 'fold_bet_flop', 'call_bet_flop',
    'raise_bet_flop', 'af_flop', 'afq_flop', 'bet_size_flop'],
  turn: ['saw_turn', 'bet_turn', 'fold_turn', 'fold_cbet_turn', 'call_cbet_turn',
    'raise_cbet_turn', 'fold_bet_turn', 'call_bet_turn', 'raise_bet_turn',
    'fold_raise_turn', 'donk_turn', 'checkraise_turn', 'fold_cr_turn',
    'probe_turn', 'dcbet_turn', 'af_turn', 'afq_turn', 'bet_size_turn'],
  river: ['saw_river', 'cbet_river', 'bet_river', 'fold_river', 'fold_cbet_river',
    'call_cbet_river', 'raise_cbet_river', 'fold_bet_river', 'call_bet_river',
    'raise_bet_river', 'fold_raise_river', 'donk_river', 'float_river',
    'checkraise_river', 'fold_cr_river', 'probe_river', 'dcbet_river',
    'af_river', 'afq_river', 'bet_size_river'],
}

// The showdown and money family. PT4 keeps most of it in the header band; the
// rest sits under it on the Tools tab rather than getting a tab of its own,
// because the popup has no sixth tab.
export const SHOWDOWN = ['won_hand', 'saw_showdown', 'wtsd', 'won_sd',
  'won_wsf', 'bb_100']

// PT4's position columns, built out of ours.
//
// Our `position` is seats off the button over the DEALT ring, so it is right
// at every ring size and has no fixed name (battery.position_label). PT4's
// columns are the named full-ring groups. The mapping below is the obvious
// one and is stated on the page: the button, the cutoff and the two blinds
// are the same chair at any ring size, the two seats inside the cutoff are
// middle position, and anything further out is early.
export const POS_GROUPS = [
  { key: 'EP', label: 'EP', test: (p) => p >= 5 && p <= 7 },
  { key: 'MP', label: 'MP', test: (p) => p >= 2 && p <= 4 },
  { key: 'CO', label: 'CO', test: (p) => p === 1 },
  { key: 'BTN', label: 'BTN', test: (p) => p === 0 },
  { key: 'SB', label: 'SB', test: (p) => p === 9 },
  { key: 'BB', label: 'BB', test: (p) => p === 8 },
]

// Sum a stat across the raw position buckets that make up one PT4 column.
// Rates add as counts and never as an average of percentages: a mean of two
// rates over different samples is not a rate of anything.
export function groupCell(positions, groupTest, statIndex) {
  const i = statIndex
  let k = 0
  let n = 0
  let dealt = 0
  let seen = false
  for (const b of positions.buckets) {
    if (b.position == null || !groupTest(b.position)) continue
    seen = true
    dealt += b.dealt
    const s = b.stats[i]
    k += s.k || 0
    n += s.n || 0
  }
  if (!seen) return null
  const min = positions.stats[i].min_n
  return { k, n, dealt, value: n ? (100 * k) / n : 0, readable: n >= min }
}
