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
  // Our `limp_call` is this stat: the seat's first preflop turn is a call
  // with no raise standing, and a later turn facing a raise is a call too
  // (ladder.py). PT4's name is kept because this is PT4's layout.
  { label: 'Limp & Call Raise', key: 'limp_call' },
]

// The rest of our preflop battery, which PT4 keeps on other screens. Shown
// under the matrix on the Preflop tab so nothing is lost by adopting the
// layout.
export const PREFLOP_EXTRA = [
  'limp', 'over_limp', 'isolate', 'cold_call', 'call_3bet',
  'fold_rfi', 'fold_squeeze', 'defend_bb', 'defend_sb',
  'steal_att', 'steal_success', 'fold_bb_steal', 'fold_sb_steal',
  'p_3bet_ip', 'p_3bet_oop', 'p_3bet_steal', 'af_p', 'afq_p',
  'open_size', 'p_3bet_size', 'p_3bet_mult',
]

// Dropped on purpose, and the only keys that are. Neither is on the PT4
// popup and each has a better twin already on the page:
//
//   fold_pf        read off presence, so it cannot tell a fold from a
//                  disconnect, and it only scores hands that reached a flop.
//   fold_pf_raise  the two blinds folding to any open. Fold BB/SB to Steal
//                  is the PT4 version, and Defend BB/SB is its complement.
//
// Listed here rather than merely left out of the layout so that `placed()`
// counts them and the Tools tab does not re-surface them as leftovers.
export const HIDDEN = ['fold_pf', 'fold_pf_raise']

// PT4's three postflop columns, exactly as the popup orders them.
export const POSTFLOP = [
  {
    title: 'Flop',
    rows: [
      { label: 'CBet Flop', key: 'cbet_flop' },
      { label: 'Fold to CBet', key: 'fold_cbet_flop' },
      { label: 'Call CBet', key: 'call_cbet_flop' },
      { label: 'CBet in 3Bet+ Pot', key: 'cbet_flop_3b', hint: THREE_BET_POT() },
      { label: 'Fold to CBet in 3Bet+ Pot', key: 'fold_cbet_flop_3b', hint: THREE_BET_POT() },
      { label: 'Call CBet in 3Bet+ Pot', key: 'call_cbet_flop_3b', hint: THREE_BET_POT() },
      { label: 'Raise CBet', key: 'raise_cbet_flop' },
      // WIDER than PT4's: ours is folding to a raise from anybody on the
      // street, PT4's is folding to the raise of this seat's own cbet.
      { label: 'Fold to Raise After CBet', key: 'fold_raise_flop',
        hint: 'Wider than PT4\u2019s: this is folding to a raise from anyone '
          + 'on the flop, not only to a raise of this seat\u2019s own cbet.' },
    ],
  },
  {
    title: 'General Post Flop',
    rows: [
      { label: 'CBet Turn', key: 'cbet_turn' },
      { label: 'Donk', key: 'donk_flop' },
      { label: 'Fold to Donk', key: 'fold_donk_flop' },
      { label: 'Call Donk', key: 'call_donk_flop' },
      { label: 'Raise Donk', key: 'raise_donk_flop' },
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
      // PT4 calls the re-raise of a check-raise a 3bet; we call it a
      // reraise. Same flag.
      { label: '3Bet Check Raise', key: 'raise_cr_flop' },
      { label: 'Call Check Raise', key: 'call_cr_flop' },
      { label: 'Fold to Check Raise', key: 'fold_cr_flop' },
      { label: 'Fold to Flop Float Bet', key: null, why: VS_FLOAT() },
      { label: 'Fold to Turn Float Bet', key: null, why: VS_FLOAT() },
    ],
  },
]

function THREE_BET_POT() {
  return 'The same cbet stat with the pot\u2019s preflop shape as a '
    + 'condition. Read the unobserved count on this row carefully: a hand '
    + 'whose shape IS known and was a small pot scores 0 of 0, while a hand '
    + 'with no shape at all \u2014 the money did not reconcile, or the button '
    + 'was not corroborated \u2014 is counted unobserved. Unobserved here '
    + 'means we could not tell which pot this was, not that the street went '
    + 'unread.'
}



function FLOAT_SHIFT() {
  return 'PT4 names the float after the street whose bet was called; this is '
    + 'our flag for the bet that followed it, one street on.'
}

function VS_FLOAT() {
  return 'The answer to somebody else’s float. We record the float; who '
    + 'faced it is not stored as its own opportunity.'
}

// A street tab shows the PT4 grid where there is one, and then every other
// stat this build reports for that street. Derived rather than listed: a
// stat added to `db/battery.py` appears by itself, which a hand-written list
// of keys does not do.
export function streetKeys(by, street) {
  const placedKeys = placed()
  return Object.keys(by).filter((k) => isStreet(k, street) && !placedKeys.has(k)
    && !k.startsWith('cnt_') && !k.startsWith('path_'))
}

export function isStreet(key, street) {
  return key === `saw_${street}` || key.endsWith(`_${street}`)
}

export const STREETS = ['flop', 'turn', 'river']

// The showdown and money family. PT4 keeps most of it in the header band; the
// rest sits under it on the Tools tab rather than getting a tab of its own,
// because the popup has no sixth tab.
export const SHOWDOWN = ['won_hand', 'saw_showdown', 'wtsd', 'won_sd',
  'won_wsf', 'bb_100', 'af_all', 'afq_all', 'af_post', 'afq_post']

// Every key the layout above places somewhere. Anything the server reports
// and this list does not hold is shown on the Tools tab under "everything
// else", so a stat added to `db/battery.py` can never silently disappear
// from the page for want of an entry here.
export function placed() {
  const keys = new Set([...SHOWDOWN, ...PREFLOP_EXTRA, ...HIDDEN])
  for (const r of PREFLOP_ROWS) if (r.key) keys.add(r.key)
  for (const c of POSTFLOP) for (const r of c.rows) if (r.key) keys.add(r.key)
  for (const h of HEADER) if (h.key) keys.add(h.key)
  return keys
}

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
