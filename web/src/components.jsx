import { Component, createContext, useContext, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from './lib/api.js'
import { hms, sessionName } from './lib/format.js'
import { useAsync } from './lib/useAsync.js'
import * as PT4 from './lib/pt4.js'

export class ErrorBoundary extends Component {
  /* A page that throws must not take the whole app down.
   *
   * It did: the opponent page read `stats.table_sizes.length` against a
   * server that predated the field, React unmounted the tree, and the
   * result was a black screen with nothing on it -- no message, no nav, no
   * way to tell a crash from a hang. The cause took a session to find.
   *
   * Server and bundle drift apart whenever one is rebuilt or restarted
   * without the other, so this is a recurring shape rather than one bug,
   * and the useful thing is to name it where it happens. The header stays
   * mounted either way, so the rest of the app is still reachable.
   */
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    // Still log it: the boundary is for the person, not instead of the stack.
    console.error('page crashed', error, info)
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <section className="card danger">
        <h2>This page stopped rendering</h2>
        <p className="err-box mono">{String(this.state.error.message || this.state.error)}</p>
        <p className="note">Usually the server and the built page are out of
        step. Restart the server, or rebuild{' '}
        <span className="mono">web/</span>, and reload. Your data is
        fine.</p>
      </section>
    )
  }
}

export function Loading({ what = 'Loading' }) {
  return <p className="empty">{what}…</p>
}

export function Failed({ error, onRetry }) {
  return (
    <section className="card danger">
      <h2>Could not load</h2>
      <p className="mono">{String(error.message || error)}</p>
      {onRetry && <button className="btn" onClick={onRetry}>Try again</button>}
    </section>
  )
}

// A session is named by WHEN IT WAS PLAYED, never by its filename. A recording
// is called "Screen_Recording_2026-12-04_at_4.52.59_PM.mov", which tells a
// player nothing; "Thu 4 Dec, 4:52 PM" does. Falls back to the ingest time,
// and says so, rather than printing a date that is not the one asked for.
export function SessionName({ session }) {
  const n = sessionName(session)
  if (!n) {
    return (
      <span className="dim" title="this recording carried no start time in its
        container metadata, so this is when it was ingested">
        {session.created_at || 'undated'} <em>(ingested)</em>
      </span>
    )
  }
  return <>{n.date}<span className="dim">,</span> {n.time}</>
}

export function Pill({ kind, children }) {
  return <span className={`pill ${kind || ''}`}>{children}</span>
}

export function Stat({ value, label, bad }) {
  return (
    <div><b className={bad ? 'err' : undefined}>{value}</b><span>{label}</span></div>
  )
}

// Which table size the statistics cover. One size at a time, never pooled:
// position is defined against the blinds and the seats still to act behind
// you change with the ring, so one number over two sizes describes neither
// (railbird/db/queries.DEFAULT_TABLE_SIZE).
//
// Drawn from the size counts the API returns, which are over every size the
// subject was dealt at, so a size with hands but no rates is still offered
// and the page says so itself by showing nothing.
export function TableSize({ sizes, value, onChange }) {
  const seen = (sizes || []).filter((s) => s.max_seats)
  const known = seen.some((s) => s.max_seats === value)
  const opts = known ? seen : [...seen, { max_seats: value, dealt: 0 }]
  if (opts.length < 2) return null
  return (
    <div className="sizes">
      <div className="filters">
        {opts.sort((a, b) => b.max_seats - a.max_seats).map((s) => (
          <button key={s.max_seats} type="button"
            className={`chip ${s.max_seats === value ? 'on' : ''}`}
            onClick={() => onChange(s.max_seats)}>
            {s.max_seats}-max <i className="dim">{s.dealt}</i>
          </button>
        ))}
      </div>
      <p className="note">Only the 9-max ring is calibrated; another size is
      counted from the chairs in view, so it may be a 9-max table with empty
      seats.</p>
    </div>
  )
}

export function Bar({ value }) {
  return <span className="bar"><i style={{ width: `${Math.round(100 * (value || 0))}%` }} /></span>
}

// One stat, in PT4's own shape: `24 (26/123)` -- the rate with no percent
// sign, then the counts it came from.
//
// The counts are not decoration. Every number in the battery is a sample
// proportion over a corpus of hundreds of hands, where VPIP needs ~800
// opportunities to be worth +/-3 points, so a value shown alone is precision
// the data does not have. docs/stats.md 6 forbids a bare percentage outright:
// `n` is beside it so the reader can judge it, and the value greys out below
// the sample it would need for even a +/-10 point interval.
// One cell of the positional matrix. Same rule as StatCell -- the counts
// travel with the value -- but stacked rather than inline, because the matrix
// is nine stats wide and an inline `(k/n)` made every column too wide to
// compare across. The "too few" line is dropped here and the value is simply
// dim: splitting into nine buckets puts most cells under their minimum by
// construction, so printing the reason eighty times says nothing.
export function PosCell({ stat }) {
  if (!stat.n) return <span className="dim">—</span>
  return (
    <>
      <span className={stat.readable ? 'strong' : 'dim'}>{Math.round(stat.value)}</span>
      <div className="sub-line dim">{stat.k}/{stat.n}</div>
    </>
  )
}

export function StatCell({ stat }) {
  if (stat.kind === 'count') return <span className="strong">{stat.k}</span>
  // A mean, not a proportion: bb/100 is signed, needs a decimal, and its
  // sample line counts hands rather than opportunities. The same minimum-
  // sample rule applies and will not be met -- see Mean in db/battery.py.
  if (stat.kind === 'mean') {
    if (!stat.n) {
      return (
        <>
          <span className="dim">—</span>
          <div className="sub-line dim">no hands attributed</div>
        </>
      )
    }
    return (
      <>
        <span className={stat.readable ? 'strong' : 'dim'}>
          {stat.value > 0 ? '+' : ''}{stat.value.toFixed(1)}
        </span>
        {' '}
        <span className="dim">({stat.n} hands, {stat.k > 0 ? '+' : ''}{stat.k} bb)</span>
        {!stat.readable && (
          <div className="sub-line dim">too few — {stat.min_n} needed</div>
        )}
      </>
    )
  }
  // A ratio of two counts, not a proportion: AF is routinely above 1, so
  // the percent formatting below would show 2.5 as 250 and read as a bug.
  // The sample line counts the DENOMINATOR, which for AF is calls.
  if (stat.kind === 'ratio') {
    if (!stat.n) {
      return (
        <>
          <span className="dim">—</span>
          <div className="sub-line dim">no calls in a round that was read</div>
        </>
      )
    }
    return (
      <>
        <span className={stat.readable ? 'strong' : 'dim'}>
          {stat.value.toFixed(2)}
        </span>
        {' '}
        <span className="dim">({stat.k} agg / {stat.n} calls)</span>
        {!stat.readable && (
          <div className="sub-line dim">too few — {stat.min_n} needed</div>
        )}
      </>
    )
  }
  if (!stat.n) {
    return (
      <>
        <span className="dim">—</span>
        <div className="sub-line dim">no opportunities observed</div>
      </>
    )
  }
  return (
    <>
      <span className={stat.readable ? 'strong' : 'dim'}>{Math.round(stat.value)}</span>
      {' '}
      <span className="dim">({stat.k}/{stat.n})</span>
      {!stat.readable && (
        <div className="sub-line dim">too few — {stat.min_n} needed</div>
      )}
      {!!stat.unobserved && (
        <div className="sub-line dim">{stat.unobserved} dropped as unobserved</div>
      )}
    </>
  )
}

// ---------------------------------------------------------------------
// The statistics battery, laid out the way PokerTracker 4's player popup
// lays it out: a Tools / Preflop / Flop / Turn / River tab strip, a header
// band, a positional matrix preflop and a dense three-column grid postflop.
// The mapping of our stats onto that layout is `lib/pt4.js`.
//
// Every stat's definition is the tooltip on its own label; the page-level
// provenance is the "How these numbers are made" disclosure at the foot of
// each tab. Neither is printed beside the numbers.
// ---------------------------------------------------------------------

// One value, in PT4's shape: `24% (26/123)` -- the rate, then the counts
// behind it.
//
// PT4 itself drops the percent sign to save a character. These cells are
// wider than PT4's, and a column holding `0.85`, `+30.3` and `33` side by
// side needs the sign to say which is which.
//
// The counts are not decoration. Every number here is a sample proportion
// over hundreds of hands, where VPIP needs ~800 opportunities to be worth
// +/-3 points, so a value shown alone is precision the data does not have.
// docs/stats.md 6 forbids a bare percentage outright: `n` travels with it,
// and the value greys out below the sample it would need for even a +/-10
// point interval.
export function value(stat) {
  if (!stat) return { main: '—', sub: '', dim: true }
  if (stat.kind === 'count') return { main: String(stat.k), sub: '', dim: false }
  if (stat.kind === 'mean') {
    if (!stat.n) return { main: '—', sub: '(0)', dim: true }
    // A sign only where the number can be negative. bb/100 is a win rate
    // and `+2.6` says something; a bet size cannot be below zero, and a
    // plus in front of one reads as a bug.
    const signed = stat.key === 'bb_100'
    return {
      main: `${signed && stat.value > 0 ? '+' : ''}${stat.value.toFixed(1)}`,
      sub: `(${stat.n})`,
      dim: !stat.readable,
    }
  }
  // AF is a ratio of counts, routinely above 1, and a percent sign on it
  // would read as a bug.
  if (stat.kind === 'ratio') {
    if (!stat.n) return { main: '—', sub: '(0)', dim: true }
    return { main: stat.value.toFixed(2), sub: `(${stat.k}/${stat.n})`, dim: !stat.readable }
  }
  if (!stat.n) return { main: '—', sub: '(0/0)', dim: true }
  return {
    main: `${Math.round(stat.value)}%`,
    sub: `(${stat.k}/${stat.n})`,
    dim: !stat.readable,
  }
}

// The sample caveat, as a tooltip rather than a line of prose under every
// number.
//
// `note` here is only ever a hint written in `lib/pt4.js`, where our name
// for a stat differs from PT4's. The server no longer sends each stat's
// derivation (db/battery._served); it is in docs/stats.md.
function tip(stat, note) {
  const bits = []
  if (note) bits.push(note)
  if (stat && stat.n && !stat.readable) {
    bits.push(`Greyed out: ${stat.n} in the sample, ${stat.min_n} needed for `
      + 'even a rough interval at this stat’s typical rate.')
  }
  if (stat && !stat.n) bits.push('No opportunities observed.')
  if (stat && stat.unobserved) {
    bits.push(`${stat.unobserved} seat-rounds dropped as unobserved rather `
      + 'than scored as passive.')
  }
  return bits.join('\n\n')
}

// Clicking a number opens the seat-hands it counted. The handler is a
// context rather than a prop because every number on the page goes through
// `Val`, three layouts deep.
const PickStat = createContext(null)

export function Val({ stat, pick }) {
  const onPick = useContext(PickStat)
  const v = value(stat)
  const body = (
    <>
      <b className={v.dim ? 'dim' : 'hit'}>{v.main}</b>
      {!!v.sub && <i>{v.sub}</i>}
    </>
  )
  const key = pick ? pick.key : stat && stat.key
  if (!onPick || !key || !(stat.n || stat.k)) {
    return <span className="pt4-v">{body}</span>
  }
  return (
    <button type="button" className="pt4-v linked"
      onClick={() => onPick({ key, label: stat.label, ...pick })}>{body}</button>
  )
}

// A label/value pair, PT4's unit of postflop layout. A row we have no stat
// for is still drawn -- the gap is information, and dropping the row would
// make the page look complete when it is not.
function Pair({ label, stat, note, why }) {
  return (
    <tr className={stat ? undefined : 'absent'}>
      <th title={why ? `Not computed. ${why}` : tip(stat, note)}>{label}</th>
      <td className="num">{stat ? <Val stat={stat} /> : <span className="dim">—</span>}</td>
    </tr>
  )
}

export function PairGrid({ title, rows, by }) {
  return (
    <div className="pt4-col">
      {!!title && <h4>{title}</h4>}
      <table className="pt4"><tbody>
        {rows.map((r) => {
          const s = r.key ? by[r.key] : null
          const note = s ? r.hint : null
          return <Pair key={r.label} label={r.label} stat={s} note={note}
            why={r.key && !s ? 'This build of the server does not report it.' : r.why} />
        })}
      </tbody></table>
    </div>
  )
}

// PT4's preflop matrix: stats down, positions across.
//
// Our own position is seats off the button over the DEALT ring, which is
// right at any ring size but has no fixed name; PT4's columns are the named
// full-ring groups. `pt4.POS_GROUPS` is the mapping and `pt4.groupCell` sums
// a column -- as COUNTS, never as a mean of percentages, which would not be
// a rate of anything. The raw per-seat split is still one disclosure away.
//
// A row marked `vs` is grouped by the OPPONENT's position instead -- PT4's
// 3Bet VS Position -- and reads its cells from a second split the server
// sends alongside. Same numerator and denominator, so its Total matches the
// BY row above it.
function Matrix({ rows, by, positions, positionsVs }) {
  const index = new Map(positions.stats.map((s, i) => [s.key, i]))
  const vs = positionsVs || { stats: [], buckets: [] }
  const indexVs = new Map(vs.stats.map((s, i) => [s.key, i]))
  const groups = PT4.POS_GROUPS.filter((g) =>
    positions.buckets.some((b) => b.position != null && g.test(b.position)))
  return (
    <table className="pt4 matrix">
      <thead><tr>
        <th />
        <th className="num total">Total</th>
        {groups.map((g) => <th key={g.key} className="num">{g.label}</th>)}
      </tr></thead>
      <tbody>
        {rows.map((r) => {
          const s = r.key ? by[r.key] : null
          const split = r.vs ? vs : positions
          const i = r.key == null ? undefined
            : (r.vs ? indexVs : index).get(r.key)
          return (
            <tr key={r.label} className={s ? undefined : 'absent'}>
              <th title={s ? tip(s) : `Not computed. ${r.why || ''}`}>{r.label}</th>
              <td className="num total">
                {s ? <Val stat={s} /> : <span className="dim">—</span>}</td>
              {groups.map((g) => (
                <td key={g.key} className="num">
                  {i === undefined ? <span className="dim">—</span>
                    : <Val stat={cellStat(split, g, i)}
                      pick={r.vs ? undefined
                        : { key: r.key, label: `${r.label}, ${g.label}`,
                          position: buckets(positions, g) }} />}
                </td>
              ))}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function cellStat(positions, group, i) {
  const c = PT4.groupCell(positions, group.test, i)
  return c ? { ...c, kind: 'rate', min_n: positions.stats[i].min_n } : null
}

// The raw seats-off-the-button buckets that make up one PT4 column.
function buckets(positions, group) {
  return positions.buckets.map((b) => b.position)
    .filter((p) => p != null && group.test(p))
}

function flatten(stats) {
  const by = {}
  for (const t of stats.tabs) for (const s of t.stats) by[s.key] = s
  return by
}

function pick(by, keys) {
  return keys.filter((k) => by[k]).map((k) => ({ label: by[k].label, key: k }))
}

// Split a list of rows into n roughly equal columns, so a tab reads across
// rather than as one long strip down the left of a wide screen.
function columns(rows, n) {
  const per = Math.ceil(rows.length / n)
  const out = []
  for (let i = 0; i < rows.length; i += per) out.push(rows.slice(i, i + per))
  return out
}

// Provenance, folded away: what the numbers are over and what they exclude.
//
// The per-stat definitions that used to be listed here are gone. They are
// still the `title` tooltip on each label, which is where a definition is
// wanted -- beside the number -- rather than as a second copy of the page in
// prose at the foot of it.
function Notes({ stats, tabSpec }) {
  const counts = tabSpec ? tabSpec.stats.filter((s) => s.kind === 'count') : []
  return (
    <details className="prov">
      <summary>How these numbers are made</summary>
      <p className="note">Beside each rate is <code>made /
      opportunities</code>. A value greys out below the sample it would need
      for a ±{Math.round(100 * stats.half_width)} point 95% interval.</p>
      {!!tabSpec && !!tabSpec.note && <p className="note">{tabSpec.note}</p>}
      <p className="note">{stats.caveat}</p>
      <p className="note">Position columns are seats off the button over the
      ring actually dealt. {stats.size_note}</p>
      {!!tabSpec && !!tabSpec.blocked.length && (
        <>
          <h4 className="blocked-h">Not computed ({tabSpec.blocked.length})</h4>
          <table className="grid"><tbody>
            {byReason(tabSpec.blocked).map(([reason, labels]) => (
              <tr key={reason}>
                <td className="dim">{labels.join(', ')}</td>
                <td className="dim">{reason}</td>
              </tr>
            ))}
          </tbody></table>
        </>
      )}
      {!!counts.length && (
        <>
          <h4 className="blocked-h">Provenance counts</h4>
          <table className="pt4"><tbody>
            {counts.map((s) => (
              <tr key={s.key}>
                <th>{s.label}</th>
                <td className="num"><Val stat={s} /></td>
              </tr>
            ))}
          </tbody></table>
        </>
      )}
    </details>
  )
}

// The raw per-seat positional split, kept behind a disclosure. PT4's six
// columns are the view people read; this is the one that says what was
// actually measured, including the seats the grouping merges.
function RawPositions({ positions }) {
  if (!positions.buckets.length) return null
  return (
    <details className="prov">
      <summary>Every position, as measured ({positions.buckets.length} buckets)</summary>
      <table className="grid pos"><thead><tr>
        <th>stat</th>
        {positions.buckets.map((b) => (
          <th key={b.position} className="num">{b.label}
            <div className="sub-line dim">{b.dealt}</div></th>
        ))}
      </tr></thead><tbody>
        {positions.stats.map((s, i) => (
          <tr key={s.key}>
            <td><strong>{s.label}</strong></td>
            {positions.buckets.map((b) => (
              <td key={b.position} className="num"><PosCell stat={b.stats[i]} /></td>
            ))}
          </tr>
        ))}
      </tbody></table>
    </details>
  )
}

function byReason(blocked) {
  const groups = new Map()
  for (const b of blocked) {
    if (!groups.has(b.reason)) groups.set(b.reason, [])
    groups.get(b.reason).push(b.label)
  }
  return [...groups]
}

// The battery itself, shared by the opponent page and the hero page.
//
// It is one component because the two pages must stay comparable: the gates
// behind every rate are the same (db/battery._battery), so the tabs, the
// counts beside each value and the greying rule have to read the same way on
// both. Two copies of this drifted apart the moment one of them gained a
// stat.
//
// What is NOT in here is whose numbers these are and what was excluded from
// them -- an opponent sets hands aside for not being dealt in, the hero for
// its seat never being found -- so each page writes its own heading and its
// own exclusions around this. `subject` is only the name in the header band.
export function Battery({ stats, tab, onTab, subject, source }) {
  const by = flatten(stats)
  const spec = Object.fromEntries(stats.tabs.map((t) => [t.key, t]))
  const active = PT4.TABS.some((t) => t.key === tab) ? tab : 'tools'
  const [picked, setPicked] = useState(null)

  return (
    <PickStat.Provider value={source ? setPicked : null}>
    <div className="pt4-wrap">
      <div className="pt4-tabs">
        {PT4.TABS.map((t) => (
          <button key={t.key} type="button"
            className={t.key === active ? 'on' : ''}
            onClick={() => onTab(t.key)}>{t.label}</button>
        ))}
      </div>

      <div className="pt4-body">
        <Header stats={stats} by={by} subject={subject} />
        {active === 'tools' && <Tools stats={stats} by={by} spec={spec} />}
        {active === 'preflop' && <Preflop stats={stats} by={by} spec={spec} />}
        {['flop', 'turn', 'river'].includes(active) && (
          <Street street={active} stats={stats} by={by} spec={spec} />
        )}
      </div>
    </div>
    {picked && <HandsBehind source={source} picked={picked}
      onClose={() => setPicked(null)} />}
    </PickStat.Provider>
  )
}

// The hands behind one number, in a panel beside the page.
//
// It lists the DENOMINATOR's seat-hands and says what each one did, because
// a rate is only checkable against the opportunities it declined. The server
// gates it exactly as it gates the number (db/battery.stat_hands).
function HandsBehind({ source, picked, onClose }) {
  const pos = (picked.position || []).join(',')
  const { data, loading, error, reload } = useAsync(
    () => api.statHands(picked.key, { ...source, position: picked.position }),
    [picked.key, pos, source.playerId, source.videoId, source.maxSeats])

  return (
    <aside className="behind">
      <div className="behind-top">
        <h4>{picked.label}</h4>
        <button type="button" className="chip" onClick={onClose}>close</button>
      </div>
      {loading && <Loading what="Loading hands" />}
      {error && <Failed error={error} onRetry={reload} />}
      {!!data && (!data.hands.length ? <p className="dim">No hands.</p> : (
        <>
          <p className="note">{data.shown} of {data.total} seat-hands this
          number counted, newest first.</p>
          <table className="grid">
            <thead><tr>
              <th>hand</th><th>table</th><th className="num">seat</th>
              <th>position</th><th>board</th><th className="num">did</th><th>at</th>
            </tr></thead>
            <tbody>
              {data.hands.map((h) => (
                <tr key={`${h.hand_id}-${h.seat}`}>
                  <td><Link className="mono" to={`/hand/${h.hand_id}`}>
                    {h.hand_id.slice(0, 8)}</Link></td>
                  <td>{h.pool} {h.table_no}</td>
                  <td className="num">{h.seat}</td>
                  <td>{h.position_label}</td>
                  <td className="mono">{h.board || '—'}</td>
                  <td className="num">{did(data.kind, h)}</td>
                  <td className="dim mono">{hms(h.t_start_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ))}
    </aside>
  )
}

// What one seat-hand contributed. A rate's row is a yes or a no; AF's row is
// its two counts; a count or a mean is the value itself.
function did(kind, h) {
  if (kind === 'ratio') return `${h.k}/${h.n}`
  if (kind === 'mean') return h.k == null ? '—' : h.k.toFixed(1)
  if (kind === 'count') return h.k
  return h.k ? 'yes' : <span className="dim">no</span>
}

// The band across the top of PT4's popup: who this is, and the handful of
// numbers that are a summary of them. Present on every tab, as it is there.
function Header({ stats, by, subject }) {
  return (
    <div className="pt4-head">
      <span className="who">{subject || 'player'}</span>
      {PT4.HEADER.map((h) => {
        const s = h.key ? by[h.key] : null
        return (
          <span key={h.label} className="item"
            title={s ? tip(s) : `Not computed. ${h.why || ''}`}>
            <em>{h.label}</em>
            {s ? <Val stat={s} /> : <span className="dim">—</span>}
          </span>
        )
      })}
      <span className="item"><em>Hands</em><b className="hit">{stats.dealt}</b></span>
    </div>
  )
}

function Tools({ stats, by, spec }) {
  return (
    <>
      <h3 className="pt4-band">Preflop</h3>
      <Matrix rows={PT4.PREFLOP_ROWS} by={by} positions={stats.positions}
        positionsVs={stats.positions_vs} />

      <div className="pt4-grid three">
        {PT4.POSTFLOP.map((c) => (
          <PairGrid key={c.title} title={c.title} rows={c.rows} by={by} />
        ))}
      </div>

      <h3 className="pt4-band">Showdown and money</h3>
      <div className="pt4-grid four">
        {columns(pick(by, PT4.SHOWDOWN), 4).map((rows, i) => (
          <PairGrid key={i} rows={rows} by={by} />
        ))}
      </div>

      <Leftovers stats={stats} by={by} />
      <RawPositions positions={stats.positions} />
      <Notes stats={stats} tabSpec={spec.showdown} />
    </>
  )
}

// Whatever the server reports that PT4's layout has no cell for. A stat
// added to `db/battery.py` turns up here rather than vanishing, which is the
// failure mode of pinning a layout to a hand-written list of keys.
function Leftovers({ stats, by }) {
  const placed = PT4.placed()
  // Counts are left out on purpose: they are provenance -- how many of a
  // rate's numerators came from which channel -- and they are gathered in
  // the disclosure at the foot of the tab, where the rest of the
  // provenance lives.
  const rest = Object.keys(by).filter((k) => !placed.has(k)
    && by[k].kind !== 'count'
    && !PT4.STREETS.some((st) => PT4.isStreet(k, st)))
  if (!rest.length) return null
  return (
    <>
      <h3 className="pt4-band">Everything else this build reports</h3>
      <div className="pt4-grid four">
        {columns(pick(by, rest), 4).map((rows, i) => (
          <PairGrid key={i} rows={rows} by={by} />
        ))}
      </div>
    </>
  )
}

function Preflop({ stats, by, spec }) {
  return (
    <>
      <h3 className="pt4-band">Preflop</h3>
      <Matrix rows={PT4.PREFLOP_ROWS} by={by} positions={stats.positions}
        positionsVs={stats.positions_vs} />

      <h3 className="pt4-band">The rest of the preflop battery</h3>
      <div className="pt4-grid four">
        {columns(pick(by, PT4.PREFLOP_EXTRA), 4).map((rows, i) => (
          <PairGrid key={i} rows={rows} by={by} />
        ))}
      </div>

      <RawPositions positions={stats.positions} />
      <Notes stats={stats} tabSpec={spec.preflop} />
    </>
  )
}

function Street({ street, stats, by, spec }) {
  const label = street[0].toUpperCase() + street.slice(1)
  const grid = street === 'flop' ? PT4.POSTFLOP : null
  return (
    <>
      {grid ? (
        <div className="pt4-grid three">
          {grid.map((c) => <PairGrid key={c.title} title={c.title} rows={c.rows} by={by} />)}
        </div>
      ) : null}

      <h3 className="pt4-band">{label}</h3>
      <div className="pt4-grid four">
        {columns(pick(by, PT4.streetKeys(by, street)), 4).map((rows, i) => (
          <PairGrid key={i} rows={rows} by={by} />
        ))}
      </div>

      <Notes stats={stats} tabSpec={spec[street]} />
    </>
  )
}
