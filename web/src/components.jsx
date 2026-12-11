import { Component } from 'react'
import { sessionName } from './lib/format.js'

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
        <p className="note">The usual cause is the server and the built page
        being out of step — one of them restarted or was rebuilt and the other
        was not, so a field the page expects is missing from the API. Restart
        the server, or rebuild <span className="mono">web/</span>, and
        reload.</p>
        <p className="note">Nothing is wrong with your data: this is the page,
        not the parse. The other pages still work.</p>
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

// The stat battery itself, shared by the opponent page and the hero page.
//
// It is one component because the two pages must stay comparable: the gates
// behind every rate are the same (db/battery._battery), so the tabs, the
// counts beside each value, the greying rule and the blocked list have to
// read the same way on both. Two copies of this drifted apart the moment one
// of them gained a stat.
//
// What is NOT in here is whose numbers these are and what was excluded from
// them -- an opponent sets hands aside for not being dealt in, the hero for
// its seat never being found -- so each page writes its own heading and its
// own exclusions around this.
function byReason(blocked) {
  const groups = new Map()
  for (const b of blocked) {
    if (!groups.has(b.reason)) groups.set(b.reason, [])
    groups.get(b.reason).push(b.label)
  }
  return [...groups]
}

export function Battery({ stats, tab, onTab }) {
  return (
    <>
      {/* The table size is part of the stat, not a footnote: position is
          relative to the blinds and the number of players still to act
          behind you is what VPIP and PFR are a judgement about, so the same
          number means different things at 6-max and 9-max. */}
      {stats.table_sizes.length > 1 && (
        <p className="note"><strong>Table sizes seen:</strong>{' '}
          {stats.table_sizes.map((t) => (
            `${t.max_seats ? `${t.max_seats}-max` : 'size unknown'}: ${t.dealt}`
          )).join(' · ')}. Only {stats.table_size_label} is shown.</p>
      )}

      <div className="filters">
        {stats.tabs.map((t) => (
          <button key={t.key} type="button"
            className={`chip ${t.key === tab ? 'on' : ''}`}
            onClick={() => onTab(t.key)}>{t.label}</button>
        ))}
      </div>

      {stats.tabs.filter((t) => t.key === tab).map((t) => (
        <div key={t.key}>
          <table className="grid"><thead><tr>
            <th>stat</th>
            {/* PT4's format: the rate without a percent sign, then the
                counts behind it. See StatCell. */}
            <th className="num">value (k/n)</th>
          </tr></thead><tbody>
            {t.stats.map((s) => (
              <tr key={s.key}>
                <td><strong>{s.label}</strong>
                  <div className="sub-line dim">{s.note}</div></td>
                <td className="num"><StatCell stat={s} /></td>
              </tr>
            ))}
          </tbody></table>

          {!!t.note && <p className="note">{t.note}</p>}

          {/* Listed, not hidden, and never as a zero. A zero would read as
              "this player never 3-bets" rather than "nobody watched", and
              the shape of what is missing is the most useful thing this page
              can say about itself. Grouped by reason: a dozen stats blocked
              on the same missing thing is one fact about the parser. */}
          <h3 className="blocked-h">Not computed{' '}
            <span className="dim">({t.blocked.length})</span></h3>
          <table className="grid"><tbody>
            {byReason(t.blocked).map(([reason, labels]) => (
              <tr key={reason}>
                <td className="dim">{labels.join(', ')}</td>
                <td className="dim">{reason}</td>
              </tr>
            ))}
          </tbody></table>
        </div>
      ))}

      <p className="note"><strong>Never a bare percentage.</strong> The counts
      beside each value are the sample it came from — left is the rate, right
      is <code>made / opportunities</code>. A value greys out below the hands
      it would need for even a ±{Math.round(100 * stats.half_width)} point 95%
      interval at that stat&apos;s typical rate, which is a floor on absurdity
      rather than on usefulness.</p>

      <p className="note"><strong>Lower bounds.</strong> {stats.caveat}</p>

      {/* Positions are COLUMNS and stats are rows, not the other way round:
          the comparison a positional table exists for is one stat read across
          the ring, and the stat labels are far too long to be column headers.
          Order is the order of action, under the gun first, so the row reads
          the way the hand is played. */}
      {!!stats.positions.buckets.length && (
        <>
          <h3>By position</h3>
          <table className="grid pos"><thead><tr>
            <th>stat</th>
            {stats.positions.buckets.map((b) => (
              <th key={b.position} className="num">{b.label}
                <div className="sub-line dim">{b.dealt}</div></th>
            ))}
          </tr></thead><tbody>
            {stats.positions.stats.map((s, i) => (
              <tr key={s.key}>
                <td><strong>{s.label}</strong></td>
                {stats.positions.buckets.map((b) => (
                  <td key={b.position} className="num">
                    <PosCell stat={b.stats[i]} /></td>
                ))}
              </tr>
            ))}
          </tbody></table>
        </>
      )}

      <p className="note"><strong>Position.</strong> {stats.position_note}
        {!!stats.positions.unpositioned && (
          <> {stats.positions.unpositioned} seat-hand(s) carry no position and
          are absent from the split above.</>
        )}</p>

      <p className="note">{stats.size_note}</p>
    </>
  )
}
