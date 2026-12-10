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
