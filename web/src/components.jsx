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
