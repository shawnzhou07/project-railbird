import { sessionName } from './lib/format.js'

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
