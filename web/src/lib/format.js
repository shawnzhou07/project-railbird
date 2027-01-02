// Formatting lives on the client because the browser knows the user's zone and
// locale and the server does not. `started_at` arrives as UTC from the
// recording's own container metadata; Date handles the conversion.

export function sessionName(s) {
  const t = s.started_at ? new Date(s.started_at) : null
  if (!t || isNaN(t)) return null
  return {
    date: t.toLocaleDateString(undefined,
      { weekday: 'short', day: 'numeric', month: 'short' }),
    time: t.toLocaleTimeString(undefined,
      { hour: 'numeric', minute: '2-digit' }),
  }
}

// `sessionName` as one string, for a chip or a cell with no room for the
// two-line component. A recording carrying no start time has no name to
// show, and an unlabelled chip is unclickable in practice, so it falls back
// to the ingest date and then to the id.
export function sessionLabel(s) {
  const n = sessionName(s)
  if (n) return `${n.date}, ${n.time}`
  return s.created_at || (s.video_id || '').slice(0, 8) || 'undated'
}

// Duration of the recording, in words rather than raw seconds.
export function duration(seconds) {
  if (!seconds) return '?'
  const s = Math.round(seconds)
  if (s >= 3600) return `${Math.floor(s / 3600)}h ${String(Math.floor(s / 60) % 60).padStart(2, '0')}m`
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`
}

// "$0.25/$0.50 ($0.10)" -- the ante only when there is one.
export function stake(t) {
  if (t == null || t.bb == null) return '?'
  const n = (x) => `$${Number(x).toLocaleString(undefined, { maximumFractionDigits: 2 })}`
  return `${n(t.sb ?? 0)}/${n(t.bb)}${t.ante ? ` (${n(t.ante)})` : ''}`
}

// Position within the recording, for scrubbing back to a hand.
export function hms(ms) {
  if (ms == null) return '?'
  const s = Math.floor(ms / 1000)
  const h = Math.floor(s / 3600)
  const m = String(Math.floor(s / 60) % 60).padStart(2, '0')
  const sec = String(s % 60).padStart(2, '0')
  return h ? `${h}:${m}:${sec}` : `${m}:${sec}`
}

export function gb(bytes) {
  return `${(bytes / 1073741824).toFixed(1)} GB`
}

export function pct(n) {
  return n == null ? '—' : `${Math.round(n)}%`
}

// Elapsed/remaining wall-clock on a running ingest. Distinct from `duration`,
// which describes the recording: this one counts seconds the user is waiting,
// so it stays short and keeps the seconds visible below an hour.
export function elapsed(seconds) {
  if (seconds == null) return null
  const s = Math.max(0, Math.round(seconds))
  if (s < 60) return `${s}s`
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`
  return `${Math.floor(s / 3600)}h ${String(Math.floor(s / 60) % 60).padStart(2, '0')}m`
}
