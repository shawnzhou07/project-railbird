import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { duration, elapsed, hms, stake } from '../lib/format.js'
import { Failed, Loading, Pill, SessionName, Stat } from '../components.jsx'

const FILTERS = ['all', 'ok', 'partial', 'invalid']

export default function Session() {
  const { id } = useParams()
  const [params, setParams] = useSearchParams()
  const validity = params.get('validity') || 'all'
  const fault = params.get('fault') || ''
  const { data, loading, error, reload } =
    useAsync(() => api.session(id, validity, fault), [id, validity, fault])

  // The two filters are independent and both live in the URL, so a filtered
  // hand list is a link someone can keep: changing one must not drop the
  // other.
  const setFilter = (next) => {
    const q = { validity, fault, ...next }
    setParams(Object.fromEntries(
      Object.entries(q).filter(([k, v]) => v && !(k === 'validity' && v === 'all'))))
  }

  if (loading && !data) return <Loading what="Loading session" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { session: s, tables, hands, counts, total, players, faults } = data
  const ok = counts.ok || 0

  return (
    <>
      <nav className="crumb"><Link to="/">← sessions</Link></nav>

      <section className="card">
        <h1><SessionName session={s} /></h1>
        <div className="meta">
          {s.stakes.map((k, i) => <Pill key={i}>{stake(k)}</Pill>)}
          <span>
            {s.tables_at_once || '—'} table{s.tables_at_once === 1 ? '' : 's'}
            {s.max_seats?.length === 1 && ` · ${s.max_seats[0]}-max`}
          </span>
          {s.tables > s.tables_at_once && (
            <span className="dim"
              title={`${s.table_sessions} table sessions — a table left and `
                + 'rejoined counts twice'}>
              {s.tables} played over the session
            </span>
          )}
          <span>{duration(s.duration_s)}</span>
          <Pill kind={s.stalled ? 'failed' : s.status}>
            {s.stalled ? 'stalled' : s.status}</Pill>
          {/* The list page says how long an ingest has been going; without it
              here a running parse looks identical to a dead one, which is
              exactly the confusion this page caused. */}
          {(s.status === 'running' || s.status === 'pending') && (
            <span className="dim mono">
              {elapsed(s.elapsed_s)}
              {s.eta_s != null && !s.stalled && <> · ~{elapsed(s.eta_s)} left</>}
              {s.phase && !s.stalled && <> · {s.phase}</>}
              {s.stalled && <> · no progress for {elapsed(s.since_beat_s)}</>}
            </span>
          )}
          <span className="dim">{s.width}×{s.height} · {Math.round(s.fps || 0)} fps source</span>
        </div>
        <div className="sub-line dim mono">
          {s.path ? s.path.split('/').pop() : s.video_id}</div>
        {s.error && <pre className="err-box">{s.error}</pre>}

        <div className="stats">
          <Stat value={total} label="hands" />
          <Stat value={ok} label="complete" />
          <Stat value={counts.partial || 0} label="partial" />
          <Stat value={counts.invalid || 0} label="invalid" />
          <Stat value={total ? `${Math.round(100 * (total - ok) / total)}%` : '—'}
            label="flagged" bad={total && total - ok > 0} />
          <Stat value={s.opponents || 0} label="opponents" />
        </div>
        <p className="note">Flagged hands are kept and excluded from stats by
        default, never dropped — a missing hand and an unreadable one mean
        different things.</p>
      </section>

      {!!tables.length && (
        <section className="card">
          <h2>Tables <span className="dim">({tables.length} table session{tables.length === 1 ? '' : 's'})</span></h2>
          <table className="grid">
            <thead><tr>
              <th>table</th><th>stakes</th><th className="num">seats</th>
              <th className="num">hands</th><th className="num">clean</th><th>when</th>
            </tr></thead>
            <tbody>
              {tables.map((t) => (
                <tr key={t.table_session_id}>
                  <td className="strong">{t.game} {t.pool} {t.table_no}</td>
                  <td>{stake(t)}</td>
                  <td className="num">{t.max_seats || '—'}</td>
                  <td className="num">{t.hands}</td>
                  <td className="num">{t.hands_ok}</td>
                  <td className="dim mono">{hms(t.t_from)}–{hms(t.t_to)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">A table session is one contiguous span at one
          table. Leaving and rejoining later is a new session with the same
          table id — stacks, seating and opponents have all moved on.</p>
        </section>
      )}

      {!!players.length && (
        <section className="card">
          <h2>Opponents <span className="dim">({players.length} in this session)</span></h2>
          <table className="grid">
            <thead><tr><th>name</th><th className="num">tables</th><th className="num">hands</th></tr></thead>
            <tbody>
              {players.map((p) => (
                <tr key={p.player_id}>
                  <td><Link to={`/opponent/${p.player_id}`}>{p.display_name || '—'}</Link></td>
                  <td className="num">{p.tables}</td>
                  <td className="num">{p.hands}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {!!faults.length && (
        <section className="card">
          <h2>Why hands are flagged <span className="dim">({faults.length} fault{faults.length === 1 ? '' : 's'})</span></h2>
          {/* Unflagging hands is the standing job, and until now this number
              could only be read in a terminal, one recording's notes file at
              a time (scripts/flag_census.py). Counted per HAND, the same way
              that script counts, so the two are comparable: a fault that
              reports itself over four hundred frames is one hand's problem. */}
          <table className="grid">
            <thead><tr>
              <th>fault</th><th>breaks</th><th className="num">hands</th>
              <th className="num">of all</th><th></th>
            </tr></thead>
            <tbody>
              {faults.map((f) => (
                <tr key={`${f.kind}|${f.breaks}`}
                  className={fault === f.kind ? 'sel' : ''}>
                  <td>{f.kind}
                    {f.cost && <div className="dim">lost {f.cost}</div>}</td>
                  <td>{f.breaks
                    ? <Pill>{f.breaks}</Pill>
                    : <span className="dim" title="reported blocked, but the record read the field anyway">cost nothing</span>}</td>
                  <td className="num">{f.hands}</td>
                  <td className="num dim">
                    {total ? `${Math.round(100 * f.hands / total)}%` : '—'}</td>
                  <td className="num">
                    <button className="chip"
                      onClick={() => setFilter({
                        fault: fault === f.kind ? '' : f.kind })}>
                      {fault === f.kind ? 'clear' : 'show hands'}</button></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">A hand carrying any fault counts in no statistic,
          so the top row is the detector that costs the most. “Breaks” says
          what the fault takes down; a fault with nothing there was reported
          blocked and read anyway, and rides on a good hand.</p>
        </section>
      )}

      <section className="card">
        <div className="head">
          <h2>Hands</h2>
          {/* The only way into the one page that asks rather than reports.
              A parse nothing checks is a parse nobody can measure.

              Gated on there being hands at all rather than on CLEAN hands:
              a session whose every hand came back flagged is the one most
              worth looking at by hand, since checking a flagged hand is how
              a wrong flag gets caught. */}
          {!!total && (
            <Link className="btn" to={`/session/${id}/verify`}>
              Check these hands yourself</Link>)}
        </div>
        <p className="note">Watch the recording back and correct what the
        parse read — the only ground truth there is.</p>
        <div className="filters">
          {FILTERS.map((f) => (
            <button key={f} className={`chip ${validity === f ? 'on' : ''}`}
              onClick={() => setFilter({ validity: f })}>{f}</button>
          ))}
        </div>
        {!!fault && (
          <p className="note">Showing the {hands.length} hand{hands.length === 1 ? '' : 's'} flagged
          <strong> {fault}</strong>.{' '}
          <button className="linkish" onClick={() => setFilter({ fault: '' })}>
            show all hands</button></p>
        )}
        {!hands.length ? <p className="empty">No hands match.</p> : (
          <table className="grid">
            <thead><tr>
              <th>hand</th><th>table</th><th>at</th><th className="num">seats</th>
              <th>board</th><th className="num">pot</th><th>validity</th>
              <th>why</th>
            </tr></thead>
            <tbody>
              {hands.map((h) => (
                <tr key={h.hand_id}>
                  <td><Link className="mono" to={`/hand/${h.hand_id}`}>{h.hand_id.slice(0, 8)}</Link></td>
                  <td>{h.pool} {h.table_no}</td>
                  <td className="dim mono">
                    {h.t_start_ms != null ? hms(h.t_start_ms) : `f${h.frame_start}`}</td>
                  <td className="num">{h.n_seats}</td>
                  <td className="mono">{h.board || '—'}</td>
                  <td className="num">{h.pot == null ? '—' : h.pot.toFixed(1)}</td>
                  <td><Pill kind={`v-${h.validity}`}>{h.validity}</Pill></td>
                  {/* What put it there, in the list rather than one click
                      down: a row reading `partial` with no reason is a row
                      that has to be opened to be understood. */}
                  <td className="dim why">
                    {h.faults.filter((f) => f.breaks).map((f, i) => (
                      <div key={i} title={f.cause || ''}>{f.kind}</div>
                    ))}
                    {!h.faults.some((f) => f.breaks) && '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  )
}
