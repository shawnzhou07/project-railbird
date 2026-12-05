import { Link } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { duration, elapsed, stake } from '../lib/format.js'
import { Bar, Failed, Loading, Pill, SessionName } from '../components.jsx'
import { useEffect, useState } from 'react'

export default function Sessions() {
  const { data, loading, error, reload } = useAsync(() => api.sessions(), [])
  const [busyId, setBusyId] = useState(null)
  const [failed, setFailed] = useState(null)

  // Re-parsing is the expected thing, not a recovery step: the CV keeps
  // improving and the artifact is regenerated from scratch each time. The
  // video_id is content-addressed, so this overwrites the same session rather
  // than making a second one for the same recording.
  async function reingest(s) {
    setBusyId(s.video_id); setFailed(null)
    try {
      await api.reingest(s.video_id)
      await reload()
    } catch (e) {
      setFailed({ id: s.video_id, message: e.message })
    } finally {
      setBusyId(null)
    }
  }
  const busy = (data?.sessions || []).some(
    (s) => s.status === 'pending' || s.status === 'running')

  // Poll only while something is actually parsing. A finished page keeping a
  // timer alive is pure waste on a local app that is often left open.
  useEffect(() => {
    if (!busy) return
    const t = setInterval(reload, 1500)
    return () => clearInterval(t)
  }, [busy, reload])

  if (loading && !data) return <Loading what="Loading sessions" />
  if (error) return <Failed error={error} onRetry={reload} />
  const sessions = data.sessions

  return (
    <>
      <section className="head">
        <h1>Sessions</h1>
        <Link className="btn" to="/ingest">Ingest a recording</Link>
      </section>

      {!sessions.length ? (
        <section className="card empty-state">
          <p>No sessions yet.</p>
          <p className="note">Ingest a screen recording and it appears here,
          named by when you played it rather than by its filename.</p>
          <Link className="btn" to="/ingest">Ingest a recording</Link>
        </section>
      ) : (
        <>
          <section className="card">
            <table className="grid">
              <thead><tr>
                <th>session</th><th>stakes</th><th className="num">tables</th>
                <th className="num">duration</th><th className="num">hands</th>
                <th className="num">flagged</th>
                <th className="num">opponents</th><th></th>
              </tr></thead>
              <tbody>
                {sessions.map((s) => (
                  <tr key={s.video_id}>
                    <td>
                      <Link className="strong" to={`/session/${s.video_id}`}>
                        <SessionName session={s} />
                      </Link>
                      <div className="sub-line mono">{s.width}×{s.height}</div>
                    </td>
                    <td>{s.stakes.length
                      ? s.stakes.map((k, i) => <Pill key={i}>{stake(k)}</Pill>)
                      : <span className="dim">—</span>}</td>
                    <td className="num">
                      {s.tables_at_once || '—'}
                      {s.max_seats?.length === 1 && (
                        <span className="dim"> · {s.max_seats[0]}-max</span>
                      )}
                      {/* Distinct tables and table sessions are real but they
                          are not "how many tables was I playing" -- a table
                          change makes them bigger without another window
                          being open. Kept as detail, not as the headline. */}
                      {s.tables > s.tables_at_once && (
                        <div className="sub-line dim"
                          title={`${s.tables} different tables over the session, in `
                            + `${s.table_sessions} table sessions — a table left and `
                            + `rejoined counts twice`}>
                          {s.tables} played
                        </div>
                      )}
                    </td>
                    <td className="num">{duration(s.duration_s)}</td>
                    <td className="num">{s.hands || '—'}</td>
                    <td className="num">
                      {s.flagged_pct == null ? '—' : (
                        <>
                          <span className={s.flagged_pct > 20 ? 'warn-t' : undefined}>
                            {Math.round(s.flagged_pct)}%</span>{' '}
                          <span className="dim">{s.flagged}</span>
                        </>
                      )}
                    </td>
                    <td className="num">{s.opponents || '—'}</td>
                    <td>
                      {s.status === 'done' || s.status === 'failed' ? (
                        <>
                          <Pill kind={s.status === 'done' ? 'done' : 'failed'}>
                            {s.status}</Pill>
                          <div className="sub-line">
                            <button className="btn-small" disabled={busyId === s.video_id}
                              onClick={() => reingest(s)}
                              title={s.sample_fps
                                ? `Parse again at ${s.sample_fps} fps, the rate it used before`
                                : 'Parse this recording again'}>
                              {busyId === s.video_id ? 'starting…' : 're-ingest'}
                            </button>
                          </div>
                          {failed?.id === s.video_id && (
                            <div className="sub-line warn-t">{failed.message}</div>
                          )}
                        </>
                      ) : (
                            <>
                              <Pill kind={s.stalled ? 'failed' : 'running'}>
                                {s.stalled ? 'stalled' : s.status}</Pill>
                              <Bar value={s.progress} />
                              <div className="sub-line mono">
                                {elapsed(s.elapsed_s)}
                                {s.eta_s != null && !s.stalled
                                  && <> · ~{elapsed(s.eta_s)} left</>}
                              </div>
                              {/* The bar only covers frame reading. Naming the
                                  stage is what separates a long tail phase --
                                  the evidence pass re-decodes the whole video
                                  -- from a job that has actually died. */}
                              {s.phase && !s.stalled && (
                                <div className="sub-line dim">{s.phase}</div>
                              )}
                              {s.stalled && (
                                <div className="sub-line warn-t">
                                  {s.phase ? <>stuck in {s.phase} · </> : null}
                                  no progress for {elapsed(s.since_beat_s)}
                                </div>
                              )}
                            </>
                          )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
          <p className="note">Newest first by when the session was
          <em> played</em> — read from the recording's own metadata, not from
          when it was ingested. <strong>tables</strong> is how many were open
          at once, which is what multi-tabling means; where a second line says
          “N played”, a table was changed, so more tables were seen over the
          session than were ever on screen together.</p>
        </>
      )}
    </>
  )
}
