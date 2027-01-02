import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Failed, Loading, Pill, TableSize, value } from '../components.jsx'

// PT4's player-list columns. The keys are the battery's own, so a number
// here and the same number on the profile come from one query.
const COLS = [
  { key: 'vpip', label: 'vpip' },
  { key: 'pfr', label: 'pfr' },
  { key: 'p_3bet', label: '3bet' },
  { key: 'af_all', label: 'af' },
  { key: 'wtsd', label: 'wtsd' },
  { key: 'won_sd', label: 'w$sd' },
]

export default function Opponents() {
  const [params, setParams] = useSearchParams()
  const q = params.get('q') || ''
  const [draft, setDraft] = useState(q)

  // Search as you type, but not on every keystroke -- each one is a SQL LIKE
  // across every alias.
  useEffect(() => {
    const t = setTimeout(() => {
      setParams(draft ? { q: draft } : {}, { replace: true })
    }, 200)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft])

  const [seats, setSeats] = useState(9)
  const { data, loading, error, reload } = useAsync(
    () => api.opponents(q, seats), [q, seats])

  return (
    <>
      <section className="head"><h1>Opponents</h1>
        <Link className="btn ghost" to="/identity">identity review</Link>
      </section>

      <section className="card">
        <div className="search">
          <input type="search" value={draft} autoFocus autoComplete="off"
            placeholder="name, or any way it was misread"
            onChange={(e) => setDraft(e.target.value)} />
          {draft && <button className="btn ghost" onClick={() => setDraft('')}>clear</button>}
        </div>
        <p className="note">Matches the resolved name and every raw read
        behind it.</p>
        <TableSize sizes={data?.table_sizes} value={data?.table_size || seats}
          onChange={setSeats} />
      </section>

      {error ? <Failed error={error} onRetry={reload} />
        : loading && !data ? <Loading what="Searching" />
          : !data.linked ? (
            <section className="card warn">
              <p>No resolved identities yet. Ingest a recording and the
              opponents in it appear here.</p>
            </section>
          ) : !data.players.length ? (
            <section className="card"><p className="dim">
              No opponent matches {q ? <code>{q}</code> : 'that'}.</p></section>
          ) : (
            <section className="card">
              <table className="grid">
                <thead><tr>
                  <th>opponent</th><th className="num">hands</th>
                  <th className="num">clean</th><th className="num">flagged</th>
                  <th className="num">sessions</th>
                  <th className="num">recordings</th>
                  <th className="num">scored</th>
                  {COLS.map((c) => <th key={c.key} className="num">{c.label}</th>)}
                </tr></thead>
                <tbody>
                  {data.players.map((p) => (
                    <tr key={p.player_id}>
                      <td>
                        <Link to={`/opponent/${p.player_id}`}>
                          {p.display_name || '(unnamed)'}</Link>
                        {!!p.is_hero && <Pill kind="hero">hero</Pill>}
                      </td>
                      <td className="num">{p.hands}</td>
                      <td className="num">{p.hands_ok}</td>
                      <td className={`num ${p.flagged ? 'err' : ''}`}>{p.flagged}</td>
                      <td className="num">{p.sessions}</td>
                      <td className="num">{p.videos}</td>
                      <td className="num">{p.dealt}</td>
                      {COLS.map((c) => {
                        const st = (p.stats || []).find((x) => x.key === c.key)
                        const v = value(st)
                        return (
                          <td key={c.key} className="num">
                            <span className={v.dim ? 'dim' : undefined}>{v.main}</span>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">Rates are over the scored hands: clean,
              dealt in, at {data.table_size}-max.</p>
            </section>
          )}
    </>
  )
}
