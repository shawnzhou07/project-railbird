import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Failed, Loading, Pill } from '../components.jsx'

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

  const { data, loading, error, reload } = useAsync(() => api.opponents(q), [q])

  return (
    <>
      <section className="head"><h1>Opponents</h1></section>

      <section className="card">
        <div className="search">
          <input type="search" value={draft} autoFocus autoComplete="off"
            placeholder="name, or any way it was misread"
            onChange={(e) => setDraft(e.target.value)} />
          {draft && <button className="btn ghost" onClick={() => setDraft('')}>clear</button>}
        </div>
        <p className="note">Matches the resolved name <em>and</em> every raw
        read behind it, so an opponent is findable by the name they use even
        when a plate OCR'd as <code>Fish_S1ayer88</code>. Identities resolve
        across every recording, so one row is one person however many sessions
        they appear in.</p>
      </section>

      {error ? <Failed error={error} onRetry={reload} />
        : loading && !data ? <Loading what="Searching" />
          : !data.linked ? (
            <section className="card warn">
              <p>No resolved identities in the database. Either nothing has been
              ingested yet, or it was ingested with <em>link opponents</em>
              switched off — that skips resolution, so raw names are still
              recorded per hand but nothing is joined into a player.</p>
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
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">Sorted by hands faced, which is the order
              worth working through: resolving the few opponents who make up
              most of the volume is the whole job, and the long tail can stay
              unresolved without hurting anything.</p>
            </section>
          )}
    </>
  )
}
