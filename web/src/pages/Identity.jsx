import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Failed, Loading } from '../components.jsx'

// Correcting the one part of railbird that has no ground truth.
//
// A verdict is stored against two NAMES, never against a player id: an id is
// derived from the cluster it came out of, so the next resolution mints a new
// one and a verdict keyed on it would expire exactly when it mattered. It is
// also the only row in this database a rebuild does not erase.
//
// Nothing here changes a player straight away. Clustering is corpus-wide, so
// one verdict can move hands in every recording, and the only honest way to
// show the result is to re-resolve and replay -- which is the rebuild button
// at the foot of the page.
export default function Identity() {
  const { data, loading, error, reload } = useAsync(() => api.identity(), [])
  const [busy, setBusy] = useState(null)
  const [failed, setFailed] = useState(null)

  async function decide(nameA, nameB, same) {
    setBusy(`${nameA}|${nameB}`); setFailed(null)
    try {
      await api.identityRecord(nameA, nameB, same)
      reload()
    } catch (err) { setFailed(err) } finally { setBusy(null) }
  }

  async function forget(nameA, nameB) {
    setBusy(`${nameA}|${nameB}`); setFailed(null)
    try {
      await api.identityForget(nameA, nameB)
      reload()
    } catch (err) { setFailed(err) } finally { setBusy(null) }
  }

  if (loading && !data) return <Loading what="Loading identities" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { decisions, suspects, candidates, names } = data

  return (
    <>
      <section className="head"><h1>Identity review</h1></section>

      {failed && <Failed error={failed} />}

      <section className="card">
        <h2>Split apart <span className="dim">({suspects.length})</span></h2>
        {!suspects.length ? (
          <p className="dim">No player holds two seats in one table session.</p>
        ) : (
          <>
            <table className="grid">
              <thead><tr>
                <th>player</th><th>table</th><th className="num">seats</th>
                <th className="num">hands</th><th>read as</th>
              </tr></thead>
              <tbody>
                {suspects.map((s) => (
                  <tr key={`${s.player_id}-${s.table_session_id}`}>
                    <td><Link to={`/opponent/${s.player_id}`}>
                      {s.display_name || '(unnamed)'}</Link></td>
                    <td>{s.table_name}</td>
                    <td className="num err">{s.seats}</td>
                    <td className="num">{s.hands}</td>
                    <td><Pairs names={s.names.map((n) => n.name)}
                      busy={busy} onSplit={(a, b) => decide(a, b, false)} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="note">A seat is held for the length of a session, so
            one player in two of them is a bad merge or a renumbered ring.</p>
          </>
        )}
      </section>

      <section className="card">
        <h2>Possibly one player <span className="dim">({candidates.length})</span></h2>
        {!candidates.length ? (
          <p className="dim">No two names came close enough to ask about.</p>
        ) : (
          <>
            <table className="grid">
              <thead><tr>
                <th>read as</th><th>and as</th><th className="num">hands</th>
                <th className="num">alike</th><th />
              </tr></thead>
              <tbody>
                {candidates.map((c) => (
                  <tr key={`${c.a.player_id}-${c.b.player_id}`}>
                    <td><Link className="mono" to={`/opponent/${c.a.player_id}`}>
                      {c.a.display_name}</Link>{' '}
                      <span className="dim">{c.a.hands}</span></td>
                    <td><Link className="mono" to={`/opponent/${c.b.player_id}`}>
                      {c.b.display_name}</Link>{' '}
                      <span className="dim">{c.b.hands}</span></td>
                    <td className="num">{c.hands}</td>
                    <td className="num">{Math.round(100 * c.similarity)}%</td>
                    <td className="num">
                      <button type="button" className="chip"
                        disabled={busy != null}
                        onClick={() => decide(c.a.display_name,
                                              c.b.display_name, true)}>
                        one player</button>{' '}
                      <button type="button" className="chip"
                        disabled={busy != null}
                        onClick={() => decide(c.a.display_name,
                                              c.b.display_name, false)}>
                        two</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="note">Names the clustering refused to join, closest
            first by hands faced.</p>
          </>
        )}
      </section>

      <Recorded decisions={decisions} busy={busy} onForget={forget} />
      <ByHand names={names} busy={busy} onDecide={decide} />
      <Apply />
    </>
  )
}

// The names behind one suspect cluster, each pair offered for separating.
// Two names and one button is the common case; more than a handful is a
// cluster that wants looking at rather than clicking at.
function Pairs({ names, busy, onSplit }) {
  const [a, setA] = useState(names[0] || '')
  const [b, setB] = useState(names[1] || names[0] || '')
  if (names.length < 2) {
    // One name at two seats is a renumbered seat ring, not a merge of two
    // reads, so no verdict can separate it.
    return (
      <span className="dim mono" title="Only one name was read in this
        session, so no verdict separates these seats. The seat ring was
        renumbered; a re-parse is what fixes it.">{names[0] || '—'} ·
        one name</span>
    )
  }
  return (
    <div className="pairs">
      <select value={a} onChange={(e) => setA(e.target.value)}>
        {names.map((n) => <option key={n} value={n}>{n}</option>)}
      </select>
      <select value={b} onChange={(e) => setB(e.target.value)}>
        {names.map((n) => <option key={n} value={n}>{n}</option>)}
      </select>
      <button type="button" className="chip" disabled={busy != null || a === b}
        onClick={() => onSplit(a, b)}>not the same</button>
    </div>
  )
}

function Recorded({ decisions, busy, onForget }) {
  return (
    <section className="card">
      <h2>Decided <span className="dim">({decisions.length})</span></h2>
      {!decisions.length ? <p className="dim">Nothing decided yet.</p> : (
        <>
          <table className="grid">
            <thead><tr>
              <th>name</th><th>name</th><th>verdict</th><th>when</th><th />
            </tr></thead>
            <tbody>
              {decisions.map((d) => (
                <tr key={`${d.name_a}|${d.name_b}`}>
                  <td className="mono">{d.name_a}</td>
                  <td className="mono">{d.name_b}</td>
                  <td>{d.same ? 'one player' : 'two players'}</td>
                  <td className="dim">{d.decided_at}</td>
                  <td className="num">
                    <button type="button" className="chip" disabled={busy != null}
                      onClick={() => onForget(d.name_a, d.name_b)}>undo</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">These survive a rebuild and a re-parse. Undo puts
          the pair back under the clustering.</p>
        </>
      )}
    </section>
  )
}

// Any two names, for the cases neither list found: a rename, or a read the
// clustering put nowhere near its neighbour.
function ByHand({ names, busy, onDecide }) {
  const [a, setA] = useState('')
  const [b, setB] = useState('')
  return (
    <section className="card">
      <h2>Any two names</h2>
      <div className="pairs">
        <input list="alias-names" value={a} autoComplete="off"
          placeholder="name as read" onChange={(e) => setA(e.target.value)} />
        <input list="alias-names" value={b} autoComplete="off"
          placeholder="and as read" onChange={(e) => setB(e.target.value)} />
        <datalist id="alias-names">
          {names.map((n) => <option key={n} value={n} />)}
        </datalist>
        <button type="button" className="btn"
          disabled={busy != null || !a.trim() || a.trim() === b.trim()}
          onClick={() => onDecide(a.trim(), b.trim(), true)}>one player</button>
        <button type="button" className="btn ghost"
          disabled={busy != null || !a.trim() || a.trim() === b.trim()}
          onClick={() => onDecide(a.trim(), b.trim(), false)}>two players</button>
      </div>
      <p className="note">Use the name as it was read, not the name on the
      profile, when the two differ.</p>
    </section>
  )
}

// A verdict changes nothing until the corpus is resolved again. Same call as
// the Settings page: replay the stored notes, no video read.
function Apply() {
  const [state, setState] = useState(null)
  const [failed, setFailed] = useState(null)
  const running = state?.state === 'running'

  useEffect(() => {
    if (!running) return
    const t = setInterval(async () => {
      try { setState(await api.rebuildStatus()) } catch (err) { setFailed(err) }
    }, 1000)
    return () => clearInterval(t)
  }, [running])

  async function start() {
    setFailed(null)
    try { setState(await api.rebuild()) } catch (err) { setFailed(err) }
  }

  return (
    <section className="card">
      <h2>Apply</h2>
      <button type="button" className="btn" disabled={running}
        onClick={start}>{running ? 'Rebuilding…' : 'Rebuild'}</button>
      <p className="note">A verdict takes effect when the corpus is resolved
      again. Seconds a recording; no video is read.</p>
      {failed && <Failed error={failed} />}
      {running && <p className="note">{state.phase}{state.total
        ? ` — ${state.done} of ${state.total} recording(s)` : ''}</p>}
      {state?.state === 'done' && state.hands != null && (
        <p className="ok-t">{state.hands} hand(s) in the database.</p>)}
      {state?.state === 'failed' && <pre className="err">{state.error}</pre>}
    </section>
  )
}
