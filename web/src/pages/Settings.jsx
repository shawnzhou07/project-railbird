import { useState } from 'react'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { gb } from '../lib/format.js'
import { Failed, Loading } from '../components.jsx'

export default function Settings() {
  const { data, loading, error, reload } = useAsync(() => api.settings(), [])
  const [confirm, setConfirm] = useState('')
  const [done, setDone] = useState(null)
  const [failed, setFailed] = useState(null)
  const [busy, setBusy] = useState(false)

  if (loading && !data) return <Loading what="Loading settings" />
  if (error) return <Failed error={error} onRetry={reload} />

  async function reset(e) {
    e.preventDefault()
    if (!window.confirm(
      'Delete all sessions, hands and recordings? This cannot be undone.')) return
    setBusy(true); setFailed(null)
    try {
      const r = await api.reset(confirm)
      setDone(r.removed); setConfirm(''); reload()
    } catch (err) {
      setFailed(err)
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <section className="head"><h1>Settings</h1></section>

      {done && (
        <section className="card ok-box">
          <p>Deleted {done.uploads} recording(s), {done.artifacts} artifact(s),
          {' '}{done.crops} evidence crop(s) and the database. Back to a clean
          state.</p>
        </section>
      )}

      <section className="card">
        <h2>Data</h2>
        <table className="grid kv"><tbody>
          <tr><th>Location</th><td className="mono">{data.data_dir}</td></tr>
          <tr><th>Sessions</th><td>{data.sessions}</td></tr>
          <tr><th>Hands</th><td>{data.hands}</td></tr>
          <tr><th>Recordings kept</th>
            <td>{data.uploads} <span className="dim">{gb(data.upload_bytes)}</span></td></tr>
          <tr><th>Parse artifacts</th>
            <td>{data.artifacts} <span className="dim">JSONL</span></td></tr>
          <tr><th>Evidence crops</th>
            <td>{data.crops} <span className="dim">PNG</span></td></tr>
        </tbody></table>
        <p className="note">Recordings are kept so a session can be re-parsed
        as the CV improves — a hand that came back flagged today may read
        cleanly later, and that is only possible while the footage is still
        here.</p>
      </section>

      <section className="card danger">
        <h2>Reset</h2>
        <p>Deletes <strong>everything</strong>: the database, every parse
        artifact, every evidence crop, and all {data.uploads} stored
        recording(s) ({gb(data.upload_bytes)}).</p>
        <p className="note">This cannot be undone. The recordings go too — if
        you want to keep them, copy them out of{' '}
        <span className="mono">{data.data_dir}/uploads</span> first. Manual
        identity decisions and opponent notes are user data and normally
        survive a rebuild; a reset removes those as well.</p>
        <form className="reset-form" onSubmit={reset}>
          <input type="text" value={confirm} autoComplete="off"
            placeholder="type RESET" onChange={(e) => setConfirm(e.target.value)} />
          <button className="btn danger-btn" type="submit"
            disabled={busy || confirm.trim().toUpperCase() !== 'RESET'}>
            {busy ? 'Deleting…' : 'Delete everything'}</button>
        </form>
        {failed && <p className="err">{String(failed.message || failed)}</p>}
      </section>
    </>
  )
}
