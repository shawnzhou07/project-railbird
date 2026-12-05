import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Bar, Pill, SessionName } from '../components.jsx'

export default function Ingest() {
  const [fps, setFps] = useState('1')
  const [linkPlayers, setLinkPlayers] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const fileRef = useRef(null)
  const navigate = useNavigate()

  const { data, reload } = useAsync(() => api.sessions(), [])
  const running = (data?.sessions || []).filter(
    (s) => s.status === 'pending' || s.status === 'running')

  useEffect(() => {
    if (!running.length) return
    const t = setInterval(reload, 1000)
    return () => clearInterval(t)
  }, [running.length, reload])

  async function submit(e) {
    e.preventDefault()
    const file = fileRef.current?.files?.[0]
    if (!file) return
    setBusy(true); setError(null)
    try {
      const { video_id } = await api.upload(file, { fps: Number(fps), linkPlayers })
      navigate(`/session/${video_id}`)
    } catch (err) {
      setError(err); setBusy(false)
    }
  }

  return (
    <>
      <section className="head">
        <h1>Ingest a recording</h1>
        <Link className="btn ghost" to="/">← sessions</Link>
      </section>

      <section className="card">
        <form className="upload" onSubmit={submit}>
          <input type="file" ref={fileRef} required
            accept=".mov,.mp4,.m4v,.mkv,.avi" />
          <label>sampling
            <select value={fps} onChange={(e) => setFps(e.target.value)}>
              <option value="1">1 fps — hands (v1)</option>
              <option value="2">2 fps</option>
              <option value="4">4 fps — slower, finer</option>
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={linkPlayers}
              onChange={(e) => setLinkPlayers(e.target.checked)} />
            link opponents across tables and sessions
          </label>
          <button className="btn" type="submit" disabled={busy}>
            {busy ? 'Uploading…' : 'Ingest'}</button>
        </form>
        {error && <p className="err">{String(error.message || error)}</p>}
        <p className="note">At 1 fps the turn order cannot be recovered —
        13–27% of turns last under a second — so hands carry seats, stacks,
        board, pot and button, and the action list stays empty rather than
        being guessed.</p>
        <p className="note">Higher rates do not recover flagged hands: over the
        same 300s, flagged counts were 8, 8 and 9 at 1, 2 and 4 fps. They cost
        proportionally more time (0.57× realtime at 1 fps, 2.1× at 4) and
        currently split some hands in two.</p>
        <p className="note">The recording is kept on disk so a session can be
        re-parsed as the CV improves. Delete them under{' '}
        <Link to="/settings">settings</Link>.</p>
      </section>

      <section className="card">
        <h2>In progress</h2>
        {!running.length ? <p className="empty">Nothing ingesting right now.</p>
          : running.map((s) => (
            <div className="job" key={s.video_id}>
              <div>
                <Link to={`/session/${s.video_id}`}><SessionName session={s} /></Link>{' '}
                <Pill kind="running">{s.status}</Pill>
              </div>
              <Bar value={s.progress} />
            </div>
          ))}
        <p className="note">Parsing continues if you navigate away; it is a
        background job writing progress to the session row.</p>
      </section>
    </>
  )
}
