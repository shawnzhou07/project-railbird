import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Bar, Pill, SessionName } from '../components.jsx'

export default function Ingest() {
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
      const { video_id } = await api.upload(file)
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
          <button className="btn" type="submit" disabled={busy}>
            {busy ? 'Uploading…' : 'Ingest'}</button>
        </form>
        {error && <p className="err">{String(error.message || error)}</p>}
        <p className="note">Sampling is fixed at 2 fps and there is nothing to
        choose. It costs about 12 minutes per hour of footage, and it was
        measured against 1, 4, 8 and 16 fps over the same span of three
        recordings: 2 fps sees 73% of every action the five rates found between
        them, against 62% at 1 fps and 76% at 4, and it is the rate at which
        hands spanning one or two frames stop appearing.</p>
        <p className="note">No rate sees everything — the best of the five saw
        86% of their combined total, and 16 fps missed a tenth of what 8 fps
        caught. Preflop is worse and does not improve with the rate at all:
        roughly half the players dealt into a hand are never witnessed acting,
        and about nine in ten blind posts are never read, equally at 1 fps and
        at 8. Treat the action list as a lower bound.</p>
        <p className="note">Opponents are always linked across tables and
        across recordings, so the same player is one identity wherever they
        turn up.</p>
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
