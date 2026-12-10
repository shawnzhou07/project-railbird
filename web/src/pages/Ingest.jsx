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
  // The rate is served, not written in below, because it has moved once
  // already and left stale numbers behind in this very paragraph.
  const { data: settings } = useAsync(() => api.settings(), [])
  const fps = settings?.ingest_fps
  const running = (data?.sessions || []).filter(
    (s) => s.status === 'pending' || s.status === 'running')

  useEffect(() => {
    if (!running.length) return
    const t = setInterval(reload, 1000)
    return () => clearInterval(t)
  }, [running.length, reload])

  const [rejected, setRejected] = useState([])
  const [path, setPath] = useState('')
  const [pathBusy, setPathBusy] = useState(false)
  const [pathError, setPathError] = useState(null)
  const [queued, setQueued] = useState(null)

  // Ingest where the files already sit. This is the path that works for a
  // whole sitting: an upload copies every gigabyte into the data directory
  // before the first frame is read, and 23 recordings chosen at once failed
  // in the HTTP layer before a byte reached the server's own error handling.
  async function submitPath(e) {
    e.preventDefault()
    if (!path.trim()) return
    setPathBusy(true); setPathError(null); setQueued(null)
    try {
      const res = await api.ingestPath(path.trim())
      setQueued(res)
      setPath('')
      reload()
    } catch (err) {
      setPathError(err)
    } finally {
      setPathBusy(false)
    }
  }

  async function submit(e) {
    e.preventDefault()
    const files = Array.from(fileRef.current?.files || [])
    if (!files.length) return
    setBusy(true); setError(null); setRejected([])
    try {
      const res = await api.upload(files)
      setRejected(res.rejected || [])
      // One recording goes straight to its own page, as it always has. A
      // batch does not -- there is no single session to show, and the queue
      // below is the thing worth watching.
      if ((res.videos || []).length === 1 && !(res.rejected || []).length) {
        navigate(`/session/${res.videos[0].video_id}`)
        return
      }
      fileRef.current.value = ''
      setBusy(false)
      reload()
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
        <h2>Already on this machine</h2>
        <form className="upload" onSubmit={submitPath}>
          <input type="text" value={path} required
            onChange={(e) => setPath(e.target.value)}
            placeholder="/Users/you/Movies/2026-12-09" size={44} />
          <button className="btn" type="submit" disabled={pathBusy}>
            {pathBusy ? 'Queueing…' : 'Ingest in place'}</button>
        </form>
        {pathError && <p className="err">{String(pathError.message || pathError)}</p>}
        {queued && (
          <p className="note">Queued {queued.videos.length} recording
          {queued.videos.length === 1 ? '' : 's'}: {queued.videos
            .map((v) => v.filename).join(', ')}.</p>)}
        {queued?.rejected?.map((r) => (
          <p className="err" key={r.filename}>{r.filename}: {r.error}</p>))}
        <p className="note">A file, or a folder of them. Nothing is copied:
        each recording is registered at the path it already occupies and
        parsed there, so a sitting of multi-gigabyte files costs nothing to
        ingest beyond the parse itself. In Finder, right-click the folder,
        hold Option and choose “Copy as Pathname”. The same thing from a
        terminal is <code>railbird ingest /path/to/folder</code>.</p>
        <p className="note">A parse that dies picks up from the frames it
        already read, so an interrupted recording costs the remainder rather
        than the whole thing.</p>
      </section>

      <section className="card">
        <h2>Upload</h2>
        <form className="upload" onSubmit={submit}>
          <input type="file" ref={fileRef} required multiple
            accept=".mov,.mp4,.m4v,.mkv,.avi" />
          <button className="btn" type="submit" disabled={busy}>
            {busy ? 'Uploading…' : 'Ingest'}</button>
        </form>
        {error && <p className="err">{String(error.message || error)}</p>}
        {rejected.map((r) => (
          <p className="err" key={r.filename}>{r.filename}: {r.error}</p>
        ))}
        <p className="note">Pick as many recordings as you like — a sitting is
        usually several files. They upload together and parse one after
        another; a file that cannot be read reports itself and the rest still
        go.</p>
        <p className="note">Uploading copies every file into the data
        directory before the first frame is read, so a whole sitting is often
        too large for one request. If the recordings are already on this
        machine, ingest them where they are instead — the box above.</p>
        <p className="note">Sampling is fixed at {fps ? `${fps} fps` : 'one rate'} and
        there is nothing to choose. It runs at about 0.34x realtime —
        roughly three hours per hour of footage, deliberately slow. The rate was 2 fps, which costs 12, and it
        was raised after measuring two recordings at 2, 4 and 8: finding more
        actions was never the reason, and 8 fps finds only 7% more of them. It
        is that at 8 fps each action lands in a frame of its own, so the order
        of play within a street stops being ambiguous — 32 ambiguous actions at
        2 fps, none at 8 — and hands stop being cut in the wrong places, which
        is what let positions be assigned at all.</p>
        <p className="note">No rate sees everything, and preflop does not
        improve with the rate: roughly half the players dealt into a hand are
        still never witnessed acting at 8 fps, and most blind posts are never
        read. Those are limits of the detectors, not of the sampling. Treat the
        action list as a lower bound — where money can be read off the stacks
        instead, hands say so.</p>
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
