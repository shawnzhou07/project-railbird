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
  // already and left stale numbers behind in the copy.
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
        each recording is parsed where it already sits. In Finder, right-click
        the folder, hold Option and choose “Copy as Pathname”. From a terminal
        this is <code>railbird ingest /path/to/folder</code>. An interrupted
        parse resumes from the frames it already read.</p>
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
        <p className="note">Uploading copies every file into the data
        directory first, so a whole sitting is usually too large for one
        request. Prefer the box above. Sampling is fixed at{' '}
        {fps ? `${fps} fps` : 'one rate'} and runs at about 0.34x realtime.</p>
        <p className="note">Opponents are linked across tables and recordings.
        Recordings are kept on disk so a session can be re-parsed later; delete
        them under <Link to="/settings">settings</Link>.</p>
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
        <p className="note">Parsing continues if you navigate away.</p>
      </section>
    </>
  )
}
