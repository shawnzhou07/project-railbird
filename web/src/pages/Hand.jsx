import { Link, useParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { Failed, Loading, Pill } from '../components.jsx'

export default function Hand() {
  const { id } = useParams()
  const { data, loading, error, reload } = useAsync(() => api.hand(id), [id])
  if (loading && !data) return <Loading what="Loading hand" />
  if (error) return <Failed error={error} onRetry={reload} />

  return (
    <>
      <nav className="crumb">
        <Link to={`/session/${data.video_id}`}>← hands</Link></nav>

      <section className="card">
        <h1>Hand <span className="mono">{data.hand_id.slice(0, 12)}</span>
          <Pill kind={`v-${data.validity}`}>{data.validity}</Pill></h1>
        <p className="note">Rendered from the JSONL artifact by
        <code> render.py</code> — the same text the CLI prints, and the same
        serialization v3 will read. Unknown fields print as <code>?</code>
        rather than a guess.</p>
        <pre className="hand">{data.text}</pre>
      </section>

      {!!data.evidence.length && (
        <section className="card">
          <h2>Evidence <span className="dim">({data.evidence.length} crops)</span></h2>
          <p className="note">The actual pixels each low-confidence field was
          read from, kept because source videos may be discarded — once one is
          gone, a frame number stops being checkable and this is the only
          surviving answer to <em>why did it read that?</em></p>
          <p className="note">Each crop is the ONE frame the field was flagged
          on. The value beside it is what the hand ended up recording, which is
          a vote across every frame — so a crop disagreeing with it is expected,
          and is the point: it shows what the vote was up against.</p>
          <div className="ev-grid">
            {data.evidence.map((e, i) => (
              <figure className="ev" key={i}>
                <img src={`/evidence/${e.path}`} loading="lazy"
                  alt={`${e.field} crop, ${e.region}, frame ${e.frame}`} />
                <figcaption>
                  <span className="mono">{e.region}</span> · {e.field} ·{' '}
                  <span className="dim">flagged on f{e.frame}</span><br />
                  hand records <span className="mono">{e.read ?? '—'}</span>{' '}
                  {e.confidence != null && (
                    <span className="dim">conf {e.confidence.toFixed(2)}</span>)}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}
    </>
  )
}
