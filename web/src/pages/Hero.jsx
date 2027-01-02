import { useState } from 'react'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { sessionLabel } from '../lib/format.js'
import { Battery, Failed, Loading, Stat, TableSize } from '../components.jsx'

// The user's own statistics, keyed on the hero's SEAT rather than on a
// resolved identity (railbird/db/hero.py).
//
// Why this page exists when the opponent page renders the same battery: the
// opponent page needs a player_id, which only exists once identity resolution
// has clustered a name plate — so the user's own numbers used to live behind
// the optional half of the system, went dark with `--no-link`, and moved to a
// different URL every time ingesting a new recording re-resolved the corpus
// and minted new ids. The hero's seat is detected by the colour GG draws its
// own name in, so none of that applies here.
export default function Hero() {
  const [tab, setTab] = useState('tools')
  const [video, setVideo] = useState('')
  const [seats, setSeats] = useState(9)
  const { data, loading, error, reload } = useAsync(
    () => api.hero(video, seats), [video, seats])
  if (loading && !data) return <Loading what="Loading your statistics" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { stats, sessions } = data

  return (
    <>
      <section className="card">
        <h1>My statistics
          <span className="pill">{stats.table_size_label}</span>
        </h1>

        {sessions.length > 1 && (
          <div className="filters">
            <button type="button" className={`chip ${video ? '' : 'on'}`}
              onClick={() => setVideo('')}>whole corpus</button>
            {sessions.map((v) => (
              <button key={v.video_id} type="button"
                className={`chip ${video === v.video_id ? 'on' : ''}`}
                onClick={() => setVideo(v.video_id)}>{sessionLabel(v)}</button>
            ))}
          </div>
        )}

        <div className="stats">
          <Stat value={stats.hands.ok} label="clean hands" />
          <Stat value={stats.hands.hero_located} label="my seat found" />
          <Stat value={stats.dealt} label={`dealt in, ${stats.table_size_label}`} />
          <Stat value={stats.hands.sessions} label="table sessions" />
          <Stat value={stats.excluded.flagged} label="flagged"
            bad={stats.excluded.flagged > 0} />
        </div>
      </section>

      <section className="card">
        <h2>Statistics
          <span className="dim"> ({stats.dealt} hand{stats.dealt === 1 ? '' : 's'})</span>
        </h2>

        <TableSize sizes={stats.table_sizes} value={stats.table_size}
          onChange={setSeats} />

        {!stats.dealt ? (
          <p className="dim">No clean {stats.table_size_label} hands with your
          seat found{stats.excluded.other_table_size
            ? `, though ${stats.excluded.other_table_size} were at other table sizes`
            : ''}.</p>
        ) : <Battery stats={stats} tab={tab} onTab={setTab} subject="me"
            source={{ videoId: video, maxSeats: seats }} />}

        {/* In a disclosure: read once. Not dropped -- a rate quoted
            without its exclusions is biased where occlusion clusters. */}
        <details className="prov">
          <summary>What is excluded</summary>
          <p className="note"><strong>Where my seat was not found.</strong>{' '}
            {stats.missing_note}</p>
          <p className="note"><strong>Excluded:</strong>{' '}
            {stats.excluded.flagged} flagged hand(s),{' '}
            {stats.excluded.no_hero} clean hand(s) whose hero seat was never
            established, and {stats.excluded.other_table_size} at a table size
            other than {stats.table_size_label}.</p>
          <p className="note">{stats.subject_note}</p>
        </details>
      </section>
    </>
  )
}
