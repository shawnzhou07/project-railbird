import { useState } from 'react'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { sessionName } from '../lib/format.js'
import { Failed, Loading, Stat, StatCell } from '../components.jsx'

// Pot shape: the only statistics in this project that are about the HAND
// rather than about a player. Nothing here is keyed on a player_id, so this
// page is the one that still works with identity resolution switched off --
// and because it needs no name resolved, it covers far more hands than the
// opponent battery does.
//
// Every figure carries the count behind it, and the hands that could not be
// shaped are listed by the gate that refused them rather than left out, for
// the reason CLAUDE.md gives: a missing hand and an unreadable hand look
// identical once they are gone, and they mean different things.

function bb(v) {
  return v === null || v === undefined ? '—' : `${v.toFixed(1)}`
}

export default function Shape() {
  const [video, setVideo] = useState('')
  const { data, loading, error, reload } = useAsync(() => api.shape(video), [video])
  if (loading && !data) return <Loading what="Loading pot shape" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { shape: s, sessions } = data

  return (
    <>
      <section className="card">
        <h1>Pot shape</h1>
        <p className="note">What kind of pots these were, how big they got and
        how often a flop came down. None of it names a player or attributes a
        raise to anybody, which is why it covers more hands than the opponent
        statistics do — and why it is the one page here that does not go dark
        with identity resolution off.</p>

        {sessions.length > 1 && (
          <div className="filters">
            <button type="button" className={`chip ${video ? '' : 'on'}`}
              onClick={() => setVideo('')}>whole corpus</button>
            {sessions.map((v) => (
              <button key={v.video_id} type="button"
                className={`chip ${video === v.video_id ? 'on' : ''}`}
                onClick={() => setVideo(v.video_id)}>{sessionName(v)}</button>
            ))}
          </div>
        )}

        <div className="stats">
          <Stat value={s.hands.ok} label="clean hands" />
          <Stat value={s.hands.shaped} label="with a readable shape" />
          <Stat value={s.pace.hands_per_table_hour ?? '—'} label="hands per table-hour" />
          <Stat value={s.players.flop.mean ?? '—'} label="players on the flop" />
        </div>
      </section>

      <section className="card">
        <h2>Preflop shape</h2>
        <table className="grid"><thead><tr>
          <th>shape</th><th>share</th>
        </tr></thead><tbody>
          {s.shapes.stats.map((st) => (
            <tr key={st.key}>
              <th>{st.label}</th>
              <td><StatCell stat={{ ...st, kind: 'rate', unobserved: 0 }} /></td>
            </tr>
          ))}
        </tbody></table>
        <p className="note">{s.shapes.note}</p>

        {/* The gates, by what each one cost. This is the number that says
            whether the shares above are a sample of the session or a sample
            of the hands that happened to reconcile. */}
        {!!s.hands.unshaped.length && (
          <table className="grid kv"><tbody>
            {s.hands.unshaped.map((u) => (
              <tr key={u.reason}>
                <th>{u.n} hand{u.n === 1 ? '' : 's'} with no shape</th>
                <td className="dim">{u.reason}</td>
              </tr>
            ))}
          </tbody></table>
        )}
      </section>

      <section className="card">
        <h2>Streets reached</h2>
        <table className="grid"><thead><tr>
          <th>stat</th><th>rate</th>
        </tr></thead><tbody>
          {s.streets.stats.map((st) => (
            <tr key={st.key}>
              <th>{st.label}</th>
              <td><StatCell stat={{ ...st, kind: 'rate', unobserved: 0 }} /></td>
            </tr>
          ))}
        </tbody></table>
        <p className="note">{s.streets.note}</p>
      </section>

      <section className="card">
        <h2>Pot size <span className="dim">big blinds</span></h2>
        <table className="grid"><thead><tr>
          <th>hands</th><th>median</th><th>25th</th><th>75th</th>
          <th>mean</th><th>n</th>
        </tr></thead><tbody>
          {[s.pot.overall, ...s.pot.by_shape].map((p) => (
            <tr key={p.key}>
              <th>{p.label}</th>
              <td className={p.readable ? 'strong' : 'dim'}>{bb(p.median)}</td>
              <td className="dim">{bb(p.p25)}</td>
              <td className="dim">{bb(p.p75)}</td>
              <td className="dim">{bb(p.mean)}</td>
              <td className="dim">{p.n}{p.unread ? ` (+${p.unread} unread)` : ''}</td>
            </tr>
          ))}
        </tbody></table>
        <p className="note">{s.pot.note}</p>
      </section>

      <section className="card">
        <h2>Table and pace</h2>
        <table className="grid kv"><tbody>
          <tr><th>{s.players.dealt.label}</th>
            <td>{s.players.dealt.mean ?? '—'}{' '}
              <span className="dim">over {s.players.dealt.n} hands</span></td></tr>
          <tr><th>{s.players.flop.label}</th>
            <td>{s.players.flop.mean ?? '—'}{' '}
              <span className="dim">over {s.players.flop.n} flops
                {s.players.flop.unread ? `, ${s.players.flop.unread} with an unjudged plate` : ''}
              </span></td></tr>
          <tr><th>Hands per table-hour</th>
            <td>{s.pace.hands_per_table_hour ?? '—'}{' '}
              <span className="dim">{s.pace.hands} hands over{' '}
                {s.pace.table_hours ?? '—'} table-hours in{' '}
                {s.pace.table_sessions} table session(s)</span></td></tr>
        </tbody></table>
        <p className="note">{s.players.note} {s.pace.note}</p>
      </section>

      <section className="card">
        <h2>Not computed</h2>
        <table className="grid kv"><tbody>
          {s.blocked.map((b) => (
            <tr key={b.label}><th>{b.label}</th>
              <td className="dim">{b.reason}</td></tr>
          ))}
        </tbody></table>
      </section>
    </>
  )
}
