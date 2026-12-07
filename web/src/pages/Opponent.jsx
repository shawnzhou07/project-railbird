import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { hms, pct, stake } from '../lib/format.js'
import { Failed, Loading, Pill, PosCell, Stat, StatCell } from '../components.jsx'

// Blocked stats collapse to one row per reason: they are blocked in groups,
// because each reason is one thing the parser cannot see.
function byReason(blocked) {
  const groups = new Map()
  for (const b of blocked) {
    if (!groups.has(b.reason)) groups.set(b.reason, [])
    groups.get(b.reason).push(b.label)
  }
  return [...groups]
}

export default function Opponent() {
  const { id } = useParams()
  const [tab, setTab] = useState('preflop')
  const { data, loading, error, reload } = useAsync(() => api.opponent(id), [id])
  if (loading && !data) return <Loading what="Loading opponent" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { player: p, stats, sessions, hands } = data

  return (
    <>
      <nav className="crumb"><Link to="/opponents">← opponents</Link></nav>

      <section className="card">
        <h1>{p.display_name || '(unnamed)'}
          {!!p.is_hero && <Pill kind="hero">hero</Pill>}</h1>
        <div className="stats">
          <Stat value={p.hands} label="hands faced" />
          <Stat value={p.sessions} label="table sessions" />
          <Stat value={p.videos} label="recordings" />
          <Stat value={p.hands_ok} label="clean" />
          <Stat value={p.flagged} label="flagged" bad={p.flagged > 0} />
        </div>
      </section>

      <section className="card">
        <h2>What the records witness</h2>
        <table className="grid kv"><tbody>
          <tr><th>Dealt in</th>
            <td>{p.dealt_in} <span className="dim">of {p.hands_ok} clean hands</span></td></tr>
          <tr><th>Still holding cards at the end</th>
            {/* The denominator excludes seat-hands whose plate was never
                judged. That is not the same as folded, and defaulting it to
                "still in" is what used to inflate this. */}
            <td>{p.dealt_in - p.still_unknown > 0
              ? <>{pct(100 * p.still_in / (p.dealt_in - p.still_unknown))}{' '}
                <span className="dim">{p.still_in} / {p.dealt_in - p.still_unknown} judged
                  {p.still_unknown ? `, ${p.still_unknown} plate never read` : ''}</span></>
              : <span className="dim">—</span>}</td></tr>
          <tr><th>Stack</th>
            <td>{p.stack.n
              ? <>{p.stack.mean.toFixed(1)} BB mean{' '}
                <span className="dim">{Math.round(p.stack.lo)}–{Math.round(p.stack.hi)} BB
                  over {p.stack.n} reads</span></>
              : <span className="dim">no stack read</span>}</td></tr>
          <tr><th>Hole cards seen</th>
            <td>{p.cards_seen} <span className="dim">cards are only visible for
              hero, or at showdown</span></td></tr>
          <tr><th>Stakes</th>
            <td>{p.stakes.map((s, i) => (
              <Pill key={i}>{s.pool} {stake(s)} · {s.hands}</Pill>))}</td></tr>
          {!!p.dealt_unknown && (
            <tr><th>Excluded as unknowable</th>
              <td>{p.dealt_unknown} <span className="dim">clean hands whose deal
                was never observed, so "dealt in" cannot be told from "folded
                before the first frame"</span></td></tr>
          )}
        </tbody></table>
        <p className="note">Rates are over <strong>clean hands only</strong>,
        and the denominator is printed beside each one. {p.flagged} flagged
        hand(s) are excluded and counted rather than dropped: occlusion clusters
        by table and seat, so a rate quoted without its exclusions is biased
        exactly where it matters.</p>
      </section>

      <section className="card">
        <h2>Statistics
          <span className="pill">{stats.table_size_label}</span>
          <span className="dim"> ({stats.dealt} hand{stats.dealt === 1 ? '' : 's'})</span>
        </h2>

        {/* The table size is part of the stat, not a footnote: position is
            relative to the blinds and the number of players still to act
            behind you is what VPIP and PFR are a judgement about, so the same
            number means different things at 6-max and 9-max. */}
        {stats.table_sizes.length > 1 && (
          <p className="note"><strong>Table sizes seen:</strong>{' '}
            {stats.table_sizes.map((t) => (
              `${t.max_seats ? `${t.max_seats}-max` : 'size unknown'}: ${t.dealt}`
            )).join(' · ')}. Only {stats.table_size_label} is shown.</p>
        )}

        {!stats.dealt ? (
          <p className="dim">No clean {stats.table_size_label} hands with this
          player dealt in{stats.excluded.other_table_size
            ? `, though ${stats.excluded.other_table_size} were dealt at other table sizes`
            : ''}.</p>
        ) : (
          <>
            <div className="filters">
              {stats.tabs.map((t) => (
                <button key={t.key} type="button"
                  className={`chip ${t.key === tab ? 'on' : ''}`}
                  onClick={() => setTab(t.key)}>{t.label}</button>
              ))}
            </div>

            {stats.tabs.filter((t) => t.key === tab).map((t) => (
              <div key={t.key}>
                <table className="grid"><thead><tr>
                  <th>stat</th>
                  {/* PT4's format: the rate without a percent sign, then the
                      counts behind it. See StatCell. */}
                  <th className="num">value (k/n)</th>
                </tr></thead><tbody>
                  {t.stats.map((s) => (
                    <tr key={s.key}>
                      <td><strong>{s.label}</strong>
                        <div className="sub-line dim">{s.note}</div></td>
                      <td className="num"><StatCell stat={s} /></td>
                    </tr>
                  ))}
                </tbody></table>

                {!!t.note && <p className="note">{t.note}</p>}

                {/* Listed, not hidden, and never as a zero. A zero would read
                    as "this player never 3-bets" rather than "nobody
                    watched", and the shape of what is missing is the most
                    useful thing this page can say about itself. */}
                <h3 className="blocked-h">Not computed{' '}
                  <span className="dim">({t.blocked.length})</span></h3>
                {/* Grouped by reason, not listed one per row. A dozen stats
                    blocked on the same missing thing is one fact about the
                    parser, and repeating the sentence twelve times buried
                    the numbers above it. */}
                <table className="grid"><tbody>
                  {byReason(t.blocked).map(([reason, labels]) => (
                    <tr key={reason}>
                      <td className="dim">{labels.join(', ')}</td>
                      <td className="dim">{reason}</td>
                    </tr>
                  ))}
                </tbody></table>
              </div>
            ))}
          </>
        )}

        <p className="note"><strong>Never a bare percentage.</strong> The
        counts beside each value are the sample it came from — left is the
        rate, right is <code>made / opportunities</code>. A value greys out
        below the hands it would need for even a ±{Math.round(100 * stats.half_width)} point
        95% interval at that stat&apos;s typical rate, which is a floor on
        absurdity rather than on usefulness.</p>

        <p className="note"><strong>PFR is a lower bound.</strong> {stats.caveat}</p>

        {/* Positions are COLUMNS and stats are rows, not the other way
            round: the comparison a positional table exists for is one stat
            read across the ring, and the stat labels are far too long to be
            column headers. Order is the order of action, under the gun
            first, so the row reads the way the hand is played. */}
        {!!stats.positions.buckets.length && (
          <>
            <h3>By position</h3>
            <table className="grid pos"><thead><tr>
              <th>stat</th>
              {stats.positions.buckets.map((b) => (
                <th key={b.position} className="num">{b.label}
                  <div className="sub-line dim">{b.dealt}</div></th>
              ))}
            </tr></thead><tbody>
              {stats.positions.stats.map((s, i) => (
                <tr key={s.key}>
                  <td><strong>{s.label}</strong></td>
                  {stats.positions.buckets.map((b) => (
                    <td key={b.position} className="num">
                      <PosCell stat={b.stats[i]} /></td>
                  ))}
                </tr>
              ))}
            </tbody></table>
          </>
        )}

        <p className="note"><strong>Position.</strong> {stats.position_note}
          {!!stats.positions.unpositioned && (
            <> {stats.positions.unpositioned} seat-hand(s) carry no position
            and are absent from the split above.</>
          )}</p>

        <p className="note">{stats.size_note}</p>

        {(!!stats.excluded.flagged || !!stats.excluded.not_dealt
          || !!stats.excluded.other_table_size) && (
          <p className="note"><strong>Excluded:</strong>{' '}
            {stats.excluded.flagged} flagged hand(s),{' '}
            {stats.excluded.not_dealt} where this seat was not dealt in or the
            deal was never observed, and{' '}
            {stats.excluded.other_table_size} at a table size other than{' '}
            {stats.table_size_label}. Counted, never dropped — occlusion clusters
            by table and seat, so unstated exclusions bias exactly the figures
            these are for.</p>
        )}
      </section>

      <section className="card">
        <h2>Most recent sessions <span className="dim">({sessions.length})</span></h2>
        {!sessions.length ? <p className="dim">None.</p> : (
          <table className="grid">
            <thead><tr>
              <th>table</th><th>stakes</th><th className="num">hands</th>
              <th className="num">clean</th><th className="num">seat</th>
              <th className="num">mean stack</th><th>when</th>
            </tr></thead>
            <tbody>
              {sessions.map((s) => (
                <tr key={s.table_session_id}>
                  <td><Link to={`/session/${s.video_id}`}>{s.game} {s.pool} {s.table_no}</Link>
                    {s.max_seats ? <span className="dim"> {s.max_seats}-max</span> : null}</td>
                  <td>{stake(s)}</td>
                  <td className="num">{s.hands}</td>
                  <td className="num">{s.hands_ok}</td>
                  <td className={`num ${String(s.seats || '').includes(',') ? 'err' : ''}`}>
                    {s.seats}</td>
                  <td className="num">{s.mean_stack ? `${Math.round(s.mean_stack)} BB` : '—'}</td>
                  <td className="dim mono">{hms(s.t_from)}–{hms(s.t_to)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="note">Most recent first, by when the recording was made
        and then by position within it. The times are offsets into the video, so
        a session can be found again by scrubbing there. More than one seat in a
        single session shows in red: a player's seat is fixed for a session, so
        two means either a geometry misread or a bad merge.</p>
      </section>

      <section className="card">
        <h2>How this identity was resolved <span className="dim">({p.aliases.length} reads)</span></h2>
        <table className="grid">
          <thead><tr><th>read as</th><th>source</th><th className="num">hands</th>
            <th className="num">agreement</th></tr></thead>
          <tbody>
            {p.aliases.map((a) => (
              <tr key={a.name}>
                <td className="mono">{a.name}</td>
                <td>{a.source}</td>
                <td className="num">{a.reads}</td>
                <td className="num">{a.confidence == null ? '—' : pct(100 * a.confidence)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="note">These raw reads were clustered into one person.
        This is the audit trail for the identity itself — if two names here are
        not the same player, every number above is wrong, and this is where that
        shows.</p>
      </section>

      <section className="card">
        <h2>Hands <span className="dim">({hands.length})</span></h2>
        <table className="grid">
          <thead><tr>
            <th>hand</th><th>table</th><th className="num">seat</th><th>board</th>
            <th className="num">stack</th><th>end</th><th>validity</th><th>at</th>
          </tr></thead>
          <tbody>
            {hands.map((h) => (
              <tr key={h.hand_id}>
                <td><Link className="mono" to={`/hand/${h.hand_id}`}>{h.hand_id.slice(0, 8)}</Link></td>
                <td>{h.pool} {h.table_no}</td>
                <td className="num">{h.seat}</td>
                <td className="mono">{h.board || '—'}</td>
                <td className="num">{h.stack ? Math.round(h.stack) : '?'}</td>
                <td>{h.dealt_in === 0 ? <span className="dim">not dealt in</span>
                  : h.dealt_in == null ? <span className="dim">unknown</span>
                    : h.has_cards == null ? <span className="dim">plate never read</span>
                      : h.has_cards ? 'held cards' : 'folded'}</td>
                <td><Pill kind={`v-${h.validity}`}>{h.validity}</Pill></td>
                <td className="dim mono">{hms(h.t_start_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  )
}
