// Check hands by hand. The only page in the app that writes ground truth.
//
// The form arrives PREFILLED from the parse, because a review that takes
// retyping a nine-handed hand does not get done. The reviewer corrects the
// few lines that are wrong and saves; what they did not touch is recorded as
// no claim at all, so clicking save on a hand never launders an OCR read
// into truth.
//
// The parse is shown beside the form, as render.py prints it, with the
// evidence crops under it: the point of checking a hand is comparing what
// the parser said against what you can see.

import { useEffect, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../lib/api.js'
import { useAsync } from '../lib/useAsync.js'
import { hms } from '../lib/format.js'
import { Failed, Loading, Pill, SessionName } from '../components.jsx'

const STREETS = ['preflop', 'flop', 'turn', 'river']
const KINDS = ['post', 'ante', 'fold', 'check', 'call', 'bet', 'raise', 'allin']

export default function Verify() {
  const { id } = useParams()
  const [params, setParams] = useSearchParams()
  const handId = params.get('hand')
  const { data, loading, error, reload } = useAsync(() => api.verifyQueue(id), [id])

  if (loading && !data) return <Loading what="Loading hands to check" />
  if (error) return <Failed error={error} onRetry={reload} />
  const { session, hands, checked, orphans, truth_file } = data

  const pick = (hid) => setParams(hid ? { hand: hid } : {})
  const i = hands.findIndex((h) => h.hand_id === handId)
  const next = i >= 0 && i + 1 < hands.length ? hands[i + 1].hand_id : null

  return (
    <>
      <nav className="crumb"><Link to={`/session/${id}`}>← session</Link></nav>

      <section className="card">
        <div className="head">
          <h1>Check hands by hand</h1>
          <span className="dim">{checked} of {hands.length} checked</span>
        </div>
        <p className="note">What you type here is the only thing in railbird
        that did not come out of the CV. It is written to{' '}
        <code>{truth_file}</code> as plain text you can read and edit, and
        every save copies the previous file into <code>backups/</code> first —
        so nothing you have already checked can be lost by a later save.</p>
        <div className="sub-line dim"><SessionName session={session} /></div>
      </section>

      {!!orphans?.length && (
        <section className="card warn">
          <h2>{orphans.length} checked hand{orphans.length === 1 ? '' : 's'} no
          longer pair with a parsed hand</h2>
          <p className="note">The parse moved a hand boundary out from under a
          label. The labels are still in the file — nothing was dropped — but
          they are not being counted against anything.</p>
          <ul className="dim mono">
            {orphans.map((o, k) => (
              <li key={k}>{o.pool} {o.table_no} at {hms(o.t_ms)}</li>))}
          </ul>
        </section>
      )}

      {handId ? (
        <HandForm videoId={id} handId={handId} nextId={next}
          onDone={reload} onPick={pick} />
      ) : (
        <section className="card">
          <h2>Hands</h2>
          <table className="grid">
            <thead><tr>
              <th>table</th><th>at</th><th className="num">seats</th>
              <th>board</th><th>validity</th><th>checked</th><th />
            </tr></thead>
            <tbody>
              {hands.map((h) => (
                <tr key={h.hand_id}>
                  <td>{h.pool} {h.table_no}</td>
                  <td className="dim mono">
                    {h.t_start_ms != null ? hms(h.t_start_ms) : `f${h.frame_start}`}</td>
                  <td className="num">{h.n_seats}</td>
                  <td className="mono">{h.board || '—'}</td>
                  <td><Pill kind={`v-${h.validity}`}>{h.validity}</Pill></td>
                  <td>{h.checked
                    ? <Pill kind="done">{h.corrections
                      ? `${h.corrections} corrected` : 'checked'}</Pill>
                    : <span className="dim">—</span>}</td>
                  <td><button className="btn-small"
                    onClick={() => pick(h.hand_id)}>
                    {h.checked ? 're-check' : 'check'}</button></td>
                </tr>
              ))}
            </tbody>
          </table>
          {!hands.length && <p className="empty">This recording has no parsed
          hands yet.</p>}
        </section>
      )}
    </>
  )
}

function HandForm({ videoId, handId, nextId, onDone, onPick }) {
  const { data, loading, error, reload } =
    useAsync(() => api.verifyHand(videoId, handId), [videoId, handId])
  const [form, setForm] = useState(null)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(null)
  const [failed, setFailed] = useState(null)

  // Whatever was saved before wins over the prefill: a correction already
  // made must not be silently re-asked, which would invite overwriting it
  // with the parse.
  useEffect(() => {
    if (!data) return
    const base = data.truth || data.prefill
    setForm({
      board: (base.board || []).join(' '),
      actions: (base.actions || []).map((a) => ({ ...a })),
      names: { ...(data.truth?.names || {}) },
      unsure: new Set(data.truth?.unsure || []),
    })
    setSaved(null)
    setFailed(null)
  }, [data])

  if (loading && !data) return <Loading what="Loading hand" />
  if (error) return <Failed error={error} onRetry={reload} />
  if (!form) return null
  const { hand, truth } = data

  const labels = Object.fromEntries(hand.seats.map((s) => [s.seat, s.name]))

  const set = (patch) => setForm((f) => ({ ...f, ...patch }))
  const setAction = (k, patch) => setForm((f) => ({
    ...f, actions: f.actions.map((a, j) => (j === k ? { ...a, ...patch } : a)),
  }))
  const addAction = (street) => setForm((f) => ({
    ...f,
    actions: [...f.actions, { street, seat: hand.seats[0]?.seat ?? 0, kind: 'fold', amount: null }],
  }))
  const dropAction = (k) => setForm((f) => ({
    ...f, actions: f.actions.filter((_, j) => j !== k),
  }))

  async function save() {
    setSaving(true); setFailed(null)
    try {
      const r = await api.verifySave(videoId, handId, {
        board: form.board.trim().split(/\s+/).filter(Boolean),
        // The comment on each line is decoration, so it carries the name the
        // reviewer settled on rather than the one the OCR read.
        actions: form.actions.map((a) => ({
          street: a.street, seat: Number(a.seat), kind: a.kind,
          amount: a.amount === '' || a.amount == null ? null : Number(a.amount),
          label: form.names[a.seat] || labels[a.seat] || null,
        })),
        names: form.names,
        unsure: [...form.unsure],
      })
      setSaved(r)
      onDone()
    } catch (e) {
      setFailed(e.message)
    } finally {
      setSaving(false)
    }
  }

  async function clear() {
    setSaving(true); setFailed(null)
    try {
      await api.verifyClear(videoId, handId)
      setSaved(null)
      onDone()
      reload()
    } catch (e) {
      setFailed(e.message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <>
      <section className="card">
        <div className="head">
          <h2>{hand.pool} {hand.table_no} at {hms(hand.t_start_ms)}
            {' '}<Pill kind={`v-${hand.validity}`}>{hand.validity}</Pill>
            {truth && <Pill kind="done">already checked</Pill>}</h2>
          <button className="btn ghost" onClick={() => onPick(null)}>
            back to the list</button>
        </div>
      </section>

      <div className="review">
        <section className="card">
          <h2>What the parser read</h2>
          <pre className="hand">{hand.text}</pre>
          <p className="note">Unknown fields print as <code>?</code> rather
          than a guess. <Link to={`/hand/${handId}`}>Open the hand page</Link>
          {' '}for the evidence crops.</p>
        </section>

        <section className="card">
          <h2>What it actually was</h2>

          <label className="field">
            <span>board</span>
            <input type="text" value={form.board} placeholder="Jh 4d Qs"
              onChange={(e) => set({ board: e.target.value })} />
          </label>

          <h3>Names</h3>
          <p className="note">Type a seat's name only where the read is
          wrong. A field you leave empty records no claim, so saving a hand
          untouched never turns an OCR read into truth. Tick
          <em> can't tell</em> where you cannot read the plate either — that
          seat is then left out of scoring for this hand instead of counting
          against the parse.</p>
          <table className="grid">
            <thead><tr><th>seat</th><th>read</th><th className="num">conf</th>
              <th>actually</th><th>can't tell</th></tr></thead>
            <tbody>
              {hand.seats.map((s) => (
                <tr key={s.seat}>
                  <td className="mono">s{s.seat}
                    {s.is_hero && ' ★'}{s.is_dealer && ' BTN'}</td>
                  <td className="mono">{s.name || '—'}</td>
                  <td className={`num ${s.name_confidence != null
                    && s.name_confidence < 0.8 ? 'warn-t' : 'dim'}`}>
                    {s.name_confidence == null ? '—'
                      : s.name_confidence.toFixed(2)}</td>
                  <td><input type="text" value={form.names[s.seat] || ''}
                    placeholder={s.name || ''}
                    onChange={(e) => set({
                      names: { ...form.names, [s.seat]: e.target.value },
                    })} /></td>
                  {/* A reviewer who cannot read a plate either must not be
                      made to guess: this excludes the seat from scoring for
                      this hand rather than counting the parse wrong. */}
                  <td><input type="checkbox" className="check"
                    checked={form.unsure.has(s.seat)}
                    onChange={(e) => {
                      const u = new Set(form.unsure)
                      e.target.checked ? u.add(s.seat) : u.delete(s.seat)
                      set({ unsure: u })
                    }} /></td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3>Actions</h3>
          {STREETS.map((street) => (
            <div key={street} className="street">
              <div className="blocked-h">{street}</div>
              {form.actions.map((a, k) => a.street !== street ? null : (
                <div className="act-row" key={k}>
                  <select value={a.seat}
                    onChange={(e) => setAction(k, { seat: Number(e.target.value) })}>
                    {hand.seats.map((s) => (
                      <option key={s.seat} value={s.seat}>
                        s{s.seat} {form.names[s.seat] || s.name || ''}</option>))}
                  </select>
                  <select value={a.kind}
                    onChange={(e) => setAction(k, { kind: e.target.value })}>
                    {KINDS.map((x) => <option key={x} value={x}>{x}</option>)}
                  </select>
                  <input type="text" className="amt" placeholder="amount"
                    value={a.amount ?? ''}
                    onChange={(e) => setAction(k, { amount: e.target.value })} />
                  <button className="btn-small" title="remove this action"
                    onClick={() => dropAction(k)}>✕</button>
                </div>
              ))}
              <button className="btn-small"
                onClick={() => addAction(street)}>+ action</button>
            </div>
          ))}

          <div className="reset-form">
            <button className="btn" onClick={save} disabled={saving}>
              {saving ? 'saving…' : 'save as truth'}</button>
            {nextId && (
              <button className="btn ghost" disabled={saving}
                onClick={async () => { await save(); onPick(nextId) }}>
                save and next hand</button>)}
            {truth && (
              <button className="btn ghost" onClick={clear} disabled={saving}>
                un-check this hand</button>)}
          </div>
          {failed && <p className="err">{failed}</p>}
          {saved && (
            <p className="note">Saved to <code>{saved.truth_file}</code>
              {saved.backup && <> · previous file kept at{' '}
                <code>{saved.backup}</code></>}</p>)}
        </section>
      </div>
    </>
  )
}
