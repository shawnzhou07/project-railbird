// One place that knows how to talk to the Python server.
//
// Errors are thrown with the server's own `detail` where there is one: the API
// says things like "type RESET to confirm" and "unsupported file type .txt",
// and relaying that beats a generic failure message.

async function request(url, options) {
  const res = await fetch(url, options)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body.detail) detail = typeof body.detail === 'string'
        ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON; keep the status line */ }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  sessions: () => request('/api/sessions'),
  // `fault` narrows the hands to the ones a single detector flagged, by the
  // kind the server's census names. Browsing every `partial` to find them is
  // the thing it replaces.
  session: (id, validity = 'all', fault = '') =>
    request(`/api/sessions/${id}?validity=${encodeURIComponent(validity)}`
      + (fault ? `&fault=${encodeURIComponent(fault)}` : '')),
  opponents: (q = '', maxSeats) =>
    request(`/api/opponents?q=${encodeURIComponent(q)}`
      + (maxSeats ? `&max_seats=${maxSeats}` : '')),
  // `maxSeats` is the table size every rate is over. One size at a time:
  // see railbird/db/queries.DEFAULT_TABLE_SIZE.
  opponent: (id, maxSeats) => request(
    `/api/opponents/${id}${maxSeats ? `?max_seats=${maxSeats}` : ''}`),
  // The hero's own battery. Not an opponent call: it is keyed on the seat,
  // so it needs no player_id and works with identity resolution off.
  hero: (videoId, maxSeats) => {
    const q = new URLSearchParams()
    if (videoId) q.set('video_id', videoId)
    if (maxSeats) q.set('max_seats', maxSeats)
    const s = q.toString()
    return request(`/api/hero${s ? `?${s}` : ''}`)
  },
  hand: (id) => request(`/api/hands/${id}`),
  // The seat-hands one number on the stats page counted. `playerId` for an
  // opponent, nothing for the hero; `position` is the raw buckets behind one
  // PT4 column.
  statHands: (key, { playerId, videoId, position, maxSeats } = {}) => {
    const q = new URLSearchParams()
    if (playerId) q.set('player_id', playerId)
    if (videoId) q.set('video_id', videoId)
    if (maxSeats) q.set('max_seats', maxSeats)
    if (position && position.length) q.set('position', position.join(','))
    const s = q.toString()
    return request(`/api/stat-hands/${encodeURIComponent(key)}${s ? `?${s}` : ''}`)
  },
  // Manual review. The only calls in this app that WRITE user data, which is
  // why they are POST/DELETE against an explicit hand rather than a bulk save.
  verifyQueue: (videoId) => request(`/api/verify/${encodeURIComponent(videoId)}`),
  verifyHand: (videoId, handId) => request(
    `/api/verify/${encodeURIComponent(videoId)}/${encodeURIComponent(handId)}`),
  verifySave: (videoId, handId, body) => request(
    `/api/verify/${encodeURIComponent(videoId)}/${encodeURIComponent(handId)}`,
    { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body) }),
  verifyClear: (videoId, handId) => request(
    `/api/verify/${encodeURIComponent(videoId)}/${encodeURIComponent(handId)}`,
    { method: 'DELETE' }),
  // Identity review. [REGISTRY SEAM.] A verdict is keyed on NAMES, not on a
  // player id, because an id does not survive the next resolution.
  identity: () => request('/api/identity'),
  identityRecord: (nameA, nameB, same) => {
    const body = new FormData()
    body.append('name_a', nameA)
    body.append('name_b', nameB)
    body.append('same', same ? '1' : '0')
    return request('/api/identity', { method: 'POST', body })
  },
  identityForget: (nameA, nameB) => request(
    `/api/identity?name_a=${encodeURIComponent(nameA)}`
    + `&name_b=${encodeURIComponent(nameB)}`, { method: 'DELETE' }),
  shape: (videoId) => request(
    `/api/shape${videoId ? `?video_id=${encodeURIComponent(videoId)}` : ''}`),
  settings: () => request('/api/settings'),
  // Replay the stored notes. No video is read, so this is seconds a
  // recording rather than hours, and it is what applies a change to the
  // tracker or the stats to recordings already parsed.
  rebuild: () => request('/api/rebuild', { method: 'POST' }),
  rebuildStatus: () => request('/api/rebuild'),
  reset: (confirm) => {
    const body = new FormData()
    body.append('confirm', confirm)
    return request('/api/settings/reset', { method: 'POST', body })
  },
  reingest: (id) => {
    const body = new FormData()
    return request(`/api/sessions/${id}/reingest`, { method: 'POST', body })
  },
  // Recordings that are already on this disk: nothing is copied and nothing
  // crosses the wire but the path, which is the only way a sitting of
  // multi-gigabyte files ingests at all.
  ingestPath: (path) => {
    const body = new FormData()
    body.append('path', path)
    return request('/api/ingest-path', { method: 'POST', body })
  },
  // Takes a list: a sitting is several QuickTime files, and the server
  // queues them so the parses run back to back instead of one per visit.
  upload: (files) => {
    const body = new FormData()
    for (const f of files) body.append('files', f)
    return request('/api/upload', { method: 'POST', body })
  },
}
