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
  session: (id, validity = 'all') =>
    request(`/api/sessions/${id}?validity=${encodeURIComponent(validity)}`),
  opponents: (q = '') =>
    request(`/api/opponents?q=${encodeURIComponent(q)}`),
  opponent: (id) => request(`/api/opponents/${id}`),
  hand: (id) => request(`/api/hands/${id}`),
  settings: () => request('/api/settings'),
  reset: (confirm) => {
    const body = new FormData()
    body.append('confirm', confirm)
    return request('/api/settings/reset', { method: 'POST', body })
  },
  upload: (file, { fps, linkPlayers }) => {
    const body = new FormData()
    body.append('file', file)
    body.append('fps', String(fps))
    // ALWAYS send it, both ways round. A browser omits an unchecked checkbox
    // entirely, and an omitted field falls back to the server's default --
    // which is True, so unchecking the box silently did nothing at all.
    body.append('link_players', linkPlayers ? 'true' : 'false')
    return request('/api/upload', { method: 'POST', body })
  },
}
