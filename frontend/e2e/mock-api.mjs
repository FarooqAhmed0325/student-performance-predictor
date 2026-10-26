// A tiny stand-in for the FastAPI backend, used only by the browser test.
// It follows the real contract (strict numbers, ranges, FastAPI-style 422 bodies,
// CORS preflight) so the frontend is exercised the way it would be in production.
// Set E2E_API_URL to run the same browser test against the REAL backend instead.

import http from 'node:http'

const RANGES = { study_hours: [0, 24], attendance: [0, 100], quiz_marks: [0, 100] }

function validate(body) {
  const detail = []
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    return [{ type: 'model_attributes_type', loc: ['body'], msg: 'Input should be a valid dictionary' }]
  }
  for (const [field, [min, max]] of Object.entries(RANGES)) {
    const value = body[field]
    if (value === undefined) {
      detail.push({ type: 'missing', loc: ['body', field], msg: 'Field required' })
    } else if (typeof value !== 'number' || !Number.isFinite(value)) {
      detail.push({ type: 'float_type', loc: ['body', field], msg: 'Input should be a valid number' })
    } else if (value < min) {
      detail.push({ type: 'greater_than_equal', loc: ['body', field], msg: `Input should be greater than or equal to ${min}` })
    } else if (value > max) {
      detail.push({ type: 'less_than_equal', loc: ['body', field], msg: `Input should be less than or equal to ${max}` })
    }
  }
  for (const key of Object.keys(body)) {
    if (!(key in RANGES)) detail.push({ type: 'extra_forbidden', loc: ['body', key], msg: 'Extra inputs are not permitted' })
  }
  return detail
}

/** Deterministic stand-in for the model. */
function classify({ study_hours: s, attendance: a, quiz_marks: q }) {
  const score = 0.45 * q + 0.2 * a + 0.35 * Math.min(s / 8, 1) * a
  const label = score < 48 ? 'At-Risk' : score >= 68 ? 'Excellent' : 'Average'
  const probabilities = { 'At-Risk': 0.1, Average: 0.1, Excellent: 0.1 }
  probabilities[label] = 0.8
  return { prediction: label, confidence: 0.8, probabilities }
}

/**
 * modes: ok | slow | http429 | http500 | http503 | badjson | down (connection dropped) | force422
 */
export async function startMockApi({ allowedOrigin, port = 0 } = {}) {
  const state = { mode: 'ok', delayMs: 600, requests: [] }

  const server = http.createServer((req, res) => {
    const origin = req.headers.origin
    const cors = origin && origin === allowedOrigin
      ? { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' }
      : {}
    const send = (status, body, extra = {}) => {
      res.writeHead(status, { 'Content-Type': 'application/json', ...cors, ...extra })
      res.end(typeof body === 'string' ? body : JSON.stringify(body))
    }

    if (req.method === 'OPTIONS') {
      state.requests.push({ method: 'OPTIONS', url: req.url })
      res.writeHead(200, {
        ...cors,
        'Access-Control-Allow-Methods': 'GET, POST',
        'Access-Control-Allow-Headers': 'Content-Type',
      })
      return res.end()
    }
    if (req.method === 'GET' && req.url === '/docs') return send(200, '<html>docs</html>', { 'Content-Type': 'text/html' })
    if (!(req.method === 'POST' && req.url === '/predict')) return send(404, { detail: 'Not Found' })

    let raw = ''
    req.on('data', (chunk) => (raw += chunk))
    req.on('end', () => {
      let body
      try {
        body = JSON.parse(raw)
      } catch {
        return send(422, { detail: [{ type: 'json_invalid', loc: ['body', 0], msg: 'JSON decode error' }] })
      }
      state.requests.push({ method: 'POST', url: req.url, body })

      const reply = () => {
        if (state.mode === 'down') return req.socket.destroy()
        if (state.mode === 'http429') return send(429, { detail: 'Too many requests. Please wait a moment and try again.' }, { 'Retry-After': '30' })
        if (state.mode === 'http500') return send(500, { detail: 'Prediction failed. Please try again later.' })
        if (state.mode === 'http503') return send(503, 'upstream unavailable', { 'Content-Type': 'text/plain' })
        if (state.mode === 'badjson') return send(200, '<html>not json</html>', { 'Content-Type': 'text/html' })
        if (state.mode === 'force422') {
          return send(422, { detail: [{ type: 'less_than_equal', loc: ['body', 'attendance'], msg: 'Input should be less than or equal to 100' }] })
        }
        const detail = validate(body)
        if (detail.length) return send(422, { detail })
        return send(200, classify(body))
      }
      if (state.mode === 'slow') setTimeout(reply, state.delayMs)
      else reply()
    })
  })

  await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve))
  const { port: actualPort } = server.address()
  return {
    url: `http://127.0.0.1:${actualPort}`,
    state,
    setMode(mode) { state.mode = mode },
    postRequests: () => state.requests.filter((r) => r.method === 'POST'),
    reset() { state.requests.length = 0; state.mode = 'ok' },
    close: () => new Promise((resolve) => { server.closeAllConnections?.(); server.close(resolve) }),
  }
}
