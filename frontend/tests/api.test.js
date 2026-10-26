import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { ApiError, extractFieldErrors, predict } from '../src/lib/api.js'
import { SERVICE_UNAVAILABLE_MESSAGE } from '../src/lib/constants.js'

const PAYLOAD = { study_hours: 6.5, attendance: 92, quiz_marks: 81 }
const OK_BODY = {
  prediction: 'Excellent',
  confidence: 0.91,
  probabilities: { 'At-Risk': 0.01, Average: 0.08, Excellent: 0.91 },
}

function jsonResponse(status, body) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

/** A fake fetch that records its calls and answers with `handler(url, init)`. */
function fakeFetch(handler) {
  const calls = []
  const fn = async (url, init) => {
    calls.push({ url, init })
    return handler(url, init)
  }
  fn.calls = calls
  return fn
}

async function rejection(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  assert.fail('expected the promise to reject')
}

describe('predict: success', () => {
  it('POSTs JSON to /predict and returns the body', async () => {
    const fetchImpl = fakeFetch(() => jsonResponse(200, OK_BODY))
    const result = await predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl })
    assert.deepEqual(result, OK_BODY)

    const [{ url, init }] = fetchImpl.calls
    assert.equal(url, 'http://api.test/predict')
    assert.equal(init.method, 'POST')
    assert.equal(init.headers['Content-Type'], 'application/json')
    assert.deepEqual(JSON.parse(init.body), PAYLOAD)
  })

  it('does not produce a double slash when baseUrl ends with one', async () => {
    const fetchImpl = fakeFetch(() => jsonResponse(200, OK_BODY))
    await predict(PAYLOAD, { baseUrl: 'http://api.test///', fetchImpl })
    assert.equal(fetchImpl.calls[0].url, 'http://api.test/predict')
  })
})

describe('predict: failures show safe messages', () => {
  it('maps a network failure (server down, DNS, CORS) to "Service temporarily unavailable."', async () => {
    const fetchImpl = fakeFetch(() => {
      throw new TypeError('Failed to fetch')
    })
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.ok(error instanceof ApiError)
    assert.equal(error.kind, 'network')
    assert.equal(error.message, SERVICE_UNAVAILABLE_MESSAGE)
    assert.equal(error.message, 'Service temporarily unavailable.')
  })

  for (const status of [502, 503, 504]) {
    it(`maps HTTP ${status} to the unavailable message`, async () => {
      const fetchImpl = fakeFetch(() => new Response('bad gateway', { status }))
      const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
      assert.equal(error.kind, 'server')
      assert.equal(error.message, SERVICE_UNAVAILABLE_MESSAGE)
    })
  }

  it('maps HTTP 500 to a generic message without leaking details', async () => {
    const fetchImpl = fakeFetch(() => jsonResponse(500, { detail: 'secret stack trace' }))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'server')
    assert.equal(error.status, 500)
    assert.doesNotMatch(error.message, /secret/)
  })

  it('maps HTTP 429 to a rate-limit message', async () => {
    const fetchImpl = fakeFetch(() => jsonResponse(429, {}))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'rate_limit')
  })

  it('maps other 4xx responses to an unexpected-error message', async () => {
    const fetchImpl = fakeFetch(() => jsonResponse(404, { detail: 'Not Found' }))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'unexpected')
  })

  it('rejects a 200 whose body is not JSON', async () => {
    const fetchImpl = fakeFetch(() => new Response('<html>oops</html>', { status: 200 }))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'unexpected')
  })

  it('rejects a 200 whose JSON lacks a prediction', async () => {
    for (const body of [{}, { prediction: 5 }, { prediction: '' }, null, []]) {
      const fetchImpl = fakeFetch(() => jsonResponse(200, body))
      const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
      assert.equal(error.kind, 'unexpected', JSON.stringify(body))
    }
  })
})

describe('predict: validation errors (HTTP 422)', () => {
  it("maps FastAPI's detail array to per-field messages", async () => {
    const detail = [
      { type: 'less_than_equal', loc: ['body', 'attendance'], msg: 'Input should be less than or equal to 100', input: 150 },
      { type: 'float_type', loc: ['body', 'quiz_marks'], msg: 'Input should be a valid number' },
    ]
    const fetchImpl = fakeFetch(() => jsonResponse(422, { detail }))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'validation')
    assert.equal(error.status, 422)
    assert.deepEqual(error.fieldErrors, {
      attendance: 'Input should be less than or equal to 100',
      quiz_marks: 'Input should be a valid number',
    })
  })

  it('survives a 422 with an unexpected body', async () => {
    const fetchImpl = fakeFetch(() => new Response('nope', { status: 422 }))
    const error = await rejection(predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl }))
    assert.equal(error.kind, 'validation')
    assert.deepEqual(error.fieldErrors, {})
  })

  it('extractFieldErrors ignores malformed items and keeps the first message per field', () => {
    const fieldErrors = extractFieldErrors({
      detail: [
        null,
        { loc: [], msg: 'x' },
        { loc: ['body', 'study_hours'], msg: 'first' },
        { loc: ['body', 'study_hours'], msg: 'second' },
        { loc: ['body', 'attendance'] },
      ],
    })
    assert.deepEqual(fieldErrors, { study_hours: 'first' })
    assert.deepEqual(extractFieldErrors(undefined), {})
    assert.deepEqual(extractFieldErrors({ detail: 'string detail' }), {})
  })
})

describe('predict: timeouts and cancellation', () => {
  /** A fetch that never answers but honours AbortSignal, like the real one
   *  (including rejecting at once when the signal is already aborted). */
  const hangingFetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      const abort = () => reject(new DOMException('Aborted', 'AbortError'))
      if (init.signal.aborted) abort()
      else init.signal.addEventListener('abort', abort)
    })

  it('times out with the unavailable message', async () => {
    const error = await rejection(
      predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl: hangingFetch, timeoutMs: 20 }),
    )
    assert.equal(error.kind, 'timeout')
    assert.equal(error.message, SERVICE_UNAVAILABLE_MESSAGE)
  })

  it('propagates the caller\'s own cancellation as an AbortError (not an ApiError)', async () => {
    const controller = new AbortController()
    const pending = predict(PAYLOAD, {
      baseUrl: 'http://api.test',
      fetchImpl: hangingFetch,
      signal: controller.signal,
      timeoutMs: 5000,
    })
    controller.abort()
    const error = await rejection(pending)
    assert.equal(error.name, 'AbortError')
    assert.ok(!(error instanceof ApiError))
  })

  it('never sends a request when the signal is already aborted', async () => {
    const controller = new AbortController()
    controller.abort()
    const fetchImpl = fakeFetch(hangingFetch)
    const error = await rejection(
      predict(PAYLOAD, { baseUrl: 'http://api.test', fetchImpl, signal: controller.signal }),
    )
    assert.equal(error.name, 'AbortError')
    assert.equal(fetchImpl.calls.length, 0)
  })
})
