import { SERVICE_UNAVAILABLE_MESSAGE } from './constants.js'

export const DEFAULT_TIMEOUT_MS = 60_000 // free hosting tiers can take ~1 minute to wake up

/**
 * An error whose `message` is safe to show to users.
 * kind: 'network' | 'timeout' | 'validation' | 'server' | 'rate_limit' | 'unexpected'
 */
export class ApiError extends Error {
  constructor(kind, message, { status = null, fieldErrors = {} } = {}) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = status
    this.fieldErrors = fieldErrors
  }
}

const UNAVAILABLE_STATUSES = new Set([502, 503, 504])

/** Turns FastAPI's 422 body into { apiFieldName: message }. */
export function extractFieldErrors(body) {
  const fieldErrors = {}
  const detail = body && Array.isArray(body.detail) ? body.detail : []
  for (const item of detail) {
    const location = Array.isArray(item?.loc) ? item.loc : []
    const field = location[location.length - 1]
    if (typeof field === 'string' && typeof item?.msg === 'string' && !(field in fieldErrors)) {
      fieldErrors[field] = item.msg
    }
  }
  return fieldErrors
}

function isValidPrediction(body) {
  return (
    body !== null &&
    typeof body === 'object' &&
    typeof body.prediction === 'string' &&
    body.prediction.length > 0
  )
}

async function readJson(response) {
  try {
    return await response.json()
  } catch {
    return null
  }
}

/**
 * POST the student's features to the API.
 *
 * Resolves with { prediction, confidence?, probabilities? }. Rejects with an ApiError
 * (safe message) or, if the caller aborted via `signal`, with the original AbortError.
 * `fetchImpl` and `baseUrl` are parameters so the function is easy to test.
 */
export async function predict(
  payload,
  { baseUrl, fetchImpl = globalThis.fetch, timeoutMs = DEFAULT_TIMEOUT_MS, signal } = {},
) {
  // The caller already gave up: don't send a request nobody is waiting for.
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  const forwardAbort = () => controller.abort()
  signal?.addEventListener('abort', forwardAbort, { once: true })

  try {
    let response
    try {
      response = await fetchImpl(`${baseUrl.replace(/\/+$/, '')}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      })
    } catch (error) {
      if (signal?.aborted) throw error // the caller cancelled: let them handle it
      if (timedOut) throw new ApiError('timeout', SERVICE_UNAVAILABLE_MESSAGE)
      // fetch rejects with a TypeError when the server is down, DNS fails, or CORS blocks it.
      throw new ApiError('network', SERVICE_UNAVAILABLE_MESSAGE)
    }

    if (response.ok) {
      const body = await readJson(response)
      if (!isValidPrediction(body)) {
        throw new ApiError('unexpected', 'The server sent an unexpected response. Please try again.', {
          status: response.status,
        })
      }
      return body
    }

    if (response.status === 422) {
      const fieldErrors = extractFieldErrors(await readJson(response))
      throw new ApiError('validation', 'Please correct the highlighted fields and try again.', {
        status: 422,
        fieldErrors,
      })
    }
    if (UNAVAILABLE_STATUSES.has(response.status)) {
      throw new ApiError('server', SERVICE_UNAVAILABLE_MESSAGE, { status: response.status })
    }
    if (response.status === 429) {
      throw new ApiError('rate_limit', 'Too many requests. Please wait a moment and try again.', {
        status: 429,
      })
    }
    if (response.status >= 500) {
      throw new ApiError('server', 'Something went wrong on our side. Please try again.', {
        status: response.status,
      })
    }
    throw new ApiError('unexpected', 'The request could not be completed. Please try again.', {
      status: response.status,
    })
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', forwardAbort)
  }
}
