import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, predict } from '../lib/api.js'
import { SERVICE_UNAVAILABLE_MESSAGE } from '../lib/constants.js'

const IDLE = { isSubmitting: false, result: null, error: null, fieldErrors: {} }

/**
 * Owns the request lifecycle: loading flag, result, error and server-side field errors.
 * A newer submit cancels an older one, and nothing updates state after unmount.
 */
export function usePrediction({ baseUrl, predictFn = predict }) {
  const [state, setState] = useState(IDLE)
  const controllerRef = useRef(null)

  useEffect(() => () => controllerRef.current?.abort(), [])

  const submit = useCallback(
    async (payload) => {
      controllerRef.current?.abort()
      const controller = new AbortController()
      controllerRef.current = controller
      setState({ ...IDLE, isSubmitting: true })

      try {
        const result = await predictFn(payload, { baseUrl, signal: controller.signal })
        if (controller.signal.aborted) return
        setState({ ...IDLE, result })
      } catch (error) {
        if (controller.signal.aborted) return // superseded by a newer request, or unmounted
        const apiError = error instanceof ApiError ? error : null
        setState({
          ...IDLE,
          error: apiError ? apiError.message : SERVICE_UNAVAILABLE_MESSAGE,
          fieldErrors: apiError?.fieldErrors ?? {},
        })
      }
    },
    [baseUrl, predictFn],
  )

  const dismissError = useCallback(() => setState((current) => ({ ...current, error: null })), [])

  return { ...state, submit, dismissError }
}
