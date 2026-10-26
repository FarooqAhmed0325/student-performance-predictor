import { useEffect, useRef, useState } from 'react'
import { EMPTY_VALUES, FIELDS, validateField, validateForm } from '../lib/validation.js'

const SLOW_REQUEST_MS = 5000
// A stable reference: a fresh `{}` default on every render would retrigger effects.
const NO_ERRORS = Object.freeze({})

/**
 * Controlled form for the three student features.
 * - Values live in React state (controlled inputs).
 * - Client-side validation gives instant feedback; the server's own 422 messages
 *   (`serverFieldErrors`, keyed by API field name) are shown as well.
 * - `onSubmit(payload)` receives the validated JSON body.
 */
export default function PredictionForm({
  onSubmit,
  isSubmitting = false,
  serverFieldErrors = NO_ERRORS,
}) {
  const [values, setValues] = useState({ ...EMPTY_VALUES })
  const [errors, setErrors] = useState({})
  const [edited, setEdited] = useState({}) // fields changed since the last server response
  const [isSlow, setIsSlow] = useState(false)
  const inputRefs = useRef({})

  // New server response => forget which fields were edited, so its messages show again.
  useEffect(() => {
    setEdited((current) => (Object.keys(current).length > 0 ? {} : current))
  }, [serverFieldErrors])

  // Tell the user if the first request is slow (free hosting can take a minute to wake up).
  useEffect(() => {
    if (!isSubmitting) {
      setIsSlow(false)
      return undefined
    }
    const timer = setTimeout(() => setIsSlow(true), SLOW_REQUEST_MS)
    return () => clearTimeout(timer)
  }, [isSubmitting])

  const errorFor = (field) =>
    errors[field.name] ?? (edited[field.name] ? null : (serverFieldErrors[field.apiName] ?? null))

  function handleChange(field, value) {
    setValues((current) => ({ ...current, [field.name]: value }))
    setEdited((current) => ({ ...current, [field.name]: true }))
    setErrors((current) => {
      if (!(field.name in current)) return current
      const { [field.name]: _removed, ...rest } = current
      return rest
    })
  }

  function handleBlur(field) {
    // Don't nag about fields the user merely tabbed through; submit checks those.
    if (values[field.name].trim() === '') return
    const message = validateField(field, values[field.name])
    setErrors((current) =>
      message ? { ...current, [field.name]: message } : omit(current, field.name),
    )
  }

  function handleSubmit(event) {
    event.preventDefault()
    if (isSubmitting) return
    const { errors: found, payload } = validateForm(values)
    if (!payload) {
      setErrors(found)
      const firstInvalid = FIELDS.find((field) => found[field.name])
      inputRefs.current[firstInvalid.name]?.focus()
      return
    }
    setErrors({})
    onSubmit(payload)
  }

  return (
    <form className="form" onSubmit={handleSubmit} noValidate aria-describedby="form-note">
      <p id="form-note" className="form-note">
        All fields are required.
      </p>

      {FIELDS.map((field) => {
        const id = `field-${field.name}`
        const message = errorFor(field)
        return (
          <div className="field" key={field.name}>
            <label htmlFor={id}>{field.label}</label>
            <div className={`input-wrap${message ? ' has-error' : ''}`}>
              <input
                id={id}
                name={field.name}
                ref={(element) => {
                  inputRefs.current[field.name] = element
                }}
                type="text"
                inputMode="decimal"
                autoComplete="off"
                placeholder={field.placeholder}
                value={values[field.name]}
                onChange={(event) => handleChange(field, event.target.value)}
                onBlur={() => handleBlur(field)}
                aria-required="true"
                aria-invalid={message ? 'true' : 'false'}
                aria-describedby={message ? `${id}-hint ${id}-error` : `${id}-hint`}
              />
              <span className="unit" aria-hidden="true">
                {field.unit}
              </span>
            </div>
            <p id={`${id}-hint`} className="hint">
              {field.hint}
            </p>
            {message && (
              <p id={`${id}-error`} className="field-error">
                {message}
              </p>
            )}
          </div>
        )
      })}

      <button type="submit" className="submit" disabled={isSubmitting} aria-busy={isSubmitting}>
        {isSubmitting ? (
          <>
            <span className="spinner" aria-hidden="true" />
            Predicting…
          </>
        ) : (
          'Predict performance'
        )}
      </button>

      {isSubmitting && isSlow && (
        <p className="slow-note" role="status">
          Still working. The server may be waking up, which can take up to a minute on the first request.
        </p>
      )}
    </form>
  )
}

function omit(object, key) {
  const { [key]: _removed, ...rest } = object
  return rest
}
