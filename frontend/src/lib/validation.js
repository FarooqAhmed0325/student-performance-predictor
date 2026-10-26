// Client-side validation. It mirrors the backend's rules so users get instant
// feedback, but the backend remains the source of truth (never trust the client).

export const FIELDS = Object.freeze([
  {
    name: 'studyHours',
    apiName: 'study_hours',
    label: 'Study hours per day',
    unit: 'hours',
    min: 0,
    max: 24,
    placeholder: 'e.g. 6.5',
    hint: 'Average hours of study per day, from 0 to 24.',
  },
  {
    name: 'attendance',
    apiName: 'attendance',
    label: 'Attendance',
    unit: '%',
    min: 0,
    max: 100,
    placeholder: 'e.g. 92',
    hint: 'Percentage of classes attended, from 0 to 100.',
  },
  {
    name: 'quizMarks',
    apiName: 'quiz_marks',
    label: 'Quiz marks',
    unit: '%',
    min: 0,
    max: 100,
    placeholder: 'e.g. 81',
    hint: 'Average quiz score as a percentage, from 0 to 100.',
  },
])

export const EMPTY_VALUES = Object.freeze({ studyHours: '', attendance: '', quizMarks: '' })

// Digits with an optional decimal part and optional sign. Deliberately stricter than
// Number(): it rejects "1e3", "0x10", "Infinity" and "1,5" (a comma is ambiguous).
const NUMBER_PATTERN = /^[+-]?(\d+(\.\d*)?|\.\d+)$/

/** Returns the number for a valid numeric string, otherwise null. */
export function parseNumber(raw) {
  if (typeof raw !== 'string') return null
  const text = raw.trim()
  if (!NUMBER_PATTERN.test(text)) return null
  const value = Number(text)
  return Number.isFinite(value) ? value : null
}

/** Returns an error message for one field, or null when the value is valid. */
export function validateField(field, raw) {
  if (typeof raw !== 'string' || raw.trim() === '') {
    return `${field.label} is required.`
  }
  const value = parseNumber(raw)
  if (value === null) {
    return `${field.label} must be a number, for example ${field.placeholder.replace('e.g. ', '')}. Use a dot for decimals.`
  }
  if (value < field.min || value > field.max) {
    return `${field.label} must be between ${field.min} and ${field.max}.`
  }
  return null
}

/**
 * Validates every field.
 * Returns { errors, payload }: `errors` maps field name -> message; `payload` is the
 * JSON body for the API (numbers, API field names) or null when anything is invalid.
 */
export function validateForm(values) {
  const errors = {}
  const payload = {}
  for (const field of FIELDS) {
    const message = validateField(field, values[field.name])
    if (message) {
      errors[field.name] = message
    } else {
      payload[field.apiName] = parseNumber(values[field.name])
    }
  }
  return Object.keys(errors).length > 0 ? { errors, payload: null } : { errors, payload }
}
