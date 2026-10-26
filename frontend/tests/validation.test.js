import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { FIELDS, parseNumber, validateField, validateForm } from '../src/lib/validation.js'

const [studyHours, attendance, quizMarks] = FIELDS

describe('parseNumber', () => {
  for (const [input, expected] of [
    ['5', 5],
    ['6.5', 6.5],
    [' 7 ', 7],
    ['0', 0],
    ['.5', 0.5],
    ['6.', 6],
    ['+3', 3],
  ]) {
    it(`accepts ${JSON.stringify(input)}`, () => assert.equal(parseNumber(input), expected))
  }

  for (const input of ['', ' ', 'abc', '1e3', '0x10', 'Infinity', 'NaN', '1,5', '1.2.3', '--1', '5 5', null, undefined, 5]) {
    it(`rejects ${JSON.stringify(input)}`, () => assert.equal(parseNumber(input), null))
  }
})

describe('validateField', () => {
  it('requires a value', () => {
    assert.match(validateField(studyHours, ''), /required/)
    assert.match(validateField(studyHours, '   '), /required/)
  })

  it('rejects non-numeric text with an example', () => {
    assert.match(validateField(attendance, 'abc'), /must be a number/)
    assert.match(validateField(attendance, 'abc'), /92/)
  })

  it('enforces inclusive ranges', () => {
    assert.equal(validateField(studyHours, '0'), null)
    assert.equal(validateField(studyHours, '24'), null)
    assert.match(validateField(studyHours, '24.1'), /between 0 and 24/)
    assert.match(validateField(studyHours, '-0.1'), /between 0 and 24/)
    assert.equal(validateField(attendance, '100'), null)
    assert.match(validateField(attendance, '150'), /between 0 and 100/)
    assert.match(validateField(quizMarks, '101'), /between 0 and 100/)
  })
})

describe('validateForm', () => {
  it('returns a numeric payload with API field names when valid', () => {
    const { errors, payload } = validateForm({ studyHours: '6.5', attendance: '92', quizMarks: ' 81 ' })
    assert.deepEqual(errors, {})
    assert.deepEqual(payload, { study_hours: 6.5, attendance: 92, quiz_marks: 81 })
    assert.equal(typeof payload.attendance, 'number')
  })

  it('accepts the all-zero edge case', () => {
    const { payload } = validateForm({ studyHours: '0', attendance: '0', quizMarks: '0' })
    assert.deepEqual(payload, { study_hours: 0, attendance: 0, quiz_marks: 0 })
  })

  it('reports every invalid field and no payload', () => {
    const { errors, payload } = validateForm({ studyHours: '', attendance: '150', quizMarks: 'x' })
    assert.equal(payload, null)
    assert.deepEqual(Object.keys(errors).sort(), ['attendance', 'quizMarks', 'studyHours'])
  })

  it('only reports the invalid ones', () => {
    const { errors } = validateForm({ studyHours: '5', attendance: '150', quizMarks: '70' })
    assert.deepEqual(Object.keys(errors), ['attendance'])
  })
})
