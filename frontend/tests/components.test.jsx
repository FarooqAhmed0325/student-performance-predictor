// Server-render smoke tests: they check what each component outputs for given props.
// Interactive behaviour (typing, submitting, loading, errors) is covered by the
// browser test in e2e/.
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { renderToStaticMarkup } from 'react-dom/server'
import ErrorAlert from '../src/components/ErrorAlert.jsx'
import PredictionForm from '../src/components/PredictionForm.jsx'
import ResultCard from '../src/components/ResultCard.jsx'

const render = (element) => renderToStaticMarkup(element)

describe('ErrorAlert', () => {
  it('renders nothing without a message', () => {
    assert.equal(render(<ErrorAlert message={null} />), '')
    assert.equal(render(<ErrorAlert message="" />), '')
  })

  it('renders an accessible alert with the message', () => {
    const html = render(<ErrorAlert message="Service temporarily unavailable." />)
    assert.match(html, /role="alert"/)
    assert.match(html, /Service temporarily unavailable\./)
    assert.doesNotMatch(html, /Dismiss/)
  })

  it('offers a dismiss button when a handler is given', () => {
    assert.match(render(<ErrorAlert message="x" onDismiss={() => {}} />), /aria-label="Dismiss error"/)
  })

  it('escapes HTML in messages', () => {
    const html = render(<ErrorAlert message={'<img src=x onerror=alert(1)>'} />)
    assert.doesNotMatch(html, /<img/)
    assert.match(html, /&lt;img/)
  })
})

describe('ResultCard', () => {
  const probabilities = { 'At-Risk': 0.05, Average: 0.15, Excellent: 0.8 }

  it('renders nothing without a result', () => {
    assert.equal(render(<ResultCard result={null} />), '')
  })

  for (const [label, tone] of [
    ['Excellent', 'tone-excellent'],
    ['Average', 'tone-average'],
    ['At-Risk', 'tone-at-risk'],
  ]) {
    it(`colour-codes ${label} and also labels it with text`, () => {
      const html = render(<ResultCard result={{ prediction: label, confidence: 0.8, probabilities }} />)
      assert.match(html, new RegExp(`result-card ${tone}`))
      assert.match(html, new RegExp(`${label}</h3>`))
    })
  }

  it('shows confidence and the probability breakdown in a fixed order', () => {
    const html = render(<ResultCard result={{ prediction: 'Excellent', confidence: 0.8, probabilities }} />)
    assert.match(html, /Model confidence: <strong>80%<\/strong>/)
    const order = ['At-Risk', 'Average', 'Excellent'].map((l) => html.indexOf(`prob-name">${l}<`))
    assert.ok(order.every((i) => i > 0))
    assert.deepEqual([...order].sort((a, b) => a - b), order)
    assert.match(html, /width:80%/)
  })

  it('works with only a prediction (minimal response) and with an unknown category', () => {
    const minimal = render(<ResultCard result={{ prediction: 'Excellent' }} />)
    assert.doesNotMatch(minimal, /Model confidence/)
    assert.doesNotMatch(minimal, /prob-list/)
    assert.match(render(<ResultCard result={{ prediction: 'Mystery' }} />), /tone-neutral/)
  })

  it('clamps nonsense probabilities and ignores non-numbers', () => {
    const html = render(
      <ResultCard result={{ prediction: 'Average', confidence: 7, probabilities: { Average: 1.5, Excellent: 'x' } }} />,
    )
    assert.match(html, /<strong>100%<\/strong>/)
    assert.doesNotMatch(html, /prob-name">Excellent/)
  })
})

describe('PredictionForm (initial render)', () => {
  const html = render(<PredictionForm onSubmit={() => {}} />)

  it('has a labelled, described input for every feature', () => {
    for (const [id, label] of [
      ['field-studyHours', 'Study hours per day'],
      ['field-attendance', 'Attendance'],
      ['field-quizMarks', 'Quiz marks'],
    ]) {
      assert.match(html, new RegExp(`<label for="${id}">${label}</label>`))
      assert.match(html, new RegExp(`id="${id}"[^>]*aria-describedby="${id}-hint"`))
    }
  })

  it('starts with an enabled submit button and no errors', () => {
    assert.match(html, /<button type="submit" class="submit"( aria-busy="false")?>Predict performance<\/button>/)
    assert.doesNotMatch(html, /field-error/)
    assert.doesNotMatch(html, /aria-invalid="true"/)
  })

  it('disables the button and shows a spinner while submitting', () => {
    const busy = render(<PredictionForm onSubmit={() => {}} isSubmitting />)
    assert.match(busy, /<button[^>]*disabled=""/)
    assert.match(busy, /aria-busy="true"/)
    assert.match(busy, /class="spinner"/)
    assert.match(busy, /Predicting…/)
  })

  it('shows server-side field errors and links them to the input', () => {
    const withErrors = render(
      <PredictionForm onSubmit={() => {}} serverFieldErrors={{ attendance: 'Input should be less than or equal to 100' }} />,
    )
    assert.match(withErrors, /id="field-attendance-error"[^>]*>Input should be less than or equal to 100</)
    assert.match(withErrors, /id="field-attendance"[^>]*aria-invalid="true"[^>]*aria-describedby="field-attendance-hint field-attendance-error"/)
    assert.doesNotMatch(withErrors, /field-studyHours-error/)
  })
})
