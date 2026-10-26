import { CATEGORY_DETAILS, CATEGORY_ORDER, FALLBACK_CATEGORY } from '../lib/constants.js'

function toPercent(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  return Math.min(100, Math.max(0, Math.round(value * 100)))
}

function orderedProbabilities(probabilities) {
  if (!probabilities || typeof probabilities !== 'object') return []
  const known = CATEGORY_ORDER.filter((label) => label in probabilities)
  const extra = Object.keys(probabilities).filter((label) => !CATEGORY_ORDER.includes(label))
  return [...known, ...extra]
    .map((label) => ({ label, percent: toPercent(probabilities[label]) }))
    .filter((entry) => entry.percent !== null)
}

/** Shows the predicted category, colour-coded (and labelled with an icon and text). */
export default function ResultCard({ result }) {
  if (!result) return null
  const details = CATEGORY_DETAILS[result.prediction] ?? FALLBACK_CATEGORY
  const confidence = toPercent(result.confidence)
  const probabilities = orderedProbabilities(result.probabilities)

  return (
    <section className={`result-card tone-${details.tone}`} aria-labelledby="result-heading">
      <p className="result-kicker">Predicted performance</p>
      <h3 id="result-heading" className="result-label">
        <span className="result-icon" aria-hidden="true">
          {details.icon}
        </span>
        {result.prediction}
      </h3>
      {confidence !== null && (
        <p className="result-confidence">
          Model confidence: <strong>{confidence}%</strong>
        </p>
      )}
      <p className="result-advice">{details.advice}</p>

      {probabilities.length > 0 && (
        <div className="result-breakdown">
          <h4>Probability by category</h4>
          <ul className="prob-list">
            {probabilities.map(({ label, percent }) => (
              <li key={label} className="prob-row">
                <span className="prob-name">{label}</span>
                <span className="prob-bar" aria-hidden="true">
                  <span
                    className={`prob-fill tone-${(CATEGORY_DETAILS[label] ?? FALLBACK_CATEGORY).tone}`}
                    style={{ width: `${percent}%` }}
                  />
                </span>
                <span className="prob-value">{percent}%</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
