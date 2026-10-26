import ErrorAlert from './components/ErrorAlert.jsx'
import PredictionForm from './components/PredictionForm.jsx'
import ResultCard from './components/ResultCard.jsx'
import { API_BASE_URL } from './config.js'
import { usePrediction } from './hooks/usePrediction.js'

export default function App() {
  const { isSubmitting, result, error, fieldErrors, submit, dismissError } = usePrediction({
    baseUrl: API_BASE_URL,
  })

  return (
    <div className="page">
      <header className="page-header">
        <h1>Student Performance Predictor</h1>
        <p>
          Enter a student&apos;s study hours, attendance and quiz marks to estimate whether they are
          At-Risk, Average or Excellent.
        </p>
      </header>

      <main className="layout">
        <section className="panel" aria-labelledby="form-heading">
          <h2 id="form-heading">Student details</h2>
          <PredictionForm
            onSubmit={submit}
            isSubmitting={isSubmitting}
            serverFieldErrors={fieldErrors}
          />
        </section>

        <section className="panel" aria-labelledby="output-heading" aria-busy={isSubmitting}>
          <h2 id="output-heading">Prediction</h2>
          <ErrorAlert message={error} onDismiss={dismissError} />
          {/* This live region is always in the page so screen readers announce the result. */}
          <div aria-live="polite">{result && <ResultCard result={result} />}</div>
          {!result && !error && (
            <p className="empty-state">
              {isSubmitting ? (
                <>
                  <span className="spinner spinner-dark" aria-hidden="true" />
                  Analyzing…
                </>
              ) : (
                'Your prediction will appear here. Fill in the form and choose “Predict performance”.'
              )}
            </p>
          )}
        </section>
      </main>

      <footer className="page-footer">
        <p>
          Demo project: the model is trained on synthetic data and must not be used to make real
          decisions about students.
        </p>
        <p>
          <a href={`${API_BASE_URL}/docs`} target="_blank" rel="noopener noreferrer">
            API documentation (Swagger UI)
          </a>
        </p>
      </footer>
    </div>
  )
}
