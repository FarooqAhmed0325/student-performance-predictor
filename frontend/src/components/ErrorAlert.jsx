/** Shows a validation or server error. Renders nothing when there is no message. */
export default function ErrorAlert({ message, onDismiss }) {
  if (!message) return null
  return (
    <div className="alert" role="alert">
      <span className="alert-icon" aria-hidden="true">
        !
      </span>
      <p className="alert-message">{message}</p>
      {onDismiss && (
        <button type="button" className="alert-dismiss" onClick={onDismiss} aria-label="Dismiss error">
          ×
        </button>
      )}
    </div>
  )
}
