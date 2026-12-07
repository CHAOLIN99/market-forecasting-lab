import type { TestCheck } from '../api'
import { monthYear, pct } from '../format'
import { jump } from '../hooks'

/** Muted one-liner under the normal odds; links to the model card's reliability details. */
export function TestCheckLine({ check }: { check: TestCheck }) {
  const fromYear = new Date(`${check.test_from}T00:00:00`).getFullYear()
  const band =
    check.to >= 1 ? `${pct(check.from)} or more` : `${pct(check.from)}–${pct(check.to)}`
  return (
    <p className="muted small test-check">
      <button
        type="button"
        className="test-check-link"
        onClick={() => {
          const details = document.querySelector('.model-card details.track')
          if (details instanceof HTMLDetailsElement) details.open = true
          jump('model-title')
        }}
      >
        Test check
      </button>
      {`: from ${fromYear} to ${monthYear(check.test_to)}, when the normal odds were ${band}, stocks went higher ${pct(check.actual_up)} of the time.`}
    </p>
  )
}
