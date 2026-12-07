import { monthYear, pct } from '../format'

type TestCheck = {
  from: number
  to: number
  actual_up: number
  count: number
  test_from: string
  test_to: string
}

function jump(id: string) {
  const el = document.getElementById(id)
  if (!el) return
  const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
}

/** Muted one-liner under the normal odds; links to the model card's reliability details. */
export function TestCheckLine({ check }: { check: TestCheck }) {
  const fromYear = new Date(`${check.test_from}T00:00:00`).getFullYear()
  return (
    <p className="muted small test-check">
      <button type="button" className="test-check-link" onClick={() => jump('model-title')}>
        Test check
      </button>
      {`: from ${fromYear} to ${monthYear(check.test_to)}, when this figure was ${pct(check.from)}–${pct(check.to)}, stocks went higher ${pct(check.actual_up)} of the time.`}
    </p>
  )
}
