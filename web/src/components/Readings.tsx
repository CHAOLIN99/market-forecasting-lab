import type { Analysis } from '../api'
import { Term } from './Term'

const ICON = { positive: '▲', negative: '▼', neutral: '●' } as const

export function Readings({ data }: { data: Analysis }) {
  return (
    <section className="card" aria-labelledby="readings-title">
      <h2 id="readings-title">What the chart says, in plain English</h2>
      <ul className="readings">
        {data.readings.map((r) => (
          <li key={r.key} className={`tone-${r.tone}`}>
            <span className="r-icon" aria-hidden="true">{ICON[r.tone]}</span>
            <div>
              <h3>
                <Term k={r.term}>{r.title}</Term>
              </h3>
              <p>{r.text}</p>
            </div>
          </li>
        ))}
      </ul>
      <p className="muted small">These describe the past. A rising trend can reverse at any time.</p>
    </section>
  )
}
