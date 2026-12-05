import type { Analysis } from '../api'
import { monthYear, pct } from '../format'
import { Term } from './Term'

const W = 180
const H = 70

// A tiny line chart: the 40 days before (neutral color) and the month after (green/red).
function Spark({ before, after }: { before: (number | null)[]; after?: (number | null)[] }) {
  const b = before
  const a = after ?? []
  const all = [...b, ...a, 0].filter((v): v is number => v !== null)
  const lo = Math.min(...all)
  const hi = Math.max(...all)
  const span = hi - lo || 1
  const total = b.length + Math.max(a.length - 1, 0)
  const x = (i: number) => (i / Math.max(total - 1, 1)) * (W - 4) + 2
  const y = (v: number) => H - 4 - ((v - lo) / span) * (H - 8)
  // a missing day breaks the line (the next point starts a new segment) instead of inventing a value
  const path = (vals: (number | null)[], offset: number) =>
    vals
      .map((v, i) => (v === null ? '' : `${i && vals[i - 1] !== null ? 'L' : 'M'}${x(i + offset).toFixed(1)},${y(v).toFixed(1)}`))
      .join(' ')
  const last = a.length ? a[a.length - 1] : null
  const endUp = last === null || last >= 0
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="spark" role="img" aria-hidden="true">
      <line x1={0} x2={W} y1={y(0)} y2={y(0)} className="spark-zero" />
      {a.length > 0 && <line x1={x(b.length - 1)} x2={x(b.length - 1)} y1={0} y2={H} className="spark-now" />}
      <path d={path(b, 0)} className="spark-before" />
      {a.length > 0 && <path d={path(a, b.length - 1)} className={endUp ? 'spark-after up-stroke' : 'spark-after down-stroke'} />}
    </svg>
  )
}

export function SimilarCharts({ data }: { data: Analysis }) {
  if (!data.similar_examples.length) return null
  return (
    <section className="card" aria-labelledby="similar-title">
      <h2 id="similar-title">
        <Term k="similar_charts">Charts that looked like today</Term>
      </h2>
      <p className="muted">
        The closest matches to {data.symbol}'s last {data.method.window} trading days, and what happened in the month after (the part
        right of the line).
      </p>
      <div className="spark-grid">
        <figure className="spark-card today">
          <Spark before={data.today_path} />
          <figcaption>
            <strong>Today</strong>
            <span className="muted">the next month is unknown</span>
          </figcaption>
        </figure>
        {data.similar_examples.map((ex) => (
          <figure className="spark-card" key={ex.end}>
            <Spark before={ex.before} after={ex.after} />
            <figcaption>
              <strong>{monthYear(ex.end)}</strong>
              <span className={ex.result_1m !== null && ex.result_1m >= 0 ? 'up' : 'down'}>{pct(ex.result_1m, 1, true)} a month later</span>
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  )
}
