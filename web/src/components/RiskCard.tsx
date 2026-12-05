import type { Analysis } from '../api'
import { money, pct } from '../format'
import { Term } from './Term'

const LEVELS = ['Lower', 'Medium', 'High', 'Very high'] as const

export function RiskCard({ data }: { data: Analysis }) {
  const r = data.risk
  const b = r.benchmark
  const idx = LEVELS.indexOf(r.level)
  const ratio =
    b && r.annual_volatility !== null && b.annual_volatility !== null && b.annual_volatility > 0
      ? r.annual_volatility / b.annual_volatility
      : null
  const periods = (['1y', '3y', '5y'] as const).filter((p) => r.growth_of_1000[p] !== undefined)
  const maxVal = Math.max(...periods.flatMap((p) => [r.growth_of_1000[p] ?? 0, b?.growth_of_1000[p] ?? 0]), 1000)

  return (
    <section className="card" aria-labelledby="risk-title">
      <h2 id="risk-title">How risky is it?</h2>
      <div className="risk-meter" role="img" aria-label={`Risk level: ${r.level}`}>
        {LEVELS.map((l, i) => (
          <div key={l} className={`risk-step ${i <= idx ? 'filled' : ''} lvl-${i}`}>
            <span>{l}</span>
          </div>
        ))}
      </div>
      {ratio !== null && b && (
        <p className="small muted">
          {r.level} on a fixed scale for all stocks. It swings about <strong>{ratio.toFixed(1)}×</strong> as much as the {b.name}.
        </p>
      )}
      <dl className="stats">
        <div>
          <dt><Term k="volatility">Yearly swings</Term></dt>
          <dd>
            {pct(r.annual_volatility)}
            {b && <span className="muted"> vs {pct(b.annual_volatility)} for the {b.name}</span>}
          </dd>
        </div>
        <div>
          <dt>Typical daily move</dt>
          <dd>{pct(r.typical_day_move, 1)}</dd>
        </div>
        <div>
          <dt><Term k="drawdown">Worst fall from a peak</Term> (5 yrs)</dt>
          <dd className="down">{pct(r.max_drawdown_5y)}</dd>
        </div>
        <div>
          <dt>Worst month (5 yrs)</dt>
          <dd className="down">{pct(r.worst_month_5y)}</dd>
        </div>
        {b?.beta !== null && b?.beta !== undefined && (
          <div>
            <dt><Term k="beta">Moves with the market</Term></dt>
            <dd>
              {b.beta.toFixed(2)}×
              <span className="muted"> {b.beta > 1.2 ? 'bigger swings than the market' : b.beta < 0.8 ? 'smaller swings than the market' : 'about like the market'}</span>
            </dd>
          </div>
        )}
      </dl>

      {periods.length > 0 && (
        <div className="growth">
          <h3>If you had invested $1,000…</h3>
          {periods.map((p) => {
            const s = r.growth_of_1000[p] ?? 0
            const m = b?.growth_of_1000[p]
            return (
              <div className="growth-row" key={p}>
                <span className="growth-label">{p.replace('y', ' yr')} ago</span>
                <div className="growth-bars">
                  <div className="gbar">
                    <div className={`gfill ${s >= 1000 ? 'up-bg' : 'down-bg'}`} style={{ width: `${(s / maxVal) * 100}%` }} />
                    <span>{data.symbol}: {money(s, 0)}</span>
                  </div>
                  {m !== undefined && (
                    <div className="gbar">
                      <div className="gfill normal-bg" style={{ width: `${(m / maxVal) * 100}%` }} />
                      <span>{b?.name}: {money(m, 0)}</span>
                    </div>
                  )}
                </div>
              </div>
            )
          })}
          <p className="muted small">Past growth includes dividends reinvested. A single stock can lose much more than the whole market.</p>
        </div>
      )}
    </section>
  )
}
