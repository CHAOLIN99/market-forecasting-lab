import type { Analysis } from '../api'
import { longDate, pct } from '../format'
import { Term } from './Term'

const MIN_TRUST = 30
const RECENT_DAYS = 10

export function PatternsCard({ data }: { data: Analysis }) {
  const recentTimes = new Set(data.bars.slice(-RECENT_DAYS).map((b) => b.time))
  const recent = data.patterns.markers.filter((m) => recentTimes.has(m.time) && m.bias !== 'neutral')
  const stats = [...data.patterns.stats].sort((a, b) => b.count - a.count)

  return (
    <section className="card" aria-labelledby="patterns-title">
      <h2 id="patterns-title">
        <Term k="pattern" after=":">Candlestick patterns</Term> do they work on {data.symbol}?
      </h2>
      {recent.length > 0 ? (
        <p>
          In the last two weeks:{' '}
          {recent.map((m, i) => (
            <span key={`${m.time}-${m.key}`}>
              {i > 0 && ', '}
              <strong className={m.bias === 'bullish' ? 'up' : 'down'}>{m.name}</strong> on {longDate(m.time)}
            </span>
          ))}
          .
        </p>
      ) : (
        <p className="muted">No up/down patterns in the last two weeks.</p>
      )}
      <p className="small">
        Patterns are shapes of one to three candles that traders give names to. Most of them barely change the odds, which is why we
        check each one against this stock's normal week.
      </p>
      <details className="track">
        <summary>See every pattern and how often it worked</summary>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Pattern</th>
              <th>Traders read it as</th>
              <th>Times seen</th>
              <th>Higher a week later</th>
            </tr>
          </thead>
          <tbody>
            {stats.map((s) => {
              const few = s.count < MIN_TRUST
              const diff = s.up_rate_5d !== null && s.base_up_rate_5d !== null ? s.up_rate_5d - s.base_up_rate_5d : null
              return (
                <tr key={s.key}>
                  <td>
                    <span className="pat-name">{s.name}</span>
                    <span className="muted small block">{s.meaning}</span>
                  </td>
                  <td className={s.bias === 'bullish' ? 'up' : s.bias === 'bearish' ? 'down' : 'muted'}>
                    {s.bias === 'bullish' ? 'a sign of rising' : s.bias === 'bearish' ? 'a sign of falling' : 'indecision'}
                  </td>
                  <td>{s.count}</td>
                  <td>
                    {s.count === 0 ? (
                      <span className="muted">—</span>
                    ) : (
                      <>
                        {pct(s.up_rate_5d)}{' '}
                        {few ? (
                          <span className="muted small">(too few to trust)</span>
                        ) : diff !== null && Math.abs(diff) < 0.03 ? (
                          <span className="muted small">(same as a normal week)</span>
                        ) : (
                          <span className="muted small">(normal week: {pct(s.base_up_rate_5d)})</span>
                        )}
                      </>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        A normal week on {data.symbol} ends higher {pct(data.patterns.stats[0]?.base_up_rate_5d)} of the time. A pattern only matters if
        it clearly beats that, and has been seen often enough ({MIN_TRUST}+ times) to tell.
      </p>
      </details>
    </section>
  )
}
