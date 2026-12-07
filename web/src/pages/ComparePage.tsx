import { useEffect, useState } from 'react'
import { api, type Comparison } from '../api'
import { pct } from '../format'
import { useSlow } from '../hooks'
import { Term } from '../components/Term'

function corrColor(v: number | null): string {
  if (v === null) return 'transparent'
  // blue for negative, neutral at 0, warm for positive
  const a = Math.min(Math.abs(v), 1)
  return v >= 0 ? `color-mix(in srgb, var(--warm) ${Math.round(a * 85)}%, transparent)` : `color-mix(in srgb, var(--cool) ${Math.round(a * 85)}%, transparent)`
}

export function ComparePage({ symbols }: { symbols: string[] }) {
  const picks = symbols.slice(0, 10)
  const key = picks.join(',')
  const [state, setState] = useState<{ status: 'loading' | 'error' | 'ok'; data?: Comparison; message?: string }>({ status: 'loading' })
  const waking = useSlow(state.status === 'loading' && picks.length >= 2)

  useEffect(() => {
    document.title = 'Compare my list · Candle Compass'
    const list = key ? key.split(',') : []
    if (list.length < 2) return
    setState({ status: 'loading' })
    const ctrl = new AbortController()
    api
      .compare(list, ctrl.signal)
      .then((data) => setState({ status: 'ok', data }))
      .catch((e: Error) => {
        if (e.name !== 'AbortError') setState({ status: 'error', message: e.message })
      })
    return () => ctrl.abort()
  }, [key])

  if (picks.length < 2) {
    return (
      <div className="page-state">
        <h2>Add at least two stocks to your list</h2>
        <p className="muted">Then come back here to see how they move together.</p>
      </div>
    )
  }
  if (state.status === 'loading') {
    return (
      <div className="page-state" role="status">
        <div className="spinner" aria-hidden="true" />
        <p>Comparing {picks.join(', ')}…</p>
        {waking && (
          <p className="muted">
            This is taking longer than usual. If nobody has used the site for a while, the server is waking up, which can
            take up to a minute. The page will load by itself.
          </p>
        )}
      </div>
    )
  }
  if (state.status === 'error' || !state.data) {
    return (
      <div className="page-state error" role="alert">
        <h2>Couldn't compare your list</h2>
        <p>{state.message}</p>
      </div>
    )
  }
  const d = state.data
  if (!d.available || !d.correlation || !d.volatility) {
    return (
      <div className="page-state">
        <h2>Not enough shared history</h2>
        <p className="muted">These stocks need at least three months of overlapping prices.</p>
      </div>
    )
  }
  const avgCorr = d.average_correlation
  const reduction = d.average_volatility && d.equal_weight_volatility ? 1 - d.equal_weight_volatility / d.average_volatility : null

  return (
    <div className="stock">
      <header className="stock-head">
        <div>
          <h1>Compare my list</h1>
          <p className="muted">How your picks moved together over the past year ({d.days} trading days).</p>
        </div>
      </header>
      <div className="grid-2">
        <section className="card">
          <h2>
            <Term k="diversification">Diversification</Term> check
          </h2>
          <p className="big-sentence">
            Splitting money equally across these {d.symbols.length} would have swung{' '}
            <strong>{pct(d.equal_weight_volatility)}</strong> a year, compared with <strong>{pct(d.average_volatility)}</strong> for a typical
            single pick{reduction !== null && <>: about <strong className="up">{pct(reduction)}</strong> smoother</>}.
          </p>
          {avgCorr != null && <p>
            Average <Term k="correlation" after=":">correlation</Term> <strong>{avgCorr.toFixed(2)}</strong>.{' '}
            {avgCorr > 0.6
              ? 'Your picks tend to move together, so they give less protection from each other. Consider adding something different (another industry, or a broad index fund).'
              : avgCorr > 0.3
                ? 'Your picks move together somewhat. There is some diversification benefit.'
                : 'Your picks move fairly independently, which spreads out the risk.'}
          </p>}
          {d.missing.length > 0 && <p className="muted small">Skipped (no data): {d.missing.join(', ')}</p>}
        </section>
        <section className="card">
          <h2>
            <Term k="volatility">Yearly swings</Term> per stock
          </h2>
          <ul className="vol-list">
            {d.symbols.map((s, i) => (
              <li key={s}>
                <a href={`#/stock/${s}`}>{s}</a>
                <div className="vol-bar">
                  <div style={{ width: `${Math.min((d.volatility?.[i] ?? 0) * 100, 100)}%` }} />
                </div>
                <span>{pct(d.volatility?.[i])}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>
      <section className="card">
        <h2>Who moves with whom</h2>
        <p className="muted">1.00 = always move together, 0 = unrelated, negative = tend to move opposite.</p>
        <div className="table-wrap">
          <table className="heat">
            <thead>
              <tr>
                <th />
                {d.symbols.map((s) => (
                  <th key={s} scope="col">{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.symbols.map((row, i) => (
                <tr key={row}>
                  <th scope="row">{row}</th>
                  {d.correlation!.map((r) => r[i]).map((v, j) => (
                    <td key={j} style={{ background: i === j ? 'var(--surface-2)' : corrColor(v) }}>
                      {v === null ? '—' : v.toFixed(2)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
