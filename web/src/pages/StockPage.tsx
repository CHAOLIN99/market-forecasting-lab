import { useEffect, useState } from 'react'
import { api, type Analysis } from '../api'
import type { Theme } from '../hooks'
import { longDate, money, pct } from '../format'
import { KLineChart } from '../components/KLineChart'
import { OddsCard } from '../components/OddsCard'
import { SimilarCharts } from '../components/SimilarCharts'
import { Readings } from '../components/Readings'
import { RiskCard } from '../components/RiskCard'
import { PatternsCard } from '../components/PatternsCard'
import { ModelCard } from '../components/ModelCard'
import { AtAGlance } from '../components/AtAGlance'
import { Term } from '../components/Term'

// Analyses are cached for the session so switching between watchlist stocks is instant.
const cache = new Map<string, Analysis>()

type State = { status: 'loading' } | { status: 'error'; message: string } | { status: 'ok'; data: Analysis }

export function StockPage({
  symbol,
  theme,
  inWatchlist,
  onToggleWatch,
}: {
  symbol: string
  theme: Theme
  inWatchlist: boolean
  onToggleWatch: () => void
}) {
  const [state, setState] = useState<State>(() => {
    const hit = cache.get(symbol)
    return hit ? { status: 'ok', data: hit } : { status: 'loading' }
  })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const hit = cache.get(symbol)
    if (hit) {
      setState({ status: 'ok', data: hit })
      return
    }
    setState({ status: 'loading' })
    const ctrl = new AbortController()
    api
      .analyze(symbol, ctrl.signal)
      .then((data) => {
        cache.set(symbol, data)
        setState({ status: 'ok', data })
      })
      .catch((e: Error) => {
        if (e.name !== 'AbortError') setState({ status: 'error', message: e.message })
      })
    return () => ctrl.abort()
  }, [symbol, attempt])

  useEffect(() => {
    document.title = `${symbol} · Candle Compass`
  }, [symbol])

  if (state.status === 'loading') {
    return (
      <div className="page-state" role="status">
        <div className="spinner" aria-hidden="true" />
        <p>Reading {symbol}'s chart and searching its history…</p>
      </div>
    )
  }
  if (state.status === 'error') {
    return (
      <div className="page-state error" role="alert">
        <h2>Couldn't load {symbol}</h2>
        <p>{state.message}</p>
        <p className="muted">Not sure of the ticker? Search by company name in the box at the top.</p>
        <div className="page-actions">
          <button type="button" className="btn primary" onClick={() => setAttempt((a) => a + 1)}>
            Try again
          </button>
          <a className="btn" href="#/">Back to start</a>
        </div>
      </div>
    )
  }

  const d = state.data
  // A working model forecast is the main result; a status note ("not deployed yet") is not, so it goes last.
  const modelActive = d.model.status === 'ok'
  return (
    <div className="stock">
      <header className="stock-head">
        <div>
          <h1>
            {d.name} <span className="ticker">{d.symbol}</span>
          </h1>
          <p className="price-line">
            <span className="price">{money(d.last_close)}</span>
            <span className="muted">
              per <Term k="share">share</Term>
            </span>
            {d.change_1d !== null && (
              <span className={d.change_1d >= 0 ? 'up' : 'down'}>{pct(d.change_1d, 2, true)} on the last trading day</span>
            )}
            <span className="muted">Close of {longDate(d.as_of)}</span>
          </p>
        </div>
        <button
          type="button"
          className={`btn ${inWatchlist ? '' : 'primary'}`}
          aria-pressed={inWatchlist}
          title={inWatchlist ? 'Click to remove it from your list' : undefined}
          onClick={onToggleWatch}
        >
          {inWatchlist ? '★ Saved to my list' : '☆ Save to my list'}
        </button>
      </header>

      <AtAGlance data={d} />
      <KLineChart data={d} theme={theme} />
      {modelActive && <ModelCard data={d} />}
      <div className="grid-2">
        <OddsCard data={d} />
        <div className="stack">
          <Readings data={d} />
          <RiskCard data={d} />
        </div>
      </div>
      <SimilarCharts data={d} />
      <PatternsCard data={d} />
      {!modelActive && <ModelCard data={d} />}
      <p className="muted small source">
        {d.data_source} History since {longDate(d.history_start)} ({d.history_days.toLocaleString()} trading days).
      </p>
    </div>
  )
}
