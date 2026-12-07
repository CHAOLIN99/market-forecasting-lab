import { useEffect, useState } from 'react'
import { api } from './api'
import { EXAMPLES, go, useRoute, useTheme, useWatchlist } from './hooks'
import { SearchBox } from './components/SearchBox'
import { StockPage } from './pages/StockPage'
import { ComparePage } from './pages/ComparePage'
import { LearnPage } from './pages/LearnPage'

const BANNER_KEY = 'cc.banner.dismissed'

function readBannerDismissed(): boolean {
  try {
    return localStorage.getItem(BANNER_KEY) === '1'
  } catch {
    return false
  }
}

function Home({ list }: { list: string[] }) {
  useEffect(() => {
    document.title = 'Candle Compass'
  }, [])
  const extra = list.filter((s) => !EXAMPLES.some((e) => e.symbol === s))
  return (
    <div className="home">
      <h1>Understand a stock before you buy it.</h1>
      <p className="lead">
        No experience needed. Pick a company and we explain, in plain English, how its price has moved, how bumpy the ride has been,
        and what usually happened next, with an honest note on how much to trust it.
      </p>

      <div className="home-search">
        <label className="home-search-label" htmlFor="home-search">
          Which company are you curious about?
        </label>
        <SearchBox big id="home-search" onPick={(s) => go(`/stock/${s}`)} />
      </div>

      <div className="quick">
        <span className="muted">Or try one:</span>
        {EXAMPLES.map((e) => (
          <a key={e.symbol} className="btn example" href={`#/stock/${e.symbol}`}>
            {e.name} <span className="muted">{e.symbol}</span>
          </a>
        ))}
        {extra.map((s) => (
          <a key={s} className="btn example" href={`#/stock/${s}`}>
            {s}
          </a>
        ))}
      </div>

      <section aria-labelledby="how-title">
        <h2 id="how-title">How it works</h2>
        <ol className="how">
          <li>
            <span className="how-n" aria-hidden="true">1</span>
            <div>
              <strong>Pick a company</strong>
              <p className="muted small">Search by name. The short code next to it (like AAPL for Apple) is its ticker.</p>
            </div>
          </li>
          <li>
            <span className="how-n" aria-hidden="true">2</span>
            <div>
              <strong>Read "At a glance"</strong>
              <p className="muted small">Three answers at the top: how it did last year, how bumpy it is, and how often it rose in a month.</p>
            </div>
          </li>
          <li>
            <span className="how-n" aria-hidden="true">3</span>
            <div>
              <strong>Dig deeper only if you want</strong>
              <p className="muted small">The chart, risk details and track records sit below. Underlined words explain themselves when you tap them.</p>
            </div>
          </li>
        </ol>
      </section>

      <div className="home-cards">
        <a className="card link-card start" href="#/learn">
          <h2>Never invested before? Start here</h2>
          <p className="muted">A 3-minute guide: what a stock is, how to read a candle, and the few words you actually need.</p>
        </a>
        <a className="card link-card" href="#/compare">
          <h2>Compare my list</h2>
          <p className="muted">See whether the stocks you picked spread out your risk or all move together.</p>
        </a>
      </div>
    </div>
  )
}

export default function App() {
  const route = useRoute()
  const { theme, toggle } = useTheme()
  const { list, add, remove } = useWatchlist()
  const [banner, setBanner] = useState(() => !readBannerDismissed())
  const current = route.page === 'stock' ? route.symbol : null

  useEffect(() => {
    api.health().catch(() => undefined /* failures ignored: the real request reports its own error */)
  }, [])

  // "/" jumps to the search box, as on many sites; ignored while typing in a field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (e.key !== '/' || e.metaKey || e.ctrlKey || e.altKey || t.closest('input, textarea, select, [contenteditable="true"]')) return
      const input = document.querySelector<HTMLInputElement>('.topbar .search input')
      if (!input) return
      e.preventDefault()
      input.focus()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [])

  // Keep the active chip visible in the horizontal watchlist strip (nearest, never smooth).
  useEffect(() => {
    if (!current) return
    document.querySelector<HTMLElement>('.watchlist li.on')?.scrollIntoView({ inline: 'nearest', block: 'nearest' })
  }, [current, list])

  const dismissBanner = () => {
    setBanner(false)
    try {
      localStorage.setItem(BANNER_KEY, '1')
    } catch {
      /* ignore */
    }
  }

  return (
    <div className="app">
      <a className="skip" href="#main">Skip to content</a>
      <header className="topbar">
        <div className="brand-cluster">
          <a className="brand" href="#/">
            <img src={`${import.meta.env.BASE_URL}apple-touch-icon.png`} alt="" width={26} height={26} />
            <span>Candle Compass</span>
          </a>
          <button type="button" className="icon-btn theme-toggle" onClick={toggle} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
            {theme === 'dark' ? '☀' : '☾'}
          </button>
        </div>
        <SearchBox onPick={(s) => go(`/stock/${s}`)} />
        <nav className="nav" aria-label="Main">
          <a href="#/compare" className={route.page === 'compare' ? 'on' : ''} aria-current={route.page === 'compare' ? 'page' : undefined}>
            Compare my list
          </a>
          <a href="#/learn" className={route.page === 'learn' ? 'on' : ''} aria-current={route.page === 'learn' ? 'page' : undefined}>
            Learn the basics
          </a>
        </nav>
      </header>

      {banner && (
        <div className="banner" role="note">
          <span>
            <strong>For learning, not advice.</strong> Everything here describes the past. No one can promise what a stock will do next.
          </span>
          <button type="button" className="icon-btn" onClick={dismissBanner} aria-label="Dismiss">
            ✕
          </button>
        </div>
      )}

      <div className="layout">
        <aside className="watchlist" aria-label="My list">
          <h2>My list</h2>
          {list.length === 0 && <p className="muted small">Empty. Open a stock and press "Save to my list".</p>}
          <ul>
            {list.map((s) => (
              <li key={s} className={current === s ? 'on' : ''}>
                <a href={`#/stock/${s}`} aria-current={current === s ? 'page' : undefined}>
                  {s}
                </a>
                <button type="button" className="icon-btn small" onClick={() => remove(s)} aria-label={`Remove ${s} from my list`}>
                  ✕
                </button>
              </li>
            ))}
          </ul>
        </aside>

        <main id="main" className="content">
          {route.page === 'stock' && (
            <StockPage
              key={route.symbol}
              symbol={route.symbol}
              theme={theme}
              inWatchlist={list.includes(route.symbol)}
              onToggleWatch={() => (list.includes(route.symbol) ? remove(route.symbol) : add(route.symbol))}
            />
          )}
          {route.page === 'compare' && <ComparePage symbols={list} />}
          {route.page === 'learn' && <LearnPage />}
          {route.page === 'home' && <Home list={list} />}
        </main>
      </div>

      <footer className="footer">
        Educational information only, not financial advice. Odds are frequencies from past prices and do not guarantee future results.
        Investing involves risk, including loss of the money you put in.
      </footer>
    </div>
  )
}
