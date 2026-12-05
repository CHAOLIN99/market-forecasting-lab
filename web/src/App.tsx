import { useEffect, useState } from 'react'
import { go, useRoute, useTheme, useWatchlist } from './hooks'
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
  return (
    <div className="home">
      <h1>Understand a stock before you buy it.</h1>
      <p className="lead">
        Pick any company. We read its candlestick chart in plain English, show how risky it has been, and tell you how often charts like
        today's went up or down afterward, along with an honest check of whether those odds have been any good.
      </p>
      {list.length > 0 && (
        <div className="quick">
          <span className="muted">Start with one from your list:</span>
          {list.map((s) => (
            <a key={s} className="btn" href={`#/stock/${s}`}>
              {s}
            </a>
          ))}
        </div>
      )}
      <div className="home-cards">
        <a className="card link-card" href="#/learn">
          <h2>New to this?</h2>
          <p className="muted">Learn to read a candlestick and the handful of terms you actually need.</p>
        </a>
        <a className="card link-card" href="#/compare">
          <h2>Check your mix</h2>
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
        <a className="brand" href="#/">
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} alt="" width={26} height={26} />
          <span>Candle Compass</span>
        </a>
        <SearchBox onPick={(s) => go(`/stock/${s}`)} />
        <nav className="nav" aria-label="Main">
          <a href="#/compare" className={route.page === 'compare' ? 'on' : ''}>My list together</a>
          <a href="#/learn" className={route.page === 'learn' ? 'on' : ''}>Learn</a>
          <button type="button" className="icon-btn" onClick={toggle} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
            {theme === 'dark' ? '☀' : '☾'}
          </button>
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
          {list.length === 0 && <p className="muted small">Search above to add stocks.</p>}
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
