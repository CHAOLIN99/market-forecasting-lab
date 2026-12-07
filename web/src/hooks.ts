import { useCallback, useEffect, useState } from 'react'

/** True once `active` has stayed true for `ms`; resets when `active` goes false. */
export function useSlow(active: boolean, ms = 4000): boolean {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    if (!active) {
      setSlow(false)
      return
    }
    const t = window.setTimeout(() => setSlow(true), ms)
    return () => window.clearTimeout(t)
  }, [active, ms])
  return slow
}

const WATCHLIST_KEY = 'cc.watchlist.v1'
// Well-known names a first-time visitor can recognise; also the starting watchlist.
export const EXAMPLES = [
  { symbol: 'SPY', name: 'S&P 500 fund' },
  { symbol: 'AAPL', name: 'Apple' },
  { symbol: 'MSFT', name: 'Microsoft' },
  { symbol: 'NVDA', name: 'Nvidia' },
]
const DEFAULT_WATCHLIST = EXAMPLES.map((e) => e.symbol)

function readList(): string[] {
  try {
    const raw = localStorage.getItem(WATCHLIST_KEY)
    if (!raw) return DEFAULT_WATCHLIST
    const parsed = JSON.parse(raw)
    if (Array.isArray(parsed) && parsed.every((s) => typeof s === 'string')) return parsed.slice(0, 30)
  } catch {
    /* storage blocked or corrupt: fall back to defaults */
  }
  return DEFAULT_WATCHLIST
}

export function useWatchlist() {
  const [list, setList] = useState<string[]>(readList)
  useEffect(() => {
    try {
      localStorage.setItem(WATCHLIST_KEY, JSON.stringify(list))
    } catch {
      /* ignore */
    }
  }, [list])
  const add = useCallback((s: string) => setList((l) => (l.includes(s) ? l : [...l, s].slice(0, 30))), [])
  const remove = useCallback((s: string) => setList((l) => l.filter((x) => x !== s)), [])
  return { list, add, remove }
}

export type Route = { page: 'stock'; symbol: string } | { page: 'compare' } | { page: 'learn' } | { page: 'home' }

function parseHash(): Route {
  const h = window.location.hash.replace(/^#\/?/, '')
  const [page, arg] = h.split('/')
  if (page === 'stock' && arg) {
    try {
      return { page: 'stock', symbol: decodeURIComponent(arg).toUpperCase() }
    } catch {
      return { page: 'home' } // malformed escape in the URL
    }
  }
  if (page === 'compare') return { page: 'compare' }
  if (page === 'learn') return { page: 'learn' }
  return { page: 'home' }
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(parseHash)
  useEffect(() => {
    const on = () => setRoute(parseHash())
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return route
}

export const go = (path: string) => {
  window.location.hash = path
}

export function jump(id: string) {
  const el = document.getElementById(id)
  if (!el) return
  const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
}

export type Theme = 'light' | 'dark'
const THEME_KEY = 'cc.theme'

export function useTheme() {
  const prefers = () => (window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')
  const [theme, setTheme] = useState<Theme>(() => {
    let initial: Theme = prefers()
    try {
      const saved = localStorage.getItem(THEME_KEY)
      if (saved === 'light' || saved === 'dark') initial = saved
    } catch {
      /* ignore */
    }
    document.documentElement.dataset.theme = initial
    return initial
  })
  const toggle = useCallback(() => {
    const next: Theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
    // Set before React re-renders: the chart reads CSS variables while rendering.
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem(THEME_KEY, next)
    } catch {
      /* ignore */
    }
    setTheme(next)
  }, [])
  return { theme, toggle }
}
