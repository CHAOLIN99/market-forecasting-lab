import { useEffect, useId, useRef, useState } from 'react'
import { api, type SearchHit } from '../api'

// Type a company name or ticker; pick a result to open it.
export function SearchBox({ onPick, big = false, id }: { onPick: (symbol: string) => void; big?: boolean; id?: string }) {
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<SearchHit[]>([])
  const [active, setActive] = useState(0)
  const [open, setOpen] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [searching, setSearching] = useState(false)
  const listId = useId()
  const boxRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const query = q.trim()
    if (query.length < 1) {
      setHits([])
      setError(null)
      setSearching(false)
      return
    }
    setSearching(true)
    const ctrl = new AbortController()
    const timer = window.setTimeout(() => {
      api
        .search(query, ctrl.signal)
        .then((r) => {
          setHits(r.results)
          setActive(0)
          setError(r.results.length ? null : 'Nothing found. Check the spelling, or try the company name (for example "Coca-Cola").')
          setSearching(false)
        })
        .catch((e: Error) => {
          if (e.name !== 'AbortError') {
            setError(e.message)
            setSearching(false)
          }
        })
    }, 250)
    return () => {
      ctrl.abort()
      window.clearTimeout(timer)
    }
  }, [q])

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  const pick = (symbol: string) => {
    onPick(symbol.toUpperCase())
    setQ('')
    setHits([])
    setOpen(false)
  }

  return (
    <div className={`search ${big ? 'search-big' : ''}`} ref={boxRef}>
      <input
        id={id}
        type="search"
        placeholder={big ? 'Company name, like Apple' : 'Search a company or ticker (press /)'}
        aria-label={id ? undefined : 'Search a company or ticker'}
        aria-keyshortcuts={big ? undefined : '/'}
        value={q}
        onChange={(e) => {
          setQ(e.target.value)
          setHits([]) // results belong to the previous text; never let Enter pick one of them
          setOpen(true)
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') {
            e.preventDefault()
            setActive((a) => Math.min(a + 1, hits.length - 1))
          } else if (e.key === 'ArrowUp') {
            e.preventDefault()
            setActive((a) => Math.max(a - 1, 0))
          } else if (e.key === 'Enter') {
            if (hits[active]) pick(hits[active].symbol)
            else if (/^[A-Za-z0-9.-]{1,10}$/.test(q.trim())) pick(q.trim())
          } else if (e.key === 'Escape') {
            setOpen(false)
          }
        }}
        role="combobox"
        aria-expanded={open && hits.length > 0}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={open && hits[active] ? `${listId}-${active}` : undefined}
      />
      {open && hits.length === 0 && (searching || error) && (
        <div className="search-results search-msg" role="status">
          {searching ? 'Searching…' : error}
        </div>
      )}
      {open && hits.length > 0 && (
        <ul className="search-results" id={listId} role="listbox">
          {hits.map((h, i) => (
            <li
              key={h.symbol}
              id={`${listId}-${i}`}
              role="option"
              aria-selected={i === active}
              className={i === active ? 'active' : ''}
              onMouseDown={(e) => {
                e.preventDefault()
                pick(h.symbol)
              }}
              onMouseEnter={() => setActive(i)}
            >
              <span className="sym">{h.symbol}</span>
              <span className="nm">{h.name}</span>
              <span className="ex">{h.kind === 'ETF' ? 'Fund' : h.exchange}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
