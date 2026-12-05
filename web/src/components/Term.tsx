import { useId, useState, type ReactNode } from 'react'
import { GLOSSARY } from '../glossary'

// A word with a dotted underline that explains itself on hover, focus, or tap.
export function Term({ k, children }: { k: string; children?: ReactNode }) {
  const entry = GLOSSARY[k]
  const [open, setOpen] = useState(false)
  const id = useId()
  if (!entry) return <>{children}</>
  return (
    <span className="term" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button
        type="button"
        className="term-trigger"
        aria-describedby={open ? id : undefined}
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}
      >
        {children ?? entry.term}
      </button>
      {open && (
        <span role="tooltip" id={id} className="term-pop">
          <strong>{entry.term}</strong>
          <span>{entry.short}</span>
          {entry.long && <span className="term-long">{entry.long}</span>}
        </span>
      )}
    </span>
  )
}
