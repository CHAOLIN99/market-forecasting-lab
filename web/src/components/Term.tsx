import { useId, useState, type ReactNode } from 'react'
import { GLOSSARY } from '../glossary'

// A word with a dotted underline that explains itself on hover, focus, or tap.
// `after` keeps trailing punctuation on the same line as the word (outside the button).
export function Term({ k, children, after }: { k: string; children?: ReactNode; after?: string }) {
  const entry = GLOSSARY[k]
  const [open, setOpen] = useState(false)
  const id = useId()
  if (!entry) return <>{children}{after}</>
  return (
    <span
      className={after !== undefined ? 'term term-glue' : 'term'}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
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
      {after}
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
