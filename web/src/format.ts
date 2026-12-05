export const pct = (x: number | null | undefined, digits = 0, signed = false): string => {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—'
  const v = (x * 100).toFixed(digits)
  return `${signed && x > 0 ? '+' : ''}${v}%`
}

export const money = (x: number | null | undefined, digits = 2): string => {
  if (x === null || x === undefined || !Number.isFinite(x)) return '—'
  return x.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: digits, minimumFractionDigits: digits })
}

export const monthYear = (iso: string): string => {
  const d = new Date(`${iso}T00:00:00`)
  return d.toLocaleDateString('en-US', { month: 'short', year: 'numeric' })
}

export const longDate = (iso: string): string => {
  const d = new Date(`${iso}T00:00:00`)
  return d.toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })
}
