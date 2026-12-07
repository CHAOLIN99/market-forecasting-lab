import type { Analysis } from '../api'
import { pct } from '../format'
import { Term } from './Term'
import { TestCheckLine } from './TestCheckLine'

type Source = 'model' | 'similar' | 'normal'

// The one-month figure the detailed cards lead with, under the same rules: the model only when it passed
// its test, similar-chart odds only when their track record passed, otherwise the normal odds.
function monthOdds(d: Analysis): { prob: number | null; normal: number | null; source: Source } {
  const normal = d.normal_odds['1m'].prob_up
  const mh = d.model.status === 'ok' ? d.model.horizons['1m'] : undefined
  if (mh?.passed && mh.prob_up !== null) return { prob: mh.prob_up, normal, source: 'model' }
  const sim = d.similar_odds.available ? d.similar_odds.horizons?.['1m'] : undefined
  if (d.track_record?.['1m']?.passed && sim?.available && sim.prob_up !== undefined) {
    return { prob: sim.prob_up, normal, source: 'similar' }
  }
  return { prob: normal, normal, source: 'normal' }
}

function jump(id: string) {
  const el = document.getElementById(id)
  if (!el) return
  const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
}

function More({ to, children }: { to: string; children: string }) {
  return (
    <button type="button" className="glance-more" onClick={() => jump(to)}>
      {children} ↓
    </button>
  )
}

export function AtAGlance({ data }: { data: Analysis }) {
  const r = data.risk
  const b = r.benchmark
  const own = r.growth_of_1000['1y']
  const bench = b && b.symbol !== data.symbol ? b.growth_of_1000['1y'] : undefined
  const ratio = b && b.symbol !== data.symbol ? b.vol_ratio : null
  const odds = monthOdds(data)

  return (
    <section className="glance" aria-labelledby="glance-title">
      <h2 id="glance-title" className="glance-title">At a glance</h2>
      <div className="glance-grid">
        <div className="glance-tile">
          <h3>Past 12 months</h3>
          {own !== undefined ? (
            <>
              <p className={`glance-big ${own >= 1000 ? 'up' : 'down'}`}>{pct(own / 1000 - 1, 0, true)}</p>
              <p className="small">
                $1,000 invested a year ago would be worth about ${Math.round(own).toLocaleString()} now
                {bench !== undefined && b && (
                  <>
                    {' '}(the <Term k="sp500">{b.name}</Term>: {pct(bench / 1000 - 1, 0, true)})
                  </>
                )}
                .
              </p>
            </>
          ) : (
            <p className="small muted">Less than a year of price history.</p>
          )}
          <More to="risk-title">See longer periods</More>
        </div>

        <div className="glance-tile">
          <h3>How bumpy is the ride?</h3>
          <p className="glance-big">{r.level}</p>
          <p className="small">
            {ratio !== null && b && <>Swings about {ratio.toFixed(1)}× as much as the <Term k="sp500">{b.name}</Term>. </>}
            {r.max_drawdown_5y !== null && <>At its worst in the last 5 years it fell {pct(Math.abs(r.max_drawdown_5y))} from a peak.</>}
          </p>
          <More to="risk-title">See the risk details</More>
        </div>

        <div className="glance-tile">
          <h3>Higher a month later?</h3>
          <p className="glance-big">{pct(odds.prob)}</p>
          <p className="small">
            {odds.source === 'model' && (
              <>Our model, which passed its accuracy test, gives this chance of a higher price in a month. Normally: {pct(odds.normal)}.</>
            )}
            {odds.source === 'similar' && (
              <>Of past charts that looked like today's, this many ended higher a month later. Normally: {pct(odds.normal)}. This held up in testing.</>
            )}
            {odds.source === 'normal' && (
              <>
                {data.normal_odds['1m'].source === 'blend'
                  ? 'How often it was higher a month later over the last 10 years, blended with similar large stocks'
                  : 'How often it was higher a month later in the past'}{' '}
                (its <Term k="normal_odds">normal odds</Term>). Today's chart doesn't reliably change that.
              </>
            )}
          </p>
          {odds.source === 'normal' && data.normal_odds['1m'].test_check && (
            <TestCheckLine check={data.normal_odds['1m'].test_check} />
          )}
          <More to="odds-title">See how we know</More>
        </div>
      </div>
      <p className="small muted glance-note">All of this describes the past. It is not a promise or a tip to buy or sell.</p>
    </section>
  )
}
