import { useState } from 'react'
import type { Analysis, HorizonKey, ModelHorizon, ReliabilityBin } from '../api'
import { longDate, pct } from '../format'
import { Term } from './Term'

function SplitBar({ up }: { up: number }) {
  const upPct = Math.round(up * 100)
  return (
    <div className="split-wrap" role="img" aria-label={`${upPct}% chance higher, ${100 - upPct}% chance lower`}>
      <div className="split-labels">
        <span className="up">▲ Up {upPct}%</span>
        <span className="down">Down {100 - upPct}% ▼</span>
      </div>
      <div className="split">
        <div className="split-up" style={{ width: `${upPct}%` }} />
        <div className="split-down" style={{ width: `${100 - upPct}%` }} />
      </div>
    </div>
  )
}

function Reliability({ bins, who }: { bins: ReliabilityBin[]; who: string }) {
  return (
    <div className="rel">
      {bins.map((b) => (
        <div className="rel-row" key={b.from}>
          <span className="rel-label">
            said {pct(b.from)}–{pct(b.to)}
          </span>
          <div className="rel-track" aria-hidden="true">
            <div className="rel-fill" style={{ width: `${b.actual_up * 100}%` }} />
            <div className="rel-pred" style={{ left: `${b.avg_pred * 100}%` }} />
          </div>
          <span className="rel-val">
            {pct(b.actual_up)} went up <span className="muted small">({b.count.toLocaleString()})</span>
          </span>
        </div>
      ))}
      <div className="odds-legend">
        <span><i className="dot up-bg" /> share that actually went up</span>
        <span><i className="tick" /> what {who} said on average</span>
      </div>
    </div>
  )
}

function failedReasons(h: ModelHorizon): string[] {
  if (!h.tested) return ['there were too few finished cases to test it fairly']
  const out: string[] = []
  if (!h.checks.beats_normal_brier || !h.checks.beats_normal_log_loss) out.push('it was not more accurate than the normal odds')
  if (!h.checks.calibrated) out.push('its percentages did not match how often stocks actually went up')
  if (!h.checks.robust_across_months && out.length === 0) out.push('its edge was not consistent from month to month')
  return out
}

export function ModelCard({ data }: { data: Analysis }) {
  const [hk, setHk] = useState<HorizonKey>('1m')
  const m = data.model
  const label = data.horizons.find((x) => x.key === hk)?.label ?? hk

  if (m.status === 'not_deployed') {
    return (
      <section className="card model-card" aria-labelledby="model-title">
        <h2 id="model-title">Model forecast</h2>
        <p className="muted">
          Our trained forecast model isn't switched on yet. Until it is, the odds on this page come from this stock's own history and
          from past charts that looked like today's.
        </p>
      </section>
    )
  }
  if (m.status !== 'ok') {
    return (
      <section className="card model-card" aria-labelledby="model-title">
        <h2 id="model-title">Model forecast</h2>
        <p className="muted">
          {m.message}
          {m.status === 'not_covered' && ' The odds on this page come from similar past charts of this stock, with their own track record.'}
        </p>
      </section>
    )
  }

  const h = m.horizons[hk]
  const shown = h.passed && h.prob_up !== null ? h.prob_up : h.normal_odds
  const t = h.test
  const reasons = failedReasons(h)

  return (
    <section className="card model-card" aria-labelledby="model-title">
      <div className="card-head">
        <h2 id="model-title">
          Higher or lower in {label}?{' '}
          <span className="sub">{h.passed ? 'model forecast' : <><Term k="normal_odds">normal odds</Term> shown</>}</span>
        </h2>
        <div className="segmented" role="group" aria-label="Time horizon">
          {data.horizons.map((x) => (
            <button key={x.key} type="button" className={hk === x.key ? 'on' : ''} aria-pressed={hk === x.key} onClick={() => setHk(x.key)}>
              {x.label}
              {m.horizons[x.key].passed && <span className="badge" title="Model passed its test">✓</span>}
            </button>
          ))}
        </div>
      </div>

      <SplitBar up={shown} />

      {h.passed ? (
        <p>
          The model gives <strong className="up">{pct(h.prob_up)}</strong> for higher and <strong className="down">{pct(h.prob_down)}</strong>{' '}
          for lower in {label}. This stock's <Term k="normal_odds">normal odds</Term> are {pct(h.normal_odds)}.
        </p>
      ) : (
        <div className="verdict warn" role="note">
          <strong>The model didn't earn its place for {label}</strong>
          <span>
            {h.tested ? 'On' : 'For'} test data it had never seen ({t ? `${t.windows.toLocaleString()} cases, ` : ''}through {longDate(m.trained.test_last_date)}),{' '}
            {reasons.join(' and ') || 'it did not pass every check'}. So we show this stock's normal odds instead:{' '}
            {pct(h.normal_odds)}, from how often it was higher after {label} over the last 10 years, blended with the average of the
            stocks the model covers (as of {longDate(m.trained.normal_odds_pooled_as_of)}).
          </span>
        </div>
      )}

      {h.range_passed && (
        <p className="range-line">
          <Term k="likely_range">Likely range</Term> in {label}: <strong className="down">{pct(h.range.p10, 0, true)}</strong> to{' '}
          <strong className="up">{pct(h.range.p90, 0, true)}</strong> (in testing, {t ? pct(t.range_coverage) : 'about 80%'} of cases landed inside a range like this).
        </p>
      )}
      {m.volatility_passed && (
        <p className="range-line">
          <Term k="volatility">Expected swings</Term> next month: <strong>{pct(m.next_month_volatility)}</strong> a year, vs{' '}
          {pct(m.past_year_volatility)} over the past year
          {m.next_month_volatility > m.past_year_volatility * 1.15
            ? ': bumpier than usual.'
            : m.next_month_volatility < m.past_year_volatility * 0.85
              ? ': calmer than usual.'
              : ': about usual.'}
        </p>
      )}

      {t && (
        <details className="track">
          <summary>
            Can I trust these percentages? <span className="muted">(test results)</span>
          </summary>
          <p className="muted">
            The model was trained on {m.trained.tickers} stocks and funds through {longDate(m.trained.train_end)}, tuned on data through{' '}
            {longDate(m.trained.val_end)}, then tested once on everything after.{' '}
            {h.passed
              ? `When it said a given percentage for ${label}, this is how often the stock actually went up:`
              : `It failed that test for ${label}, so its percentages are not shown above. For the record, this is how its rejected percentages compared with what happened:`}
          </p>
          <Reliability bins={t.reliability} who="the model" />
          <dl className="stats">
            <div>
              <dt>Right direction: model</dt>
              <dd>{pct(t.accuracy)}</dd>
            </div>
            <div>
              <dt>Right direction: normal odds</dt>
              <dd>{pct(t.normal_accuracy)}</dd>
            </div>
            <div>
              <dt><Term k="brier">Accuracy score</Term> (lower is better)</dt>
              <dd>
                {t.brier_model.toFixed(4)} <span className="muted">vs {t.brier_normal.toFixed(4)} normal odds</span>
              </dd>
            </div>
            <div>
              <dt>Better than normal odds in</dt>
              <dd>
                {pct(t.win_share)} <span className="muted">of resampled test months</span>
              </dd>
            </div>
          </dl>
          <p className="muted">
            The normal odds have a track record too. On the same test data, when they said a given percentage for {label}, this is how
            often the stock went up (<Term k="calibration">calibration error</Term> {pct(t.normal_ece, 1)}):
          </p>
          <Reliability bins={t.normal_reliability} who="the normal odds" />
        </details>
      )}
      <p className="muted small">
        Probabilities, not promises: even 60% means 4 in 10 similar cases went the other way. You make the decision.
      </p>
    </section>
  )
}
