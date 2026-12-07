import { useState } from 'react'
import type { Analysis, HorizonKey, Range, TrackHorizon } from '../api'
import { pct, longDate } from '../format'
import { Term } from './Term'
import { TestCheckLine } from './TestCheckLine'

function verdict(tr: TrackHorizon | undefined): { tone: 'ok' | 'warn'; text: string } {
  if (!tr || !tr.available || tr.skill === null || tr.skill === undefined) {
    return { tone: 'warn', text: 'Not enough history to test these odds yet, so the normal odds are shown as the main figure.' }
  }
  if (tr.passed) {
    return {
      tone: 'ok',
      text: `Tested on ${tr.n} past dates: these odds were more accurate than simply using how often this stock rose before, and the edge held up month after month. Still a small edge: expect to be wrong often.`,
    }
  }
  if (tr.skill > 0) {
    return {
      tone: 'warn',
      text: `Tested on ${tr.n} past dates: these odds were slightly more accurate than simply using how often this stock rose before, but the edge didn't hold up month after month, so it could be luck. The normal odds are the main figure.`,
    }
  }
  return {
    tone: 'warn',
    text: `Tested on ${tr.n} past dates: these odds were not more accurate than simply using how often this stock rose before, so the normal odds are the main figure. The chart shape alone doesn't tell you much here.`,
  }
}

function OddsBar({ prob, normal }: { prob: number; normal: number | null }) {
  return (
    <div className="odds-bar" aria-hidden="true">
      <div className="odds-up" style={{ width: `${prob * 100}%` }} />
      <div className="odds-down" style={{ width: `${(1 - prob) * 100}%` }} />
      {normal !== null && <div className="odds-normal" style={{ left: `${normal * 100}%` }} title="Normal odds" />}
    </div>
  )
}

function RangeBar({ range, normal }: { range: Range; normal: Range }) {
  const vals = [range.p10, range.p90, normal.p10, normal.p90, 0].filter((v): v is number => v !== null)
  const lo = Math.min(...vals)
  const hi = Math.max(...vals)
  const span = hi - lo || 1
  const x = (v: number) => `${((v - lo) / span) * 100}%`
  if (range.p10 === null || range.p90 === null || range.p50 === null) return null
  return (
    <div className="range-bar" aria-hidden="true">
      {normal.p10 !== null && normal.p90 !== null && (
        <div className="range-normal" style={{ left: x(normal.p10), width: `calc(${x(normal.p90)} - ${x(normal.p10)})` }} />
      )}
      <div className="range-sim" style={{ left: x(range.p10), width: `calc(${x(range.p90)} - ${x(range.p10)})` }} />
      <div className="range-mid" style={{ left: x(range.p50) }} />
      <div className="range-zero" style={{ left: x(0) }} />
    </div>
  )
}

export function OddsCard({ data }: { data: Analysis }) {
  const [h, setH] = useState<HorizonKey>('1m')
  const label = data.horizons.find((x) => x.key === h)?.label ?? h
  const normal = data.normal_odds[h]
  const sim = data.similar_odds.available ? data.similar_odds.horizons?.[h] : undefined
  const tr = data.track_record?.[h]
  const v = verdict(tr)
  // Similar-chart odds lead only when their track record passed; otherwise the normal odds lead.
  const lead = tr?.passed === true
  const verdictBox = (
    <div className={`verdict ${v.tone}`} role="note">
      <strong>{v.tone === 'ok' ? 'Some evidence' : 'Weak evidence'}</strong>
      <span>{v.text}</span>
    </div>
  )

  return (
    <section className="card odds-card" aria-labelledby="odds-title">
      <div className="card-head">
        <h2 id="odds-title">
          What happened after <Term k="similar_charts">similar charts</Term>
        </h2>
        <div className="segmented" role="group" aria-label="Time horizon">
          {data.horizons.map((x) => (
            <button key={x.key} type="button" className={h === x.key ? 'on' : ''} aria-pressed={h === x.key} onClick={() => setH(x.key)}>
              {x.label}
            </button>
          ))}
        </div>
      </div>
      <p className="muted small">
        Not a prediction. We find the past moments when this stock's chart looked most like today's and count how often the price was
        higher afterward.
      </p>

      {sim && sim.available && sim.prob_up !== undefined ? (
        <>
          {lead || normal.prob_up === null ? (
            <div className="odds-headline">
              <div className="big">
                <span className={sim.prob_up >= 0.55 ? 'up' : sim.prob_up <= 0.45 ? 'down' : ''}>{pct(sim.prob_up)}</span>
                <span className="big-label">
                  chance of being higher in {label}
                  <br />
                  <span className="muted">
                    {sim.ups} of the {sim.n} most similar past charts went up
                  </span>
                </span>
              </div>
              <div className="compare-normal">
                <span className="muted">
                  <Term k="normal_odds">Normal odds</Term> for this stock
                </span>
                <strong>{pct(normal.prob_up)}</strong>
                {normal.prob_up !== null && (
                  <span className={`delta ${Math.abs(sim.prob_up - normal.prob_up) < 0.02 ? 'muted' : sim.prob_up > normal.prob_up ? 'up' : 'down'}`}>
                    {Math.abs(sim.prob_up - normal.prob_up) < 0.02
                      ? 'about the same'
                      : `${Math.round(Math.abs(sim.prob_up - normal.prob_up) * 100)} points ${sim.prob_up > normal.prob_up ? 'above' : 'below'} normal`}
                  </span>
                )}
              </div>
            </div>
          ) : (
            <div className="odds-headline">
              <div className="big">
                <span>{pct(normal.prob_up)}</span>
                <span className="big-label">
                  chance of being higher in {label}: this stock's <Term k="normal_odds">normal odds</Term>
                  <br />
                  <span className="muted">
                    {normal.source === 'blend'
                      ? `how often it was higher after ${label} over the last 10 years, blended with the average of the stocks our model covers`
                      : `how often it was higher after ${label} across its price history (up to 25 years)`}
                  </span>
                </span>
              </div>
              <div className="compare-normal">
                <span className="muted">Similar charts said</span>
                <strong>{pct(sim.prob_up)}</strong>
                <span className="delta muted">
                  {sim.ups} of {sim.n} went up; not reliable here
                </span>
              </div>
            </div>
          )}
          {normal.test_check && <TestCheckLine check={normal.test_check} />}
          <OddsBar prob={lead || normal.prob_up === null ? sim.prob_up : normal.prob_up} normal={lead ? normal.prob_up : null} />
          <div className="odds-legend">
            <span><i className="dot up-bg" /> higher</span>
            <span><i className="dot down-bg" /> lower</span>
            {lead && <span><i className="tick" /> normal odds</span>}
          </div>
          {verdictBox}

          {sim.range && (
            <div className="range-block">
              <h3>
                <Term k="likely_range">Likely range</Term> after {label}
              </h3>
              <p>
                8 in 10 similar cases ended between <strong className="down">{pct(sim.range.p10, 0, true)}</strong> and{' '}
                <strong className="up">{pct(sim.range.p90, 0, true)}</strong>. The middle case was{' '}
                <strong>{pct(sim.range.p50, 1, true)}</strong>.
              </p>
              <RangeBar range={sim.range} normal={normal.range} />
              <div className="odds-legend">
                <span><i className="dot sim-bg" /> similar charts</span>
                <span><i className="dot normal-bg" /> this stock's price history (up to 25 years)</span>
                <span><i className="zero-tick" /> 0%</span>
              </div>
            </div>
          )}
        </>
      ) : (
        <>
          <p className="muted">
            {data.similar_odds.reason ??
              'Not enough comparable history for this time horizon. Showing the normal odds only:'}{' '}
            {normal.source === 'blend'
              ? `Its normal odds of being higher after ${label}: ${pct(normal.prob_up)} (its last 10 years blended with the average of the stocks our model covers).`
              : `This stock was higher after ${label} in ${pct(normal.prob_up)} of past periods (up to 25 years of history).`}
          </p>
          {normal.test_check && <TestCheckLine check={normal.test_check} />}
        </>
      )}
      {!(sim && sim.available && sim.prob_up !== undefined) && verdictBox}

      <TrackRecord data={data} />
    </section>
  )
}

function TrackRecord({ data }: { data: Analysis }) {
  const tr = data.track_record
  if (!tr) return null
  const first = Object.values(tr).find((x) => x.available)
  return (
    <details className="track">
      <summary>
        How reliable are these odds? <span className="muted">(<Term k="track_record" after=")">track record</Term></span>
      </summary>
      <p className="muted">
        For every week since {first?.from ? longDate(first.from) : 'three years ago'} we computed the odds as if it were that day,
        using only earlier data, then checked what actually happened.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Horizon</th>
              <th>Dates tested</th>
              <th>Right direction: similar charts</th>
              <th>Right direction: normal odds</th>
              <th>
                <Term k="brier">Accuracy vs normal</Term>
              </th>
            </tr>
          </thead>
          <tbody>
            {data.horizons.map((h) => {
              const r = tr[h.key]
              if (!r?.available) {
                return (
                  <tr key={h.key}>
                    <td>{h.label}</td>
                    <td colSpan={4} className="muted">Not enough history</td>
                  </tr>
                )
              }
              const skill = r.skill ?? 0
              return (
                <tr key={h.key}>
                  <td>{h.label}</td>
                  <td>{r.n}</td>
                  <td>{pct(r.hit_rate)}</td>
                  <td>{pct(r.normal_hit_rate)}</td>
                  <td className={r.passed ? 'up' : 'muted'}>
                    {r.passed
                      ? `${pct(skill, 1)} better, held up`
                      : skill > 0
                        ? `${pct(skill, 1)} better, didn't hold up`
                        : skill < 0
                          ? `${pct(Math.abs(skill), 1)} worse`
                          : 'no better'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Test dates a week apart overlap for the longer horizons, so the effective number of independent tests is smaller than shown.
        "Held up" means the odds also beat the normal odds in at least 97.5% of resamples that redraw whole months
        (blocks of 3 and 6 months for 1 month and 3 months), the same check the model forecast must pass.
      </p>
    </details>
  )
}
