import { useState } from 'react'
import type { Analysis, HorizonKey, Range, TrackHorizon } from '../api'
import { pct, longDate } from '../format'
import { Term } from './Term'

const SKILL_THRESHOLD = 0.01

function verdict(tr: TrackHorizon | undefined): { tone: 'ok' | 'warn'; text: string } {
  if (!tr || !tr.available || tr.skill === null || tr.skill === undefined) {
    return { tone: 'warn', text: 'Not enough history to test these odds yet. Treat them as background only.' }
  }
  if (tr.skill > SKILL_THRESHOLD) {
    return {
      tone: 'ok',
      text: `Tested on ${tr.n} past dates: these odds were a little more accurate than the normal odds. Still a small edge: expect to be wrong often.`,
    }
  }
  return {
    tone: 'warn',
    text: `Tested on ${tr.n} past dates: these odds were not more accurate than the normal odds for this stock. The chart shape alone doesn't tell you much here.`,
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

      {sim && sim.available && sim.prob_up !== undefined ? (
        <>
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
                <span className={`delta ${sim.prob_up - normal.prob_up >= 0 ? 'up' : 'down'}`}>
                  {Math.abs(sim.prob_up - normal.prob_up) < 0.02
                    ? 'about the same'
                    : `${Math.round(Math.abs(sim.prob_up - normal.prob_up) * 100)} points ${sim.prob_up > normal.prob_up ? 'above' : 'below'} normal`}
                </span>
              )}
            </div>
          </div>
          <OddsBar prob={sim.prob_up} normal={normal.prob_up} />
          <div className="odds-legend">
            <span><i className="dot up-bg" /> higher</span>
            <span><i className="dot down-bg" /> lower</span>
            <span><i className="tick" /> normal odds</span>
          </div>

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
                <span><i className="dot normal-bg" /> all of this stock's history</span>
                <span><i className="zero-tick" /> 0%</span>
              </div>
            </div>
          )}
        </>
      ) : (
        <p className="muted">
          {data.similar_odds.reason ??
            'Not enough comparable history for this time horizon. Showing the normal odds only:'}{' '}
          This stock was higher after {label} in {pct(normal.prob_up)} of all past periods.
        </p>
      )}

      <div className={`verdict ${v.tone}`} role="note">
        <strong>{v.tone === 'ok' ? 'Some evidence' : 'Weak evidence'}</strong>
        <span>{v.text}</span>
      </div>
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
        How reliable are these odds? <span className="muted">(<Term k="track_record">track record</Term>)</span>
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
              const better = (r.skill ?? 0) > SKILL_THRESHOLD
              return (
                <tr key={h.key}>
                  <td>{h.label}</td>
                  <td>{r.n}</td>
                  <td>{pct(r.hit_rate)}</td>
                  <td>{pct(r.normal_hit_rate)}</td>
                  <td className={better ? 'up' : 'muted'}>
                    {better ? `${pct(r.skill, 1)} better` : (r.skill ?? 0) < -SKILL_THRESHOLD ? `${pct(Math.abs(r.skill ?? 0), 1)} worse` : 'no better'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Test dates a week apart overlap for the longer horizons, so the effective number of independent tests is smaller than shown.
      </p>
    </details>
  )
}
