// Types mirror the JSON returned by api/main.py and api/analysis.py.

export type HorizonKey = '1m' | '3m'

/** Test-period bin for the normal odds when the model covers the stock. */
export interface TestCheck {
  from: number
  to: number
  actual_up: number
  count: number
  test_from: string
  test_to: string
}

export interface Range {
  p10: number | null
  p50: number | null
  p90: number | null
}

export interface Bar {
  time: string
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export interface PatternMarker {
  time: string
  key: string
  name: string
  bias: 'bullish' | 'bearish' | 'neutral'
}

export interface PatternStat {
  key: string
  name: string
  bias: 'bullish' | 'bearish' | 'neutral'
  meaning: string
  count: number
  up_rate_5d: number | null
  base_up_rate_5d: number | null
}

export interface SimilarHorizon {
  available: boolean
  n: number
  ups?: number
  prob_up?: number
  raw_prob_up?: number
  prior?: number
  range?: Range
}

export interface TrackHorizon {
  available: boolean
  n: number
  brier_model?: number
  brier_normal?: number
  skill?: number | null
  hit_rate?: number
  normal_hit_rate?: number
  /** share of month-block bootstrap resamples where these odds beat the normal odds */
  win_share?: number
  /** lower Brier score than the normal odds and win_share >= 97.5% */
  passed?: boolean
  from?: string
}

export interface Reading {
  key: string
  title: string
  tone: 'positive' | 'negative' | 'neutral'
  text: string
  term: string
}

export interface Risk {
  level: 'Lower' | 'Medium' | 'High' | 'Very high'
  annual_volatility: number | null
  typical_day_move: number | null
  max_drawdown_5y: number | null
  current_drawdown: number | null
  worst_month_5y: number | null
  growth_of_1000: Partial<Record<'1y' | '3y' | '5y', number>>
  benchmark: null | {
    symbol: string
    name: string
    annual_volatility: number | null
    /** stock's yearly swings divided by the benchmark's */
    vol_ratio: number | null
    beta: number | null
    growth_of_1000: Partial<Record<'1y' | '3y' | '5y', number>>
  }
}

export interface SimilarExample {
  start: string
  end: string
  before: (number | null)[]
  after: (number | null)[]
  result_1m: number | null
}

export interface ReliabilityBin {
  from: number
  to: number
  count: number
  avg_pred: number
  actual_up: number
}

export interface ModelHorizon {
  days: number
  /** null unless the horizon passed its test (the model's own odds are not published otherwise) */
  prob_up: number | null
  prob_down: number | null
  normal_odds: number
  tested: boolean
  passed: boolean
  checks: Record<string, boolean>
  range: Range
  range_passed: boolean
  test: null | {
    windows: number
    brier_model: number
    brier_normal: number
    ece: number
    normal_ece: number
    accuracy: number
    normal_accuracy: number
    win_share: number
    reliability: ReliabilityBin[]
    normal_reliability: ReliabilityBin[]
    range_coverage: number
  }
}

export type ModelForecast =
  | { status: 'not_deployed' }
  | { status: 'unavailable' | 'insufficient_history' | 'not_covered'; message: string }
  | {
      status: 'ok'
      as_of: string
      horizons: Record<HorizonKey, ModelHorizon>
      next_month_volatility: number
      past_year_volatility: number
      volatility_passed: boolean
      trained: {
        created: string
        tickers: number
        train_end: string
        val_end: string
        test_last_date: string
        /** date of the pooled rate blended into the normal odds (stored at training) */
        normal_odds_pooled_as_of: string
      }
    }

export interface Analysis {
  symbol: string
  name: string
  as_of: string
  last_close: number
  change_1d: number | null
  history_start: string
  history_days: number
  bars: Bar[]
  indicators: { time: string[] } & Record<string, (number | null)[]>
  patterns: { markers: PatternMarker[]; stats: PatternStat[] }
  // source 'blend': the model's normal odds (own 10 years + covered-stock average); 'history': whole history
  normal_odds: Record<
    HorizonKey,
    {
      n: number
      prob_up: number | null
      range: Range
      source: 'blend' | 'history'
      /** Test-period bin for this figure when the model covers the stock; null if too thin or whole-history. */
      test_check: TestCheck | null
    }
  >
  similar_odds: { available: boolean; reason?: string; horizons?: Record<HorizonKey, SimilarHorizon> }
  similar_examples: SimilarExample[]
  today_path: (number | null)[]
  track_record: Record<HorizonKey, TrackHorizon> | null
  readings: Reading[]
  risk: Risk
  horizons: { key: HorizonKey; label: string; days: number }[]
  method: { window: number; neighbors: number; min_gap: number; shrink: number }
  model: ModelForecast
  data_source: string
  disclaimer: string
}

export interface SearchHit {
  symbol: string
  name: string
  exchange: string
  kind: string
}

export interface Comparison {
  available: boolean
  symbols: string[]
  correlation?: (number | null)[][]
  volatility?: (number | null)[]
  equal_weight_volatility?: number
  average_volatility?: number
  average_correlation?: number
  days?: number
  missing: string[]
}

const API_BASE = (import.meta.env.VITE_API_BASE ?? '').replace(/\/+$/, '')

async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(API_BASE + path, { signal })
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status})`
    try {
      const body = await res.json()
      if (body && typeof body.detail === 'string') detail = body.detail
    } catch {
      /* keep the generic message */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  analyze: (symbol: string, signal?: AbortSignal) =>
    getJSON<Analysis>(`/api/analyze/${encodeURIComponent(symbol)}`, signal),
  search: (q: string, signal?: AbortSignal) =>
    getJSON<{ results: SearchHit[] }>(`/api/search?q=${encodeURIComponent(q)}`, signal),
  compare: (symbols: string[], signal?: AbortSignal) =>
    getJSON<Comparison>(`/api/compare?tickers=${encodeURIComponent(symbols.join(','))}`, signal),
  health: (signal?: AbortSignal) => getJSON<{ ok: boolean }>('/api/health', signal),
}
