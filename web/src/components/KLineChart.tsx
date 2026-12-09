import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
} from 'lightweight-charts'
import type { Analysis, Bar } from '../api'
import type { Theme } from '../hooks'
import { money, pct, longDate } from '../format'
import { Term } from './Term'

type Overlay = 'sma20' | 'sma50' | 'sma200' | 'bands' | 'patterns' | 'rsi'
const RANGES = [
  { key: '3M', months: 3 },
  { key: '6M', months: 6 },
  { key: '1Y', months: 12 },
  { key: '3Y', months: 36 },
  { key: 'max', months: 0 },
] as const

const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

function lineData(times: string[], values: (number | null)[]) {
  return times.map((t, i) => (values[i] === null ? { time: t as Time } : { time: t as Time, value: values[i] as number }))
}

function monthsBefore(iso: string, months: number): string {
  const d = new Date(`${iso}T00:00:00Z`)
  d.setUTCMonth(d.getUTCMonth() - months)
  return d.toISOString().slice(0, 10)
}

export function KLineChart({ data, theme }: { data: Analysis; theme: Theme }) {
  const mainRef = useRef<HTMLDivElement>(null)
  const rsiRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRef = useRef<Partial<Record<Overlay | 'candles' | 'bbLower', ISeriesApi<'Line'> | ISeriesApi<'Candlestick'>>>>({})
  const markersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null)
  const [overlays, setOverlays] = useState<Record<Overlay, boolean>>({
    sma20: false,
    sma50: true,
    sma200: true,
    bands: false,
    // Advanced layers start hidden so a first-time reader sees just candles and two trend lines.
    patterns: false,
    rsi: false,
  })
  const [range, setRange] = useState<(typeof RANGES)[number]['key']>('1Y')
  const [hover, setHover] = useState<Bar | null>(null)
  // The API sends at most 5 years of bars; call it "All" only when that is the whole history.
  const maxLabel = data.bars.length < data.history_days ? `${Math.round(data.bars.length / 252)}Y` : 'All'

  const barsByTime = useMemo(() => new Map(data.bars.map((b) => [b.time, b])), [data])
  const lastBar = data.bars[data.bars.length - 1]

  // Up/down patterns only (dojis are too common to mark); names show in the legend on hover.
  const directional = useMemo(() => data.patterns.markers.filter((m) => m.bias !== 'neutral'), [data])
  const patternsByTime = useMemo(() => {
    const map = new Map<string, string[]>()
    for (const m of directional) map.set(m.time, [...(map.get(m.time) ?? []), m.name])
    return map
  }, [directional])
  const markers = useMemo<SeriesMarker<Time>[]>(() => {
    const up = cssVar('--up')
    const down = cssVar('--down')
    return directional.map((m) => ({
      time: m.time as Time,
      position: m.bias === 'bearish' ? 'aboveBar' : 'belowBar',
      color: m.bias === 'bullish' ? up : down,
      shape: m.bias === 'bullish' ? 'arrowUp' : 'arrowDown',
      size: 0.6,
    }))
  }, [directional, theme]) // eslint-disable-line react-hooks/exhaustive-deps -- theme: re-read the CSS colour variables after a theme switch

  // Build charts whenever the stock or theme changes.
  useEffect(() => {
    if (!mainRef.current || !rsiRef.current) return
    const text = cssVar('--text-2')
    const grid = cssVar('--grid')
    const bg = cssVar('--surface')
    const up = cssVar('--up')
    const down = cssVar('--down')
    const base = {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: bg }, textColor: text, fontFamily: 'inherit' },
      grid: { vertLines: { color: grid }, horzLines: { color: grid } },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderVisible: false },
      timeScale: { borderVisible: false },
      // The mouse wheel scrolls the page, not the chart; drag pans, pinch and the range buttons zoom.
      handleScroll: { mouseWheel: false, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: false, pinch: true, axisPressedMouseMove: { time: true, price: false } },
    }
    const chart = createChart(mainRef.current, base)
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: up,
      downColor: down,
      wickUpColor: up,
      wickDownColor: down,
      borderVisible: false,
      priceLineVisible: false,
      // Cents add nothing on four- to six-digit prices (BRK-A) and crowd the axis.
      priceFormat: data.last_close >= 1000 ? { type: 'price', precision: 0, minMove: 1 } : { type: 'price', precision: 2, minMove: 0.01 },
    })
    candles.setData(data.bars.map((b) => ({ time: b.time as Time, open: b.open, high: b.high, low: b.low, close: b.close })))
    const volume = chart.addSeries(HistogramSeries, { priceFormat: { type: 'volume' }, priceScaleId: '', lastValueVisible: false, priceLineVisible: false })
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } })
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: 0.22 } })
    const upVol = `${up}55`
    const downVol = `${down}55`
    volume.setData(data.bars.map((b) => ({ time: b.time as Time, value: b.volume, color: b.close >= b.open ? upVol : downVol })))

    const t = data.indicators.time
    const mk = (values: (number | null)[], color: string, style: LineStyle = LineStyle.Solid) => {
      const s = chart.addSeries(LineSeries, { color, lineWidth: 1, lineStyle: style, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false })
      s.setData(lineData(t, values))
      return s
    }
    const s = seriesRef.current
    s.candles = candles
    markersRef.current = createSeriesMarkers(candles, [])
    s.sma20 = mk(data.indicators.sma20, cssVar('--c-sma20'))
    s.sma50 = mk(data.indicators.sma50, cssVar('--c-sma50'))
    s.sma200 = mk(data.indicators.sma200, cssVar('--c-sma200'))
    s.bands = mk(data.indicators.bb_upper, cssVar('--c-band'), LineStyle.Dashed)
    s.bbLower = mk(data.indicators.bb_lower, cssVar('--c-band'), LineStyle.Dashed)

    const rsiChart = createChart(rsiRef.current, {
      ...base,
      // TradingView attribution is shown once, on the main chart.
      layout: { ...base.layout, attributionLogo: false },
      timeScale: { ...base.timeScale, visible: false },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.1, bottom: 0.1 } },
      handleScroll: false,
      handleScale: false,
    })
    const rsiLine = rsiChart.addSeries(LineSeries, { color: cssVar('--accent'), lineWidth: 1, priceLineVisible: false, lastValueVisible: true })
    rsiLine.setData(lineData(t, data.indicators.rsi14))
    rsiLine.createPriceLine({ price: 70, color: down, lineWidth: 1, lineStyle: LineStyle.Dotted, axisLabelVisible: true, title: '' })
    rsiLine.createPriceLine({ price: 30, color: up, lineWidth: 1, lineStyle: LineStyle.Dotted, axisLabelVisible: true, title: '' })

    chart.timeScale().subscribeVisibleLogicalRangeChange((r) => {
      if (r) rsiChart.timeScale().setVisibleLogicalRange(r)
    })
    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHover(null)
        return
      }
      setHover(barsByTime.get(String(param.time)) ?? null)
    })

    chartRef.current = chart
    return () => {
      chart.remove()
      rsiChart.remove()
      chartRef.current = null
      seriesRef.current = {}
      markersRef.current = null
    }
  }, [data, theme, barsByTime])

  // Overlay visibility and markers.
  useEffect(() => {
    const s = seriesRef.current
    s.sma20?.applyOptions({ visible: overlays.sma20 })
    s.sma50?.applyOptions({ visible: overlays.sma50 })
    s.sma200?.applyOptions({ visible: overlays.sma200 })
    s.bands?.applyOptions({ visible: overlays.bands })
    s.bbLower?.applyOptions({ visible: overlays.bands })
    markersRef.current?.setMarkers(overlays.patterns ? markers : [])
  }, [overlays, markers, data, theme])

  // Visible range.
  useEffect(() => {
    const chart = chartRef.current
    if (!chart || !lastBar) return
    const r = RANGES.find((x) => x.key === range)!
    if (r.months === 0) {
      chart.timeScale().fitContent()
    } else {
      chart.timeScale().setVisibleRange({ from: monthsBefore(lastBar.time, r.months) as Time, to: lastBar.time as Time })
    }
  }, [range, data, theme, lastBar])

  const shown = hover ?? lastBar
  const prevClose = useMemo(() => {
    if (!shown) return null
    const i = data.bars.findIndex((b) => b.time === shown.time)
    return i > 0 ? data.bars[i - 1].close : null
  }, [shown, data])
  const dayChange = shown && prevClose ? shown.close / prevClose - 1 : null

  const toggle = (k: Overlay) => setOverlays((o) => ({ ...o, [k]: !o[k] }))
  const chip = (k: Overlay, label: ReactNode, color?: string) => (
    <button type="button" className={`chip ${overlays[k] ? 'on' : ''}`} aria-pressed={overlays[k]} onClick={() => toggle(k)}>
      {color && <span className="swatch" style={{ background: `var(${color})` }} />}
      {label}
    </button>
  )

  return (
    <section className="card chart-card" aria-labelledby="chart-title">
      <h2 id="chart-title">Price chart</h2>
      <p className="muted small chart-intro">
        Each <Term k="candlestick">candle</Term> is one trading day. <span className="up">Green</span> means the price ended the day
        higher than it started; <span className="down">red</span> means lower. Hover or tap a day to see its prices.
      </p>
      <div className="chart-head">
        <div className="legend">
          {shown && (
            <>
              <span className="legend-date">{longDate(shown.time)}</span>
              <span>Open {money(shown.open)}</span>
              <span>High {money(shown.high)}</span>
              <span>Low {money(shown.low)}</span>
              <span>Close {money(shown.close)}</span>
              {dayChange !== null && <span className={dayChange >= 0 ? 'up' : 'down'}>{pct(dayChange, 2, true)}</span>}
              {patternsByTime.has(shown.time) && <span className="legend-pattern">{patternsByTime.get(shown.time)!.join(', ')}</span>}
            </>
          )}
        </div>
        <div className="segmented" role="group" aria-label="Time range">
          {RANGES.map((r) => (
            <button key={r.key} type="button" className={range === r.key ? 'on' : ''} aria-pressed={range === r.key} onClick={() => setRange(r.key)}>
              {r.key === 'max' ? maxLabel : r.key}
            </button>
          ))}
        </div>
      </div>
      <div className="chips" role="group" aria-labelledby="chips-label">
        <span id="chips-label" className="chips-label">Show on chart:</span>
        {chip('sma50', <>50-day average</>, '--c-sma50')}
        {chip('sma200', <>200-day average</>, '--c-sma200')}
        {chip('sma20', <>20-day average</>, '--c-sma20')}
        {chip('bands', <>Bollinger bands</>, '--c-band')}
        {chip('patterns', <>Patterns</>)}
        {chip('rsi', <>RSI</>)}
        <span className="chip-help">
          What are these? <Term k="moving_average" after=",">averages</Term>{' '}
          <Term k="bollinger" after=",">bands</Term> <Term k="pattern" after=",">patterns</Term>{' '}
          <Term k="rsi">RSI</Term>
        </span>
      </div>
      <div ref={mainRef} className="chart-main" />
      <div className={`chart-rsi ${overlays.rsi ? '' : 'hidden'}`}>
        <span className="chart-rsi-label">RSI (14)</span>
        <div ref={rsiRef} className="chart-rsi-canvas" />
      </div>
      <p className="hint">Drag to move through time; pinch or use the range buttons to zoom. With Patterns on, arrows mark up/down candlestick patterns.</p>
    </section>
  )
}
