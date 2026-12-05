/* Chart rendering + lifecycle. Prefer update-in-place over destroy/recreate. */

const MODEL_DASHES = Object.freeze({
  LSTM_A: [],
  LSTM_B: [6, 3],
  BiLSTM: [2, 2],
  VotingEnsemble: [10, 3, 3, 3],
  StackingEnsemble: [10, 3, 3, 3],
  Naive: [4, 3],
});

const chartInstances = new Map();
const chartCleanups = new Map();
// Per-chart colour refresh for theme changes, for colours the generic refresh in app.js
// can't infer (per-bar tiers, accent fills, regime shading). Called with the chart (or null).
const chartThemers = new Map();

const destroyChart = (key) => {
  chartInstances.get(key)?.destroy();
  chartInstances.delete(key);
  chartCleanups.get(key)?.();
  chartCleanups.delete(key);
  chartThemers.delete(key);
};

const destroyChartsMatching = (predicate) => {
  // Include cleanup-only keys (e.g. the SVG regime timeline has no Chart instance).
  const keys = new Set([...chartInstances.keys(), ...chartCleanups.keys(), ...chartThemers.keys()]);
  for (const key of keys) if (predicate(key)) destroyChart(key);
};

const _cssVarCache = new Map();
let _cssVarTheme = null;

const invalidateCssVarCache = () => _cssVarCache.clear();

const getCssVar = (name) => {
  const theme = document.documentElement.dataset.theme || "auto";
  if (theme !== _cssVarTheme) {
    _cssVarCache.clear();
    _cssVarTheme = theme;
  }
  if (_cssVarCache.has(name)) return _cssVarCache.get(name);
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  _cssVarCache.set(name, v);
  return v;
};

// Series colours live in css/styles.css (--model-*, --tier-*, --regime-*), built from css/palette.css.
const modelColor = (modelName) => getCssVar(`--model-${modelName}`) || null;

const tierColor = (tier) => getCssVar(`--tier-${tier}`) || getCssVar("--color-text-muted");

// Returned as 6-digit hex: callers append an alpha byte.
const regimeColor = (name) => getCssVar(`--regime-${name}`) || getCssVar("--regime-sideways");

const baseChartOptions = (nPoints) => {
  const text = getCssVar("--color-text");
  const muted = getCssVar("--color-text-muted");
  const border = getCssVar("--color-border");
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: nPoints > 500 ? 0 : 220 },
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { labels: { color: text, boxWidth: 10, boxHeight: 10, usePointStyle: true } },
      tooltip: { callbacks: {} },
      decimation: { enabled: true, algorithm: "lttb", samples: 500 },
      zoom: {
        pan: { enabled: true, mode: "x" },
        zoom: {
          wheel: { enabled: true, modifierKey: "shift" },
          pinch: { enabled: true },
          drag: { enabled: false },
          mode: "x",
        },
        limits: { x: { min: "original", max: "original" } },
      },
    },
    scales: {
      x: { ticks: { color: muted, maxRotation: 0, autoSkip: true }, grid: { color: border } },
      y: { ticks: { color: muted }, grid: { color: border } },
    },
  };
};

/** Wire a "reset zoom" button. Must run on plain options before the chart is created:
 *  assigning into a live chart.options proxy recurses inside Chart.js. */
const addZoomReset = (opts, button, key) => {
  chartCleanups.get(key)?.();
  chartCleanups.delete(key);
  if (!button) return;

  const updateBtn = ({ chart }) => {
    button.hidden = !(chart.getZoomLevel() > 1.001);
  };
  opts.plugins.zoom.zoom.onZoomComplete = updateBtn;
  opts.plugins.zoom.pan.onPanComplete = updateBtn;

  const onClick = () => {
    chartInstances.get(key)?.resetZoom("none");
    button.hidden = true;
  };
  button.addEventListener("click", onClick);
  button.hidden = true;
  chartCleanups.set(key, () => button.removeEventListener("click", onClick));
};

const buildRegimeAnnotations = ({ regime, regimeNames, labels }) => {
  if (!Array.isArray(regime) || !Array.isArray(regimeNames)) return {};
  if (regime.length !== labels.length) return {};
  const ann = {};
  let start = 0;
  for (let i = 1; i <= regime.length; i++) {
    if (i === regime.length || regime[i] !== regime[start]) {
      const r = regime[start];
      const name = regimeNames[r] ?? `regime_${r}`;
      const c = regimeColor(name);
      ann[`reg_${start}`] = {
        type: "box",
        xMin: labels[start],
        xMax: labels[i - 1],
        backgroundColor: `${c}59`,
        borderWidth: 0,
      };
      start = i;
    }
  }
  return ann;
};

/** Upsert: create chart if absent, otherwise update data/options in place. */
const upsertChart = (key, canvas, spec) => {
  const existing = chartInstances.get(key);
  if (existing && existing.ctx?.canvas === canvas) {
    existing.data = spec.data;
    existing.options = spec.options;
    existing.update("none");
    return existing;
  }
  destroyChart(key);
  const chart = new Chart(canvas.getContext("2d"), { type: spec.type, data: spec.data, options: spec.options });
  chartInstances.set(key, chart);
  return chart;
};

const buildPriceDatasets = ({ tickerData, modelSet }) => {
  const textColor = getCssVar("--color-text");
  const datasets = [
    {
      label: "Actual",
      data: tickerData.actual,
      borderColor: textColor,
      borderWidth: 2.25,
      pointRadius: 0,
      spanGaps: false,
      tension: 0.15,
    },
  ];

  const naive = tickerData.predictions?.Naive;
  if (Array.isArray(naive)) {
    datasets.push({
      label: "Naive",
      data: naive,
      borderColor: modelColor("Naive"),
      borderWidth: 1,
      borderDash: [6, 4],
      pointRadius: 0,
      spanGaps: false,
    });
  }

  for (const m of modelSet) {
    if (m === "Naive") continue;
    const arr = tickerData.predictions?.[m];
    if (!Array.isArray(arr)) continue;
    datasets.push({
      label: m,
      data: arr,
      borderColor: modelColor(m) ?? autoColorForKey(m, { sat: 62, light: 46 }),
      borderWidth: 1.75,
      borderDash: MODEL_DASHES[m] ?? [],
      pointRadius: 0,
      spanGaps: false,
      tension: 0.1,
    });
  }
  return datasets;
};

const renderPriceChart = ({ key = "price", canvas, tickerData, modelSet, regimeOverlay, resetButton } = {}) => {
  assert(canvas, "renderPriceChart: missing canvas");

  const labels = tickerData.dates;
  const selected = Array.from(modelSet || []);
  const datasets = buildPriceDatasets({ tickerData, modelSet: selected });

  const opts = baseChartOptions(labels.length);
  opts.scales.y.ticks.callback = (v) => `$${Number(v).toFixed(0)}`;
  opts.plugins.tooltip.callbacks = {
    title: (items) => items?.[0]?.label ?? "",
    label: (ctx) => {
      const y = ctx.parsed?.y;
      if (y == null || !Number.isFinite(y)) return `${ctx.dataset.label}: —`;
      const a = ctx.chart.data.datasets?.[0]?.data?.[ctx.dataIndex];
      const delta = (a != null && Number.isFinite(a)) ? (y - a) : null;
      const deltaStr = delta != null ? ` (Δ ${delta >= 0 ? "+" : ""}${delta.toFixed(2)})` : "";
      return `${ctx.dataset.label}: ${Number(y).toFixed(2)}${deltaStr}`;
    },
  };

  if (regimeOverlay) {
    opts.plugins.annotation = {
      annotations: buildRegimeAnnotations({
        regime: tickerData.regime,
        regimeNames: tickerData.regime_names,
        labels,
      }),
    };
  } else {
    opts.plugins.annotation = { annotations: {} };
  }

  addZoomReset(opts, resetButton, key);
  const chart = upsertChart(key, canvas, { type: "line", data: { labels, datasets }, options: opts });
  chartThemers.set(key, (c) => {
    if (!regimeOverlay || !c) return;
    c.options.plugins.annotation.annotations = buildRegimeAnnotations({
      regime: tickerData.regime,
      regimeNames: tickerData.regime_names,
      labels,
    });
  });
  return chart;
};

const renderRmseChart = ({ canvas, rows, resetButton } = {}) => {
  assert(canvas, "renderRmseChart: missing canvas");
  const sorted = (rows || []).slice().sort((a, b) => a.rmse - b.rmse);
  const labels = sorted.map((r) => r.label);
  const data = sorted.map((r) => r.rmse);
  const colors = () => sorted.map((r) => tierColor(r.tier));

  const opts = baseChartOptions(labels.length);
  opts.scales.y.title = { display: true, text: "RMSE/mean (test)", color: getCssVar("--color-text-muted") };
  opts.plugins.legend.display = false;
  addZoomReset(opts, resetButton, "rmse");

  const initial = colors();
  const chart = upsertChart("rmse", canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "RMSE/mean (test)", data, backgroundColor: initial, borderColor: initial, borderWidth: 1 }],
    },
    options: opts,
  });
  chartThemers.set("rmse", (c) => {
    const ds = c?.data.datasets[0];
    if (!ds) return;
    const now = colors();
    ds.backgroundColor = now;
    ds.borderColor = now;
  });
  return chart;
};

const renderEquityChart = ({ canvas, tickerData, modelSet } = {}) => {
  assert(canvas, "renderEquityChart: missing canvas");

  const labels = tickerData.dates;
  const equity = tickerData.equity || {};

  const datasets = [];
  if (Array.isArray(equity.Naive)) {
    datasets.push({
      label: "Naive",
      data: equity.Naive,
      borderColor: modelColor("Naive"),
      borderWidth: 1,
      borderDash: [6, 4],
      pointRadius: 0,
    });
  }

  for (const m of Array.from(modelSet || [])) {
    if (m === "Naive") continue;
    const eq = equity[m];
    if (!Array.isArray(eq)) continue;
    datasets.push({
      label: m,
      data: eq,
      borderColor: modelColor(m) ?? autoColorForKey(m, { sat: 62, light: 46 }),
      borderWidth: 1.75,
      borderDash: MODEL_DASHES[m] ?? [],
      pointRadius: 0,
    });
  }

  const opts = baseChartOptions(labels.length);
  opts.plugins.tooltip.callbacks = {
    label: (ctx) => {
      const y = ctx.parsed?.y;
      if (y == null || !Number.isFinite(y)) return `${ctx.dataset.label}: —`;
      return `${ctx.dataset.label}: ${formatPct(y, 1)}`;
    },
  };
  opts.scales.y.ticks.callback = (v) => `${(Number(v) * 100).toFixed(0)}%`;
  opts.scales.y.title = { display: true, text: "Cumulative return", color: getCssVar("--color-text-muted") };

  return upsertChart("equity", canvas, { type: "line", data: { labels, datasets }, options: opts });
};

const renderFeatureImportance = ({ canvas, tickerData, modelPreference } = {}) => {
  assert(canvas, "renderFeatureImportance: missing canvas");
  const fi = tickerData.feature_importance || {};

  const chosen = modelPreference?.find((m) => Array.isArray(fi[m]) && fi[m].length) ?? null;
  const arr = chosen ? fi[chosen] : [];
  const top = (arr || []).slice(0, 20);
  const labels = top.map((x) => x.feature);
  const data = top.map((x) => x.importance);

  const opts = baseChartOptions(labels.length);
  opts.indexAxis = "y";
  opts.plugins.legend.display = false;
  opts.plugins.zoom.zoom.wheel.enabled = false;
  opts.plugins.zoom.pan.enabled = false;
  opts.scales.x.title = {
    display: true,
    text: chosen ? `Importance (${chosen})` : "Importance",
    color: getCssVar("--color-text-muted"),
  };

  const accent = getCssVar("--color-accent");
  const chart = upsertChart("fi", canvas, {
    type: "bar",
    data: { labels, datasets: [{ label: "Importance", data, backgroundColor: `${accent}bf`, borderColor: accent }] },
    options: opts,
  });
  chartThemers.set("fi", (c) => {
    const ds = c?.data.datasets[0];
    if (!ds) return;
    const a = getCssVar("--color-accent");
    ds.backgroundColor = `${a}bf`;
    ds.borderColor = a;
  });
  return chart;
};

const renderRegimeTimeline = ({ host, dates, regime, regimeNames } = {}) => {
  clearNode(host);
  if (!Array.isArray(dates) || !Array.isArray(regime) || dates.length !== regime.length || regime.length === 0) {
    host.appendChild(createEl("div", { class: "muted" }, ["Regime data unavailable."]));
    return;
  }
  const names = Array.isArray(regimeNames) ? regimeNames : [];

  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", "40");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Regime timeline");
  svg.setAttribute("preserveAspectRatio", "none");
  const g = document.createElementNS(NS, "g");
  svg.appendChild(g);
  host.appendChild(svg);

  const draw = () => {
    while (g.firstChild) g.removeChild(g.firstChild);
    const width = Math.max(320, host.getBoundingClientRect().width || 320);
    svg.setAttribute("viewBox", `0 0 ${width} 40`);

    let start = 0;
    for (let i = 1; i <= regime.length; i++) {
      if (i === regime.length || regime[i] !== regime[start]) {
        const r = regime[start];
        const nm = names[r] ?? `regime_${r}`;
        const c = regimeColor(nm);
        const x0 = (start / regime.length) * width;
        const x1 = (i / regime.length) * width;
        const rect = document.createElementNS(NS, "rect");
        rect.setAttribute("x", String(x0));
        rect.setAttribute("y", "10");
        rect.setAttribute("width", String(Math.max(1, x1 - x0)));
        rect.setAttribute("height", "20");
        rect.setAttribute("fill", c);
        rect.setAttribute("opacity", "0.85");
        const title = document.createElementNS(NS, "title");
        title.textContent = `${nm} • ${dates[start]} → ${dates[i - 1]} • ${i - start} trading days`;
        rect.appendChild(title);
        g.appendChild(rect);
        start = i;
      }
    }
    const border = document.createElementNS(NS, "rect");
    border.setAttribute("x", "0");
    border.setAttribute("y", "10");
    border.setAttribute("width", String(width));
    border.setAttribute("height", "20");
    border.setAttribute("fill", "none");
    border.setAttribute("stroke", getCssVar("--color-border"));
    g.appendChild(border);
  };

  const throttledDraw = rafThrottle(draw);
  const ro = new ResizeObserver(throttledDraw);
  ro.observe(host);
  draw();
  chartCleanups.set("regimeTimeline", () => ro.disconnect());
  chartThemers.set("regimeTimeline", draw);
};
