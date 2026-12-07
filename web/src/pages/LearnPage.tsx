import { useEffect } from 'react'
import { Term } from '../components/Term'
import { GLOSSARY } from '../glossary'

function CandleDiagram() {
  return (
    <svg viewBox="0 0 360 200" className="candle-diagram" role="img" aria-label="Two candlesticks: a green one that closed higher than it opened, and a red one that closed lower">
      <g>
        <line x1="90" y1="20" x2="90" y2="180" className="up-stroke" strokeWidth="3" />
        <rect x="65" y="55" width="50" height="90" rx="3" className="up-fill" />
        <text x="125" y="26" className="dg">High</text>
        <text x="125" y="60" className="dg">Close</text>
        <text x="125" y="148" className="dg">Open</text>
        <text x="125" y="182" className="dg">Low</text>
        <text x="90" y="198" textAnchor="middle" className="dg strong">Up day</text>
      </g>
      <g>
        <line x1="260" y1="20" x2="260" y2="180" className="down-stroke" strokeWidth="3" />
        <rect x="235" y="55" width="50" height="90" rx="3" className="down-fill" />
        <text x="295" y="26" className="dg">High</text>
        <text x="295" y="60" className="dg">Open</text>
        <text x="295" y="148" className="dg">Close</text>
        <text x="295" y="182" className="dg">Low</text>
        <text x="260" y="198" textAnchor="middle" className="dg strong">Down day</text>
      </g>
    </svg>
  )
}

export function LearnPage() {
  useEffect(() => {
    document.title = 'Learn · Candle Compass'
  }, [])
  return (
    <div className="stock learn">
      <header className="stock-head">
        <div>
          <h1>Learn the basics</h1>
          <p className="muted">Everything on this site, explained without jargon. Read top to bottom; it takes about 3 minutes.</p>
        </div>
      </header>

      <section className="card" aria-labelledby="stock-101">
        <h2 id="stock-101">1. What is a stock?</h2>
        <ul className="truths">
          <li>
            <strong>A stock is a small piece of a company.</strong> Each piece is called a share. Owning one Apple share means you own a
            tiny slice of Apple.
          </li>
          <li>
            <strong>Its price changes every trading day</strong> (Monday to Friday, except holidays), because people keep buying and
            selling. More eager buyers push it up; more eager sellers push it down.
          </li>
          <li>
            <strong>You make money if the price rises</strong> or the company pays a dividend (a cash payment to owners).{' '}
            <strong>You lose money if the price falls</strong>, and it can fall a lot.
          </li>
          <li>
            <strong>A fund holds many stocks at once.</strong> SPY, for example, holds about 500 large US companies, so one bad company
            hurts less.
          </li>
          <li>
            <strong>Each stock has a ticker</strong>, a short code like AAPL (Apple) or KO (Coca-Cola). You can search by name or ticker.
          </li>
        </ul>
      </section>

      <div className="grid-2">
        <section className="card">
          <h2>2. How to read a candlestick</h2>
          <CandleDiagram />
          <p>
            Each candle is one trading day. The thick body runs from the opening price to the closing price. The thin lines (wicks) reach the
            highest and lowest prices of the day. A chart of candles is also called a K-line chart.
          </p>
        </section>
        <section className="card">
          <h2>3. How to use this site</h2>
          <ol className="steps">
            <li>Search for a company or fund and add it to your list.</li>
            <li>Read the “At a glance” box at the top first. Ask: could I live with the worst fall shown?</li>
            <li>
              Look at the up-or-down odds next to the <em>normal odds</em>. A stock that went up in 60% of past months isn't special if
              that's what it always does.
            </li>
            <li>Check the track record. If the odds were no better than normal in the past, don't lean on them.</li>
            <li>Use “Compare my list” to see whether your picks spread out your risk or all move as one.</li>
          </ol>
        </section>
      </div>

      <section className="card">
        <h2>4. Some honest truths about investing</h2>
        <ul className="truths">
          <li><strong>Nobody can reliably predict next week's price.</strong> Not this site, not anyone. Prices react to news no chart can see.</li>
          <li><strong>Time in the market beats timing the market.</strong> Over long periods, broad index funds have risen more often than not.</li>
          <li><strong>Higher possible returns come with bigger swings.</strong> A stock that can double can also halve.</li>
          <li><strong>Spread your money out.</strong> Many beginners start with a low-cost index fund, then add individual stocks they understand.</li>
          <li><strong>Only invest money you won't need soon,</strong> and keep an emergency fund in savings first.</li>
        </ul>
      </section>

      <section className="card">
        <h2>5. What this site can't do</h2>
        <ul className="truths">
          <li>
            The model learned only from companies that are big and still listed today. Companies that shrank or disappeared aren't in
            it, which makes the past look kinder than it was.
          </li>
          <li>
            The <Term k="likely_range">likely range</Term> is a rough guide. For the bumpiest stocks it misses more often than for
            steady ones.
          </li>
          <li>
            The model's own odds appear only where it passed its test; when it fails, you see the{' '}
            <Term k="normal_odds">normal odds</Term> instead. Currently that's most or all of the time.
          </li>
          <li>
            Prices come from Yahoo Finance and can be late or occasionally wrong. This is a personal learning project, not a financial
            service.
          </li>
        </ul>
      </section>

      <section className="card">
        <h2>Glossary</h2>
        <dl className="glossary">
          {Object.entries(GLOSSARY).map(([k, g]) => (
            <div key={k} id={`g-${k}`}>
              <dt>{g.term}</dt>
              <dd>
                {g.short}
                {g.long && <span className="block muted">{g.long}</span>}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <details className="card method">
        <summary>
          <h2>For the curious: how the odds are calculated</h2>
        </summary>
        <p>
          For the stock you choose, we take the shape of its last 40 trading days (scaled by how bumpy the stock normally is) plus the
          look of its last 5 candles. We search its whole price history for the 50 moments that looked most alike, at least two weeks
          apart, and count how many were higher one month and three months later. With only 50 cases the count is noisy, so it
          is pulled slightly toward the stock's normal odds.
        </p>
        <p>
          To check whether that is worth anything, we repeat the whole process for every week of the last three years using only the data
          available at the time, and compare its accuracy with simply using the normal odds. The odds also have to stay ahead when whole
          months are reshuffled, the same stability check the model forecast must pass, so a lucky stretch doesn't count. Only then are
          they the main figure; otherwise the normal odds are. For most stocks the chart shape alone adds little or nothing, and the site
          says so.
        </p>
        <h3>The model forecast</h3>
        <p>
          A deep-learning model learned from the candles of many large stocks and funds over older years, was tuned on the years after,
          and was then tested once on the most recent years, data it had never seen (the exact dates are under each forecast). For each
          time horizon it gives a chance of higher and a chance of lower that add up to 100%. Its percentages are adjusted on the tuning
          years, then checked in the test: “60%” should mean the stock went up about 60% of the time.
        </p>
        <p>
          A horizon only shows the model's numbers if, in that test, the model beat the stock's normal odds, its percentages matched
          reality, and the edge held up month after month. Otherwise you see the normal odds and a note saying the model didn't earn its
          place. The model only covers the stocks it was tested on. Open “Can I trust these percentages?” under the forecast to see the
          test results yourself. Because the same test decides which horizons are shown, treat a pass as encouraging, not proof.
        </p>
      </details>
    </div>
  )
}
