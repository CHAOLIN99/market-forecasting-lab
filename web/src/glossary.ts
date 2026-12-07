export interface GlossaryEntry {
  term: string
  short: string
  long?: string
}

// Plain-English definitions. Keys are referenced by <Term k="..."> and by the API's `term` fields.
export const GLOSSARY: Record<string, GlossaryEntry> = {
  candlestick: {
    term: 'Candlestick (K-line)',
    short: 'One bar per day showing where the price opened, closed, and how high and low it went.',
    long: 'The thick "body" spans the opening and closing price. Green (or hollow) means it closed higher than it opened; red means it closed lower. The thin "wicks" above and below show the day\'s high and low.',
  },
  ticker: {
    term: 'Ticker',
    short: 'The short code a stock trades under, like AAPL for Apple.',
  },
  share: {
    term: 'Share',
    short: 'One small piece of ownership in a company. The price shown is what one share cost at the end of the day.',
    long: 'You can usually buy a single share, or with many brokers a fraction of one, so a high share price does not mean a stock is out of reach or "expensive".',
  },
  sp500: {
    term: 'S&P 500',
    short: 'A list of about 500 of the largest US companies, often used as shorthand for "the market".',
    long: 'SPY is a fund that holds all of them, so buying it spreads your money across the whole list. We compare every stock with it.',
  },
  volume: {
    term: 'Volume',
    short: 'How many shares changed hands that day.',
    long: 'Unusually high volume means many people were buying and selling, often because of news. A price move on high volume is usually taken more seriously than one on low volume.',
  },
  moving_average: {
    term: 'Moving average',
    short: 'The average closing price over the last N days, drawn as a smooth line.',
    long: 'The 50-day average shows the medium-term trend and the 200-day the long-term trend. A price above its averages has been rising; below has been falling. When the 50-day crosses above the 200-day people call it a "golden cross", and the opposite a "death cross". Neither reliably predicts what happens next.',
  },
  bollinger: {
    term: 'Bollinger bands',
    short: 'A band around the 20-day average that widens when prices swing more.',
    long: 'The band is two standard deviations above and below the 20-day average. Most closes fall inside it. A wide band means the stock is being bumpy.',
  },
  rsi: {
    term: 'RSI (Relative Strength Index)',
    short: 'A 0–100 score of how strong recent gains were compared with recent losses.',
    long: 'Above 70 is often called "overbought" (rose fast), below 30 "oversold" (fell fast). Strong stocks can stay above 70 for a long time, so it is a description of recent moves, not a signal on its own.',
  },
  volatility: {
    term: 'Volatility',
    short: 'How much the price usually swings. Higher volatility means bigger ups and downs.',
    long: 'Shown here as a yearly figure: a stock with 30% volatility typically ends a year within about ±30% of where it would otherwise be. The whole US market (S&P 500) is usually around 15–20%.',
  },
  drawdown: {
    term: 'Drawdown',
    short: 'How far the price fell from its previous peak.',
    long: 'The biggest drawdown is the worst loss someone would have had if they bought at the top and sold at the bottom. It shows how painful holding the stock has been.',
  },
  beta: {
    term: 'Beta',
    short: 'How much the stock tends to move when the whole market moves.',
    long: 'A beta of 1 moves like the market; 2 tends to move twice as much (up and down); 0.5 half as much.',
  },
  '52_week_high': {
    term: '52-week high',
    short: 'The highest price over the past year.',
  },
  odds: {
    term: 'Odds of going up',
    short: 'Out of the past situations we looked at, the share that ended higher.',
    long: 'These are frequencies from history, not promises. 60% still means 4 out of 10 similar cases went down.',
  },
  normal_odds: {
    term: 'Normal odds',
    short: 'How often this stock went up over that period in the past, no matter what the chart looked like. For stocks our model covers, its last 10 years are blended with the average of those stocks, which steadies the noisy record of a single stock; for other stocks it is their whole history. Every section of the page uses the same figure.',
    long: 'This is the comparison point. Many stocks rise more often than they fall over months, so "60% chance of going up" may be completely ordinary for that stock.',
  },
  similar_charts: {
    term: 'Similar charts',
    short: 'Past moments when this stock\'s last 40 days of candles looked most like today.',
    long: 'We scale each past window by how volatile the stock was then, find the 50 closest matches (at least two weeks apart), and count how many went up afterward. The result is pulled slightly toward the normal odds because 50 cases is a small sample.',
  },
  likely_range: {
    term: 'Likely range',
    short: 'Where 8 out of 10 of the past cases ended up (the 10th to 90th percentile).',
  },
  track_record: {
    term: 'Track record',
    short: 'A check of these odds on past dates, using only data available at the time.',
    long: 'For every week of the last three years we computed the odds as if it were that day, then checked what happened. The similar-chart odds become the main figure only if they were more accurate than the normal odds and that edge held up month after month; otherwise the normal odds are shown first.',
  },
  brier: {
    term: 'Accuracy score (Brier)',
    short: 'How close the probabilities were to what actually happened. Lower is better.',
  },
  calibration: {
    term: 'Calibration error',
    short: 'How far the stated percentages were from what happened, on average. 0% means that when it said 60%, about 60% of those cases went up.',
    long: 'The page also shows a plain-English “test check” under the normal odds when there were enough cases: on the untouched test years, when that figure fell in a given band (say 60–65%), how often stocks actually went higher. That check does not change the number shown; it only says how well the figure matched reality then.',
  },
  correlation: {
    term: 'Correlation',
    short: 'How much two stocks move together, from −1 (opposite) through 0 (unrelated) to +1 (in lockstep).',
    long: 'Owning stocks that don\'t move together (low correlation) smooths out the ups and downs. That is what diversification means.',
  },
  diversification: {
    term: 'Diversification',
    short: 'Spreading money across investments that don\'t all move together, so one bad pick hurts less.',
  },
  etf: {
    term: 'ETF / index fund',
    short: 'A single fund that holds many stocks at once. SPY, for example, holds the 500 largest US companies.',
  },
  pattern: {
    term: 'Candlestick pattern',
    short: 'A named shape made by one to three candles, such as a "hammer" or "engulfing".',
    long: 'Traders give these names and meanings, but on most stocks they are followed by a rise about as often as any other day. We show how each one actually did on this stock.',
  },
}
