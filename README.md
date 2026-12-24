# Pairs Trading Bot

[![CI](https://github.com/Amitreddy14/pairs-trading-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/pairs-trading-bot/actions/workflows/ci.yml)

Long one bank, short the other, so the market's direction mostly cancels and only the gap matters.
The bot tests HDFC Bank and ICICI Bank for cointegration with statsmodels, turns their spread into
a z-score, enters beyond ±2 and exits at 0. It simulates trades on past prices and prints the
latest signal. It does not send orders.

**[Open the live app](https://pairs-trading-bot-9rgdlvy6vxsjemjqnlp5s9.streamlit.app/)**

![HDFC Bank and ICICI Bank: prices, z-score and strategy value](docs/pair.png)

## Result

Daily prices, 2 January 2015 to 23 December 2026. The first 252 days only warm up the z-score.

**The pair is not cointegrated at the 5% level.** The Engle-Granger p-value is 0.35, or 0.76 with
the stocks swapped, and a gap takes about 167 trading days to close by half. Their daily returns
have a correlation of 0.52, which is a different and weaker property.

| Rules | Total return | Sharpe | Max drawdown | Closed trades |
|---|---|---|---|---|
| **Default: enter ±2, exit 0, neither leg over twice the other** | **2.0%** | **0.07** | -14.6% | 11 |
| Same, with any leg sizes | 37.7% | 0.32 | -17.0% | 19 |
| Default, only while the last 252 days pass the test | 6.3% | 0.35 | -3.4% | 3 |

- **Most of the 37.7% was not pairs trading.** In 9 of those 19 trades the hedge ratio was below
  0.5, and once as low as 0.003, so the "pair" was nearly a plain bet on HDFC Bank. The default
  skips them.
- **Three trades prove nothing**, so the last row is not evidence that the filter works.
- **The simulated pair shows the method working.** It is cointegrated by construction, and the
  same rules earn a Sharpe of 1.34 on it. Real pairs are rarely that clean.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync
uv run streamlit run streamlit_app.py     # web app
uv run pairs-trading                      # results, latest signal and pairs_trading.html
uv run pairs-trading --demo               # simulated pair, works offline
uv run pairs-trading --pair KOTAKBANK.NS AXISBANK.NS --window 126
```

Yahoo Finance revises adjusted prices after every dividend, so your numbers can differ slightly.

## How it works

1. **Test.** Fit $\log A = \alpha + \beta \log B + \text{spread}$ and run the Engle-Granger test.
   The pair passes only if $p < 0.05$ in both orders.
2. **Score.** Each day, refit on the last 252 days. Then $z$ is today's spread divided by the
   standard deviation of the residuals.
3. **Trade.** Above +2, short A and buy B. Below -2, do the opposite. Exit when $z$ crosses 0.
   For each ₹1 in A, hold ₹$\beta$ in B.
4. **Simulate.** Fill at the *next* day's close and charge 0.05% of the value traded, each way.

The test in step 1 uses the whole period, so it describes the past. The trades use only prices
known on the day.

## Limits

- Overnight shorts in Indian stocks need futures or stock lending. Margins, lot sizes, futures
  pricing and taxes on profit are not modelled.
- There is no stop loss, because the rules do not include one. The worst trade lost 10.5%.
- One pair and 11 trades are too few to judge a strategy. This is not investment advice.

## Layout

| File | Job |
|---|---|
| `pairs_trading/data.py` | Yahoo Finance prices and the simulated pair |
| `pairs_trading/cointegration.py` | Engle-Granger test, hedge ratio and half-life |
| `pairs_trading/signals.py` | Rolling z-score and entry and exit rules |
| `pairs_trading/backtest.py` | Fills, costs and performance |
| `pairs_trading/analysis.py` | Runs the whole study |
| `pairs_trading/chart.py` | Plotly chart |
| `pairs_trading/cli.py`, `streamlit_app.py` | Command line and web app |

## Checks

GitHub Actions runs these on every pull request and every push to `main`:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests check trades worked out by hand, that future prices never change past signals, and that
unrelated random walks rarely pass the cointegration test. They do not need the network.

## Deploy for free

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Create an app from this repository: branch `main`, file `streamlit_app.py`.
3. Under advanced settings, choose Python 3.13.

Every push to `main` then redeploys the app. Yahoo Finance may refuse requests from shared cloud
servers, in which case the app says so and the simulated pair still works.
