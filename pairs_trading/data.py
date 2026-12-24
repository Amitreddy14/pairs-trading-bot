"""Daily prices with three columns: the first stock, the second stock and the market index."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

DEFAULT_PAIR = ("HDFCBANK.NS", "ICICIBANK.NS")
DEFAULT_MARKET = "^NSEI"  # Nifty 50
DEFAULT_START = date(2015, 1, 1)

MIN_OBSERVATIONS = 120


class DataError(ValueError):
    """The requested prices are missing or too short to use."""


def download(
    first: str = DEFAULT_PAIR[0],
    second: str = DEFAULT_PAIR[1],
    market: str = DEFAULT_MARKET,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Yahoo Finance prices, adjusted for splits and dividends. `end` is inclusive.

    `end` defaults to yesterday, because today's bar keeps changing until the market closes.
    """
    import yfinance as yf

    names = [t.strip().upper() for t in (first, second, market)]
    if "" in names or len(set(names)) < 3:
        raise DataError("Pick two different stocks and a separate market index.")
    start = start or DEFAULT_START
    end = end or date.today() - timedelta(days=1)
    try:
        raw = yf.download(
            names,
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # Yahoo treats `end` as exclusive
            auto_adjust=True,
            progress=False,
            threads=False,  # parallel downloads can fail with "database is locked"
        )
    except Exception as exc:
        raise DataError(f"Yahoo Finance request failed: {exc}") from exc
    if raw is None or raw.empty:
        raise DataError(
            "Yahoo Finance returned no prices. Check the tickers and dates, or try again later: "
            "it limits how often one address can ask."
        )
    return _clean(raw["Close"], names)


def demo_prices(days: int = 1500, seed: int = 7) -> pd.DataFrame:
    """A simulated pair that really is cointegrated, for tests and offline use.

    Both banks follow the market. Bank A also follows Bank B, plus a gap that closes by half
    about every 10 days.
    """
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.010, days)
    log_b = np.log(500) + np.cumsum(market + rng.normal(0, 0.010, days))
    pull = 0.5 ** (1 / 10)
    gap = np.zeros(days)
    for day in range(1, days):
        gap[day] = pull * gap[day - 1] + rng.normal(0, 0.012)
    return pd.DataFrame(
        {
            "BANK-A": np.exp(0.7 + 0.9 * log_b + gap),
            "BANK-B": np.exp(log_b),
            "MARKET": 10_000 * np.exp(np.cumsum(market)),
        },
        index=pd.bdate_range("2020-01-01", periods=days, name="Date"),
    )


def _clean(prices: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Keep the days when all three have a price."""
    missing = [t for t in names if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise DataError(f"No prices for: {', '.join(missing)}")
    aligned = prices[names].dropna()
    if len(aligned) < MIN_OBSERVATIONS:
        raise DataError(
            f"Only {len(aligned)} days have prices for all three; "
            f"at least {MIN_OBSERVATIONS} are needed."
        )
    if (aligned <= 0).any(axis=None):
        raise DataError("Prices must be positive.")
    return aligned
