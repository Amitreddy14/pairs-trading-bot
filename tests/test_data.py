from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import yfinance

from pairs_trading.data import DataError, demo_prices, download


def fake_yahoo(monkeypatch, close: pd.DataFrame) -> dict:
    seen = {}

    def fake_download(tickers, **kwargs):
        seen.update(kwargs, tickers=tickers)
        return pd.concat({"Close": close}, axis=1)

    monkeypatch.setattr(yfinance, "download", fake_download)
    return seen


def closes(days: int = 200) -> pd.DataFrame:
    prices = demo_prices(days)
    prices.columns = ["B", "A", "M"]
    return prices


def test_download_orders_columns_and_keeps_only_shared_days(monkeypatch):
    close = closes()
    close.iloc[3, 0] = np.nan
    seen = fake_yahoo(monkeypatch, close)

    prices = download(" a", "B", "M", date(2020, 1, 1), date(2020, 10, 6))

    assert list(prices.columns) == ["A", "B", "M"]
    assert len(prices) == 199
    assert seen["end"] == "2020-10-07"
    assert seen["auto_adjust"] is True


def test_download_stops_before_todays_unfinished_bar(monkeypatch):
    seen = fake_yahoo(monkeypatch, closes())
    today = date.today()
    download("A", "B", "M")
    assert date.fromisoformat(seen["end"]) <= today  # exclusive, so yesterday is the last day
    assert date.fromisoformat(seen["end"]) >= today - timedelta(days=1)


@pytest.mark.parametrize("names", [("A", "A", "M"), ("A", "B", "B"), ("A", " ", "M")])
def test_needs_three_different_tickers(names):
    with pytest.raises(DataError, match="two different stocks"):
        download(*names)


def test_unusable_prices_are_explained(monkeypatch):
    fake_yahoo(monkeypatch, closes())
    with pytest.raises(DataError, match="No prices for: NOPE"):
        download("A", "NOPE", "M")
    fake_yahoo(monkeypatch, closes(100))
    with pytest.raises(DataError, match="Only 100 days"):
        download("A", "B", "M")
    fake_yahoo(monkeypatch, closes() * -1)
    with pytest.raises(DataError, match="positive"):
        download("A", "B", "M")


def test_yahoo_failures_are_explained(monkeypatch):
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(DataError, match="returned no prices"):
        download()

    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(yfinance, "download", fail)
    with pytest.raises(DataError, match="offline"):
        download()
