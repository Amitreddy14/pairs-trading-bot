"""Run the real Streamlit script without a browser or the network."""

import pandas as pd
import pytest
import yfinance
from streamlit.testing.v1 import AppTest

from pairs_trading.data import demo_prices


@pytest.fixture
def app(monkeypatch) -> AppTest:
    close = demo_prices().set_axis(["HDFCBANK.NS", "ICICIBANK.NS", "^NSEI"], axis=1)
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.concat({"Close": close}, axis=1))
    return AppTest.from_file("../streamlit_app.py", default_timeout=60).run()


def test_app_renders_live_and_simulated_pairs(app):
    assert not app.exception
    assert "Cointegrated" in app.success[0].value
    app.radio[0].set_value("Simulated pair").run()
    assert not app.exception
    assert len(app.metric) == 12


def test_app_explains_a_bad_choice(app):
    app.text_input[1].set_value("HDFCBANK.NS").run()
    assert not app.exception
    assert "two different stocks" in app.error[0].value
    assert "simulated pair" in app.info[0].value
