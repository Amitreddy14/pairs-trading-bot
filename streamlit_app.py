"""Web app: `uv run streamlit run streamlit_app.py`."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from pairs_trading.analysis import Settings, analyse
from pairs_trading.chart import pair_chart
from pairs_trading.data import (
    DEFAULT_MARKET,
    DEFAULT_PAIR,
    DEFAULT_START,
    DataError,
    demo_prices,
    download,
)


@st.cache_data(ttl="6h", max_entries=100, show_spinner="Fetching prices from Yahoo Finance...")
def yahoo_prices(first: str, second: str, market: str, start: date, end: date) -> pd.DataFrame:
    return download(first, second, market, start, end)


def show_metrics(values: dict[str, str]) -> None:
    """Rows of four, so that numbers are not cut off on a laptop screen."""
    items = list(values.items())
    for row in range(0, len(items), 4):
        for column, (name, value) in zip(st.columns(4), items[row : row + 4], strict=True):
            column.metric(name, value)


def p_text(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


st.set_page_config(page_title="Pairs Trading Bot", page_icon="⚖️", layout="wide")
st.title("Pairs Trading Bot")
st.write(
    "Buy one bank, short the other, and trade only the gap between them. Simulated trades on past "
    "prices: no real orders are sent."
)

with st.sidebar:
    live = st.radio("Prices", ["Yahoo Finance", "Simulated pair"]) == "Yahoo Finance"
    if live:
        first = st.text_input("First stock", DEFAULT_PAIR[0])
        second = st.text_input("Second stock", DEFAULT_PAIR[1])
        market = st.text_input("Market index", DEFAULT_MARKET)
        yesterday = date.today() - timedelta(days=1)
        start = st.date_input(
            "From", DEFAULT_START, min_value=date(2000, 1, 1), max_value=yesterday
        )
        end = st.date_input("To", yesterday, min_value=date(2000, 1, 1), max_value=yesterday)
    else:
        st.caption("Made-up prices, built to be cointegrated. This is what a good pair looks like.")
    window = st.slider("Look-back window (days)", 30, 504, 252)
    entry = st.slider("Enter beyond ± z", 1.0, 4.0, 2.0, 0.1)
    exit_level = st.slider("Exit at z", 0.0, 0.9, 0.0, 0.1)
    ratio = st.slider(
        "Largest leg ratio",
        1.0,
        10.0,
        2.0,
        0.5,
        help="Skip a trade if one side would be more than this many times the other.",
    )
    cost = st.slider("Cost each way (%)", 0.0, 0.5, 0.05, 0.01, help="Of the value traded.")
    gate = st.checkbox("Enter only while the pair passes the test over the window")

try:
    prices = yahoo_prices(first, second, market, start, end) if live else demo_prices()
    analysis = analyse(prices, Settings(window, entry, exit_level, ratio, cost / 100, gate))
except DataError as exc:
    st.error(str(exc))
    if live:
        st.info("The simulated pair in the sidebar works without Yahoo Finance.")
    st.stop()

test, result = analysis.test, analysis.backtest
if test.cointegrated:
    st.success("**Cointegrated.** Over this period, the gap between the two tends to close.")
else:
    st.warning(
        "**Not cointegrated at the 5% level.** Over this period there is no solid evidence that "
        "the gap closes, so treat the trades below as an experiment."
    )
show_metrics(
    {
        "P-value": p_text(test.p_value),
        "P-value, swapped": p_text(test.reverse_p_value),
        "Correlation": f"{test.correlation:.2f}",
        "Half-life (days)": f"{test.half_life:.0f}",
    }
)
st.caption(
    "The pair passes if both p-values are below 0.05. Swapped means the same test with the stocks "
    "in the other order. Correlation is of daily returns. Half-life is how long half of a gap "
    "takes to close."
)

st.subheader("Backtest")
show_metrics(analysis.summary())
st.info(
    f"**After the last close ({prices.index[-1]:%d %b %Y}):** "
    f"z-score {analysis.signals['z'].iloc[-1]:+.2f}. {analysis.latest}."
)
st.plotly_chart(pair_chart(analysis), theme=None)

with st.expander("How to read this", expanded=True):
    st.markdown(
        """
- **Cointegration** is a person walking a dog. Each path wanders, but the lead keeps the *gap*
  bounded. **Correlation** only says that they step in the same direction on the same day.
- **The spread** is what is left of the first stock after subtracting its usual relationship with
  the second. The **z-score** counts how many standard deviations it is from normal.
- **Above the top line**, the first stock looks expensive, so the bot shorts it and buys the
  second. **Below the bottom line** it does the opposite. It exits when z comes back.
- **Market beta** near 0 means that the market's direction mostly cancelled out.
        """
    )

if result.trades:
    st.subheader("Trades")
    st.dataframe(
        analysis.trade_table().style.format({"Hedge ratio": "{:.2f}", "P&L": "{:.1%}"}),
        hide_index=True,
    )
st.caption(
    "Signals use only prices known at the time, and trades fill at the next day's close. Borrowing "
    "costs, futures margins and taxes on profit are not included. Not investment advice."
)
