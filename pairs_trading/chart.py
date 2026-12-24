"""Interactive Plotly chart: prices, z-score and equity on one time axis."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pairs_trading.analysis import Analysis

INK = "#191919"
MUTED = "#666666"
GRID = "#ececec"
BLUE = "#257de0"
ORANGE = "#f47230"


def pair_chart(analysis: Analysis) -> go.Figure:
    prices, z, settings = analysis.prices, analysis.signals["z"], analysis.settings
    equity = analysis.backtest.equity
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.32, 0.4, 0.28],
        subplot_titles=(
            "Price, first day = 100",
            f"Z-score of the spread, {settings.window}-day window",
            "Value of 100 invested, after costs",
        ),
    )
    for column, color in ((0, BLUE), (1, ORANGE)):
        price = prices.iloc[:, column]
        fig.add_scatter(
            name=str(price.name),
            x=price.index,
            y=price / price.iloc[0] * 100,
            mode="lines",
            line={"color": color, "width": 2},
            hovertemplate="%{y:.0f}",
            row=1,
            col=1,
        )
    fig.add_scatter(
        name="Z-score",
        x=z.index,
        y=z,
        mode="lines",
        line={"color": MUTED, "width": 1.25},
        hovertemplate="%{y:.2f}",
        showlegend=False,
        row=2,
        col=1,
    )
    for level, dash in ((settings.entry, "dash"), (0, "solid"), (-settings.entry, "dash")):
        fig.add_hline(y=level, line={"color": INK, "width": 1, "dash": dash}, row=2, col=1)

    trades = analysis.backtest.trades
    closed = [t for t in trades if t.closed]
    for name, dates, symbol, color in (
        (
            f"Long {analysis.first}, short {analysis.second}",
            [t.entry_date for t in trades if t.side > 0],
            "triangle-up",
            BLUE,
        ),
        (
            f"Long {analysis.second}, short {analysis.first}",
            [t.entry_date for t in trades if t.side < 0],
            "triangle-down",
            ORANGE,
        ),
        ("Exit", [t.exit_date for t in closed], "circle", INK),
    ):
        fig.add_scatter(
            name=name,
            x=dates,
            y=z.reindex(dates),
            mode="markers",
            marker={
                "symbol": symbol,
                "size": 9 if symbol == "circle" else 13,
                "color": color,
                "line": {"color": "white", "width": 1.5},
            },
            hovertemplate="%{y:.2f}",
            row=2,
            col=1,
        )
    fig.add_scatter(
        name="Strategy",
        x=equity.index,
        y=equity * 100,
        mode="lines",
        line={"color": INK, "width": 2},
        hovertemplate="%{y:.1f}",
        showlegend=False,
        row=3,
        col=1,
    )
    fig.add_hline(y=100, line={"color": MUTED, "width": 1, "dash": "dot"}, row=3, col=1)
    fig.update_xaxes(gridcolor=GRID, color=MUTED, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, color=MUTED, zeroline=False)
    fig.update_annotations(x=0, xanchor="left", font={"color": INK, "size": 14})
    fig.update_layout(
        template="plotly_white",
        font={"family": "Inter, system-ui, sans-serif", "color": INK},
        hovermode="x unified",
        height=820,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "x": 0},
        margin={"l": 10, "r": 10, "t": 90, "b": 10},
    )
    return fig
