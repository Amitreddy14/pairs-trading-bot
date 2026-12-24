"""Run the whole study in one call, shared by the command line and the web app."""

from dataclasses import dataclass

import pandas as pd

from pairs_trading.backtest import Backtest, run_backtest
from pairs_trading.cointegration import PairTest, check_pair
from pairs_trading.data import DataError
from pairs_trading.signals import rolling_zscore, target_positions

MIN_WINDOW = 30


@dataclass(frozen=True)
class Settings:
    window: int = 252  # days used for the hedge ratio, the z-score and the filter
    entry: float = 2.0
    exit_level: float = 0.0
    max_leg_ratio: float = 2.0  # skip trades where one leg is larger than this times the other
    cost: float = 0.0005  # share of the value traded, each way
    only_cointegrated: bool = False  # enter only if the last `window` days pass the test


@dataclass(frozen=True)
class Analysis:
    prices: pd.DataFrame  # first stock, second stock, market
    settings: Settings
    test: PairTest
    signals: pd.DataFrame  # beta, z
    positions: pd.Series  # wanted at each close
    backtest: Backtest  # starts on the first day with a z-score

    @property
    def first(self) -> str:
        return str(self.prices.columns[0])

    @property
    def second(self) -> str:
        return str(self.prices.columns[1])

    @property
    def market_beta(self) -> float:
        return self.backtest.market_beta(self.prices.iloc[:, 2])

    @property
    def latest(self) -> str:
        """What the rules say after the last close in the data."""
        return self.describe(int(self.positions.iloc[-1]))

    def describe(self, side: int) -> str:
        if side == 0:
            return "Flat"
        long, short = (self.first, self.second) if side > 0 else (self.second, self.first)
        return f"Long {long}, short {short}"

    def summary(self) -> dict[str, str]:
        result = self.backtest
        closed = sum(t.closed for t in result.trades)
        return {
            "Total return": f"{result.total_return:.1%}",
            "Annual return": f"{result.annual_return:.1%}",
            "Volatility": f"{result.volatility:.1%}",
            "Sharpe": f"{result.sharpe:.2f}",
            "Max drawdown": f"{result.max_drawdown:.1%}",
            "Market beta": f"{self.market_beta:.2f}",
            "Closed trades": str(closed),
            "Win rate": f"{result.win_rate:.0%}" if closed else "n/a",
        }

    def trade_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Position": self.describe(t.side),
                "Entry": t.entry_date.date(),
                "Exit": t.exit_date.date() if t.closed else None,
                "Days": t.days,
                "Hedge ratio": t.beta,
                "P&L": t.pnl,
            }
            for t in self.backtest.trades
        )


def analyse(prices: pd.DataFrame, settings: Settings | None = None) -> Analysis:
    settings = settings or Settings()
    window = settings.window
    if window < MIN_WINDOW:
        raise DataError(f"The window must be at least {MIN_WINDOW} days.")
    if len(prices) < window + MIN_WINDOW:
        raise DataError(
            f"{len(prices)} days of prices is too short for a {window}-day window. "
            "Use a longer period or a shorter window."
        )

    def recently_cointegrated(row: int) -> bool:
        return check_pair(prices.iloc[row - window + 1 : row + 1]).cointegrated

    signals = rolling_zscore(prices, window)
    positions = target_positions(
        signals,
        settings.entry,
        settings.exit_level,
        settings.max_leg_ratio,
        recently_cointegrated if settings.only_cointegrated else None,
    )
    live = slice(window - 1, None)  # do not count the warm-up as flat days
    return Analysis(
        prices=prices,
        settings=settings,
        test=check_pair(prices),
        signals=signals,
        positions=positions,
        backtest=run_backtest(
            prices.iloc[live], positions.iloc[live], signals["beta"].iloc[live], settings.cost
        ),
    )
