"""Simulate the trades, one day late and with costs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class Trade:
    side: int  # +1 long the first stock and short the second, -1 the opposite
    beta: float
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    days: int
    pnl: float  # share of capital, after costs
    closed: bool


@dataclass(frozen=True)
class Backtest:
    equity: pd.Series  # starts at 1
    trades: list[Trade]

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] / self.equity.iloc[0] - 1)

    @property
    def annual_return(self) -> float:
        return float((1 + self.total_return) ** (TRADING_DAYS / len(self.returns)) - 1)

    @property
    def volatility(self) -> float:
        return float(self.returns.std() * np.sqrt(TRADING_DAYS))

    @property
    def sharpe(self) -> float:
        """Annualised, with no risk-free rate taken off. Zero if it never traded."""
        spread = float(self.returns.std())
        return float(self.returns.mean() / spread * np.sqrt(TRADING_DAYS)) if spread > 0 else 0.0

    @property
    def max_drawdown(self) -> float:
        return float((self.equity / self.equity.cummax() - 1).min())

    @property
    def win_rate(self) -> float:
        closed = [t.pnl > 0 for t in self.trades if t.closed]
        return float(np.mean(closed)) if closed else 0.0

    def market_beta(self, market: pd.Series) -> float:
        """How much the strategy moves when the market moves 1. Near 0 means market neutral."""
        both = pd.concat([self.returns, market.pct_change()], axis=1, join="inner").dropna()
        return float(both.cov().iloc[0, 1] / both.iloc[:, 1].var())


def run_backtest(
    prices: pd.DataFrame, positions: pd.Series, beta: pd.Series, cost: float = 0.0005
) -> Backtest:
    """Trade `positions` at the *next* day's close, so no trade uses a price it was decided on.

    Each trade commits all capital: 1 / (1 + beta) to the first stock and beta / (1 + beta) to the
    second, on opposite sides. Share counts then stay fixed until the exit. `cost` is charged on
    the value traded, for both stocks, on the way in and on the way out.
    """
    wanted = positions.shift(1, fill_value=0)  # decided yesterday, filled today
    hedge = beta.shift(1)
    first_prices = prices.iloc[:, 0].astype(float).tolist()
    second_prices = prices.iloc[:, 1].astype(float).tolist()
    capital = 1.0  # cash after the last closed trade
    held: _Held | None = None
    equity = []
    trades: list[Trade] = []

    for day, date in enumerate(prices.index):
        first, second = first_prices[day], second_prices[day]
        side = int(wanted.iat[day])
        if held is not None and side != held.side:
            final = held.value(first, second) - cost * held.gross(first, second)
            trades.append(held.finish(date, day, final, closed=True))
            capital, held = final, None
        if held is None and side != 0:
            ratio = float(hedge.iat[day])
            held = _Held(
                side=side,
                beta=ratio,
                date=date,
                day=day,
                capital=capital,
                cash=capital * (1 - cost),
                first=first,
                second=second,
            )
        equity.append(capital if held is None else held.value(first, second))

    if held is not None:
        trades.append(held.finish(prices.index[-1], len(prices) - 1, equity[-1], closed=False))
    return Backtest(equity=pd.Series(equity, index=prices.index, name="equity"), trades=trades)


@dataclass(frozen=True)
class _Held:
    """An open trade, remembered at its entry prices."""

    side: int
    beta: float
    date: pd.Timestamp
    day: int
    capital: float  # before the entry cost
    cash: float  # after it
    first: float
    second: float

    def _legs(self, first: float, second: float) -> tuple[float, float]:
        """Value of each leg now, both as positive amounts."""
        share = self.capital / (1 + self.beta)
        return share * first / self.first, share * self.beta * second / self.second

    def gross(self, first: float, second: float) -> float:
        return sum(self._legs(first, second))

    def value(self, first: float, second: float) -> float:
        now, entry = self._legs(first, second), self._legs(self.first, self.second)
        return self.cash + self.side * ((now[0] - entry[0]) - (now[1] - entry[1]))

    def finish(self, date: pd.Timestamp, day: int, final: float, closed: bool) -> Trade:
        return Trade(
            side=self.side,
            beta=self.beta,
            entry_date=self.date,
            exit_date=date,
            days=day - self.day,
            pnl=final / self.capital - 1,
            closed=closed,
        )
