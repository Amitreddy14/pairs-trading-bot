import numpy as np
import pandas as pd
import pytest

from pairs_trading.backtest import run_backtest


def run(first, second, wanted, beta=1.0, cost=0.0):
    days = pd.bdate_range("2024-01-01", periods=len(first))
    prices = pd.DataFrame({"A": first, "B": second}, index=days, dtype=float)
    return run_backtest(
        prices, pd.Series(wanted, index=days), pd.Series(float(beta), index=days), cost
    )


def test_fills_one_day_after_the_signal():
    """The jump on the day after the signal is missed: the fill is that day's close."""
    result = run([100, 200, 220, 220], [100, 100, 100, 100], [1, 1, 0, 0])
    assert result.equity.tolist() == pytest.approx([1, 1, 1.05, 1.05])
    assert result.trades[0].days == 2


def test_hand_worked_trade_with_costs():
    """beta 1/3 puts 75% short in A and 25% long in B."""
    result = run([100, 100, 90], [100, 100, 104], [-1, 0, 0], beta=1 / 3, cost=0.01)
    # +7.5% on A, +1% on B, 1% to enter, 1% of (0.675 + 0.26) to exit
    assert result.total_return == pytest.approx(0.075 + 0.01 - 0.01 - 0.00935)
    assert result.trades[0].closed
    assert result.win_rate == 1


def test_equal_legs_cancel_a_market_wide_move():
    move = [100, 100, 130, 80, 150]
    assert run(move, move, [1, 1, 1, 1, 1]).total_return == pytest.approx(0)


def test_reversal_charges_both_trades_and_compounds():
    result = run([100, 100, 110, 99], [100] * 4, [1, -1, -1, -1], cost=0.001)
    first, second = result.trades
    assert first.exit_date == second.entry_date
    assert (first.closed, second.closed) == (True, False)
    assert result.equity.iloc[-1] == pytest.approx((1 + first.pnl) * (1 + second.pnl))
    assert first.pnl == pytest.approx(0.05 - 0.001 - 0.001 * 1.05)


def test_no_trades_means_flat_equity_and_zero_scores():
    result = run([100, 101, 102], [100, 99, 98], [0, 0, 0])
    assert result.equity.eq(1).all()
    assert (result.sharpe, result.win_rate, result.max_drawdown) == (0, 0, 0)


def test_market_beta_recovers_a_known_exposure():
    rng = np.random.default_rng(0)
    first = 100 * np.cumprod(1 + rng.normal(0, 0.001, 300))
    # Long A, tiny short B: a rise in A of 1% is a gain of nearly 1%.
    result = run(first, [100] * 300, [1] * 300, beta=1e-6)
    market = pd.Series(first, index=result.equity.index)
    assert result.market_beta(market) == pytest.approx(1, abs=0.05)
