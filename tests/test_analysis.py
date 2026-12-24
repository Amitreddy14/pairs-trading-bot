from dataclasses import replace

import pytest

from pairs_trading.analysis import Settings, analyse
from pairs_trading.chart import pair_chart
from pairs_trading.data import DataError


def test_a_truly_cointegrated_pair_makes_money_market_neutrally(demo):
    result = analyse(demo)
    assert result.test.cointegrated
    assert result.backtest.sharpe > 0.8
    assert abs(result.market_beta) < 0.05
    assert len(result.trade_table()) == len(result.backtest.trades)


def test_past_trades_do_not_change_when_new_days_arrive(demo):
    settings = Settings(window=100, only_cointegrated=True)
    short, full = analyse(demo.iloc[:900], settings), analyse(demo, settings)
    assert short.backtest.trades
    assert short.positions.tolist() == full.positions.iloc[:900].tolist()
    assert short.backtest.equity.tolist() == pytest.approx(
        full.backtest.equity.iloc[: len(short.backtest.equity)].tolist()
    )


def test_the_filter_only_enters_when_the_window_passes(demo):
    settings = Settings(window=100)
    free = analyse(demo, settings)
    filtered = analyse(demo, replace(settings, only_cointegrated=True))
    assert 0 < len(filtered.backtest.trades) < len(free.backtest.trades)


def test_costs_reduce_the_return(demo):
    free, costly = (analyse(demo, Settings(cost=c)).backtest for c in (0, 0.002))
    assert costly.total_return < free.total_return


def test_too_little_history_is_explained(demo):
    with pytest.raises(DataError, match="too short"):
        analyse(demo.iloc[:200])
    with pytest.raises(DataError, match="at least 30"):
        analyse(demo, Settings(window=5))


def test_chart_marks_every_trade(demo):
    result = analyse(demo)
    markers = {t.name: len(t.x) for t in pair_chart(result).data if t.mode == "markers"}
    trades = result.backtest.trades
    assert markers["Exit"] == sum(t.closed for t in trades)
    assert markers["Long BANK-A, short BANK-B"] == sum(t.side > 0 for t in trades)
