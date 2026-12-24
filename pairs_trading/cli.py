"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pairs_trading.analysis import Settings, analyse
from pairs_trading.chart import pair_chart
from pairs_trading.data import DEFAULT_MARKET, DEFAULT_PAIR, demo_prices, download

DEFAULTS = Settings()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        prices = (
            demo_prices()
            if args.demo
            else download(args.pair[0], args.pair[1], args.market, args.start, args.end)
        )
        analysis = analyse(
            prices,
            Settings(
                window=args.window,
                entry=args.entry,
                exit_level=args.exit,
                max_leg_ratio=args.max_leg_ratio,
                cost=args.cost_bps / 10_000,
                only_cointegrated=args.only_cointegrated,
            ),
        )
    except ValueError as exc:  # DataError, or settings that contradict each other
        print(f"error: {exc}", file=sys.stderr)
        return 1

    test = analysis.test
    print(f"{analysis.first} and {analysis.second}, {len(prices):,} days")
    print(f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}\n")
    print(f"Cointegrated at 5%?   {'yes' if test.cointegrated else 'NO'}")
    print(f"  p-value             {test.p_value:.3f} ({test.reverse_p_value:.3f} swapped)")
    print(f"  return correlation  {test.correlation:.2f}")
    print(f"  half-life of a gap  {test.half_life:.0f} days\n")
    for name, value in analysis.summary().items():
        print(f"{name:<15}{value:>8}")
    print(f"\nLatest z-score {analysis.signals['z'].iloc[-1]:+.2f}: {analysis.latest}")
    pair_chart(analysis).write_html(args.output)
    print(f"Chart saved to {args.output}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pairs-trading",
        description="Test a pair for cointegration, then backtest z-score trades on its spread.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pair", nargs=2, default=list(DEFAULT_PAIR), metavar=("FIRST", "SECOND"))
    parser.add_argument("--market", default=DEFAULT_MARKET, help="index used to measure beta")
    parser.add_argument("--start", type=date.fromisoformat, help="YYYY-MM-DD (2015-01-01 if unset)")
    parser.add_argument("--end", type=date.fromisoformat, help="YYYY-MM-DD (yesterday if unset)")
    parser.add_argument("--demo", action="store_true", help="use a simulated pair, offline")
    parser.add_argument("--window", type=int, default=DEFAULTS.window, help="days to look back")
    parser.add_argument("--entry", type=float, default=DEFAULTS.entry, help="z-score to enter at")
    parser.add_argument("--exit", type=float, default=DEFAULTS.exit_level, help="z-score to exit")
    parser.add_argument(
        "--max-leg-ratio",
        type=float,
        default=DEFAULTS.max_leg_ratio,
        help="skip trades where one leg is larger than this times the other",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=DEFAULTS.cost * 10_000,
        help="cost each way, in hundredths of a percent of the value traded",
    )
    parser.add_argument(
        "--only-cointegrated",
        action="store_true",
        help="enter only when the last WINDOW days pass the cointegration test",
    )
    parser.add_argument("--output", type=Path, default=Path("pairs_trading.html"))
    return parser
