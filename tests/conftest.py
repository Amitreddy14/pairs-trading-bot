import pandas as pd
import pytest

from pairs_trading.data import demo_prices


@pytest.fixture(scope="session")
def demo() -> pd.DataFrame:
    return demo_prices()
