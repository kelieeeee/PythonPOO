
import pandas as pd
import pytest

from crypto_backtest.backtest.base_backtest import MarketData
from crypto_backtest.backtest.selections import (Momentum,LowVolatility, TopMarketCap)
from crypto_backtest.exceptions import (ConfigError, DataNotFoundError)


DATE = pd.Timestamp("2026-01-03")


@pytest.fixture
def market_data():
    """Données fictives utilisées par plusieurs tests."""
    prices = pd.DataFrame(
    {
        "BTC": [100, 110, 120],
        "ETH": [100, 105, 110.25],
        "SOL": [100, 90, 80],
    },
    index=pd.date_range("2026-01-01", periods=3))

    market_caps = pd.DataFrame(
        {
            "BTC": [1000],
            "ETH": [500],
            "SOL": [200],
        },
        index=[DATE],
    )

    return MarketData(prices=prices, market_caps=market_caps)


def test_momentum_selects_best_performing_asset(market_data):
    selection = Momentum(n=1, lookback=2)

    result = selection.select(
        DATE, ["BTC", "ETH", "SOL"], market_data
    )

    assert result == ["BTC"]


def test_low_volatility_selects_most_stable_asset(market_data):
    selection = LowVolatility(n=1, lookback=2)

    result = selection.select(
        DATE, ["BTC", "ETH", "SOL"], market_data
    )

    assert result == ["ETH"]


def test_top_market_cap_selects_largest_assets(market_data):
    selection = TopMarketCap(n=2)

    result = selection.select(
        DATE, ["BTC", "ETH", "SOL"], market_data
    )

    assert result == ["BTC", "ETH"]


def test_selection_rejects_invalid_n():
    with pytest.raises(ConfigError):
        Momentum(n=0, lookback=10)


def test_selection_rejects_insufficient_price_history():
    selection = Momentum(n=1, lookback=10)

    data = MarketData(
        prices=pd.DataFrame(
            {"BTC": [100, 110]},
            index=pd.date_range("2026-01-01", periods=2),
        ),
        market_caps=pd.DataFrame(),
    )

    with pytest.raises(DataNotFoundError):
        selection.select(
            pd.Timestamp("2026-01-02"), ["BTC"], data
        )
