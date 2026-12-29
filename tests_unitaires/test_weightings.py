
import pandas as pd
import pytest

from crypto_backtest.backtest.base_backtest import MarketData
from crypto_backtest.backtest.weightings import (EqualWeighting, MarketCapWeighting, InverseVolatilityWeighting)
from crypto_backtest.exceptions import (ConfigError, DataNotFoundError)


DATE = pd.Timestamp("2026-01-04")


@pytest.fixture
def market_data():
    prices = pd.DataFrame(
        {
            "BTC": [100, 101, 100, 101],
            "ETH": [100, 120, 90, 130],
        },
        index=pd.date_range("2026-01-01", periods=4),
    )

    market_caps = pd.DataFrame(
        {
            "BTC": [1000],
            "ETH": [500],
        },
        index=[DATE],
    )

    return MarketData(prices=prices, market_caps=market_caps)


def test_equal_weighting_assigns_equal_weights(market_data):
    weighting = EqualWeighting()

    result = weighting.weights(
        DATE, ["BTC", "ETH"], market_data
    )

    assert result["BTC"] == pytest.approx(0.5)
    assert result["ETH"] == pytest.approx(0.5)
    assert result.sum() == pytest.approx(1.0)


def test_equal_weighting_rejects_empty_selection(market_data):
    weighting = EqualWeighting()

    with pytest.raises(DataNotFoundError):
        weighting.weights(DATE, [], market_data)


def test_market_cap_weighting(market_data):
    weighting = MarketCapWeighting()

    result = weighting.weights(
        DATE, ["BTC", "ETH"], market_data
    )

    assert result["BTC"] == pytest.approx(2 / 3)
    assert result["ETH"] == pytest.approx(1 / 3)
    assert result.sum() == pytest.approx(1.0)


def test_inverse_volatility_gives_more_weight_to_less_volatile_asset(
    market_data,
):
    weighting = InverseVolatilityWeighting(lookback=3)

    result = weighting.weights(
        DATE, ["BTC", "ETH"], market_data
    )

    assert result["BTC"] > result["ETH"]
    assert result.sum() == pytest.approx(1.0)


def test_inverse_volatility_rejects_invalid_lookback():
    with pytest.raises(ConfigError):
        InverseVolatilityWeighting(lookback=0)
