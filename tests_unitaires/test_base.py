
import pandas as pd
import pytest

from crypto_backtest.backtest.base_backtest import (MarketData, build, price_window, get_required_params)
from crypto_backtest.backtest import selections, weightings, constraints
from crypto_backtest.exceptions import ConfigError, DataNotFoundError


def test_build_creates_momentum():
    selection = build(
        "selection",
        {"type": "momentum", "n": 2, "lookback": 30},
    )

    assert isinstance(selection, selections.Momentum)
    assert selection.n == 2
    assert selection.lookback == 30


def test_build_rejects_missing_type():
    with pytest.raises(ConfigError):
        build("selection", {"n": 2, "lookback": 30})


def test_build_rejects_unknown_selection():
    with pytest.raises(ConfigError):
        build("selection", {"type": "unknown"})


def test_build_rejects_invalid_parameters():
    with pytest.raises(ConfigError):
        build("selection", {"type": "momentum", "n": 2})


def test_get_required_params():
    assert get_required_params("selection", "momentum") == (
        "n", "lookback"
    )


def test_price_window_returns_last_prices():
    prices = pd.DataFrame(
        {"BTC": [100, 110, 120, 130]},
        index=pd.date_range("2026-01-01", periods=4),
    )
    data = MarketData(prices=prices, market_caps=pd.DataFrame())

    result = price_window(
        pd.Timestamp("2026-01-04"),
        ["BTC"],
        data,
        length=2,
    )

    assert result["BTC"].tolist() == [120, 130]


def test_price_window_does_not_use_future_prices():
    prices = pd.DataFrame(
        {"BTC": [100, 110, 120, 130]},
        index=pd.date_range("2026-01-01", periods=4),
    )
    data = MarketData(prices=prices, market_caps=pd.DataFrame())

    result = price_window(
        pd.Timestamp("2026-01-03"),
        ["BTC"],
        data,
        length=2,
    )

    assert result["BTC"].tolist() == [110, 120]


def test_price_window_rejects_insufficient_history():
    prices = pd.DataFrame(
        {"BTC": [100, 110]},
        index=pd.date_range("2026-01-01", periods=2),
    )
    data = MarketData(prices=prices, market_caps=pd.DataFrame())

    with pytest.raises(DataNotFoundError):
        price_window(
            pd.Timestamp("2026-01-02"),
            ["BTC"],
            data,
            length=3,
        )
