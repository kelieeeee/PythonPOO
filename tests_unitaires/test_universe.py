
import pandas as pd
import pytest
from unittest.mock import Mock

from crypto_backtest.backtest.universe import MarketUniverse, ThemeUniverse
from crypto_backtest.exceptions import ConfigError, DataNotFoundError


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "BTC": [100, 110, 120],
            "ETH": [100, 105, 110],
            "SOL": [100, 90, 80],
        },
        index=pd.date_range("2026-01-01", periods=3),
    )


def test_market_universe_returns_all_eligible_assets(prices):
    universe = MarketUniverse(min_history_days=2)

    result = universe.eligible(prices, "2026-01-03")

    assert result == ["BTC", "ETH", "SOL"]


def test_universe_excludes_assets_without_enough_history(prices):
    universe = MarketUniverse(min_history_days=3)

    prices.loc["2026-01-02", "SOL"] = None

    result = universe.eligible(prices, "2026-01-03")

    assert result == ["BTC", "ETH"]


def test_universe_excludes_assets_without_price_on_rebalance_date(prices):
    universe = MarketUniverse(min_history_days=2)

    prices.loc["2026-01-03", "SOL"] = None

    result = universe.eligible(prices, "2026-01-03")

    assert result == ["BTC", "ETH"]


def test_universe_uses_required_history(prices):
    universe = MarketUniverse(min_history_days=2)

    result = universe.eligible(
        prices,
        "2026-01-03",
        required_history=3,
    )

    assert result == ["BTC", "ETH", "SOL"]


def test_universe_rejects_missing_rebalance_date(prices):
    universe = MarketUniverse(min_history_days=2)

    with pytest.raises(DataNotFoundError):
        universe.eligible(prices, "2026-01-05")


def test_universe_excludes_assets_without_market_cap(prices):
    universe = MarketUniverse(min_history_days=2)

    market_caps = pd.DataFrame(
        {
            "BTC": [1000],
            "ETH": [500],
            "SOL": [None],
        },
        index=[pd.Timestamp("2026-01-03")],
    )

    result = universe.eligible(
        prices,
        "2026-01-03",
        market_caps=market_caps,
    )

    assert result == ["BTC", "ETH"]


def test_universe_returns_empty_if_market_caps_date_is_missing(prices):
    universe = MarketUniverse(min_history_days=2)

    market_caps = pd.DataFrame(
        {"BTC": [1000]},
        index=[pd.Timestamp("2026-01-02")],
    )

    result = universe.eligible(
        prices,
        "2026-01-03",
        market_caps=market_caps,
    )

    assert result == []


def test_universe_rejects_invalid_min_history():
    with pytest.raises(ConfigError):
        MarketUniverse(min_history_days=0)



def test_theme_universe_combines_themes_without_duplicates(prices):
    source = Mock()
    source.get_theme_members.side_effect = [
        ["BTC", "ETH"],
        ["ETH", "SOL"],
    ]

    universe = ThemeUniverse(
        ["bitcoin", "ethereum"],
        source,
        min_history_days=2,
    )

    result = universe.candidates(prices)

    assert result == ["BTC", "ETH", "SOL"]


def test_theme_universe_rejects_empty_themes():
    source = Mock()

    with pytest.raises(ConfigError):
        ThemeUniverse([], source)


def test_theme_universe_rejects_themes_without_members():
    source = Mock()
    source.get_theme_members.return_value = []

    with pytest.raises(DataNotFoundError):
        ThemeUniverse("empty_theme", source)
