
import pandas as pd
import pytest

from crypto_backtest.backtest import selections, weightings, constraints
from crypto_backtest.backtest.engine import rebalance_dates, run_backtest, _check_config, build_universe, target_weights
from crypto_backtest.backtest.universe import MarketUniverse, ThemeUniverse
from crypto_backtest.exceptions import ConfigError, DataNotFoundError
from crypto_backtest.backtest.selections import Momentum
from crypto_backtest.backtest.weightings import EqualWeighting
from crypto_backtest.backtest.constraints import MaxWeight



class FakeDataSource:
    def __init__(self, prices):
        self.prices = prices

    def get_prices(self, start, end):
        return self.prices


@pytest.fixture
def prices():
    return pd.DataFrame(
        {
            "BTC": [100, 110, 121, 133.1],
            "ETH": [100, 105, 126, 138.6],
        },
        index=pd.date_range("2026-01-01", periods=4),
    )


@pytest.fixture
def config():
    return {
        "start": "2026-01-02",
        "end": "2026-01-04",
        "universe": {
            "type": "market",
            "min_history_days": 2,
        },
        "strategy": {
            "selection": {
                "type": "momentum",
                "n": 1,
                "lookback": 1,
            },
            "weighting": {
                "type": "equal",
            },
        },
        "rebalance": "monthly",
    }


def _dates(result):
    return [d.strftime("%Y-%m-%d") for d in sorted(result)]


def test_rebalance_dates_monthly_every_month_from_the_start_date():
    dates = pd.date_range("2026-03-28", "2026-07-10")

    assert _dates(rebalance_dates(dates, "monthly")) == [
        "2026-03-28", "2026-04-28", "2026-05-28", "2026-06-28"]


def test_rebalance_dates_quarterly_every_three_months_from_the_start_date():
    dates = pd.date_range("2026-03-28", "2026-12-31")

    assert _dates(rebalance_dates(dates, "quarterly")) == [
        "2026-03-28", "2026-06-28", "2026-09-28", "2026-12-28"]


def test_rebalance_dates_weekly_every_seven_days_from_the_start_date():
    dates = pd.date_range("2026-03-04", "2026-03-31")

    assert _dates(rebalance_dates(dates, "weekly")) == [
        "2026-03-04", "2026-03-11", "2026-03-18", "2026-03-25"]


def test_rebalance_dates_daily_uses_every_date():
    dates = pd.date_range("2026-03-01", "2026-03-10")

    assert rebalance_dates(dates, "daily") == set(dates)


def test_rebalance_dates_always_include_the_start_date():
    dates = pd.date_range("2026-03-28", "2026-03-30")

    for frequency in ("daily", "weekly", "monthly", "quarterly"):
        assert pd.Timestamp("2026-03-28") in rebalance_dates(dates, frequency)
    assert _dates(rebalance_dates(dates, "monthly")) == ["2026-03-28"]


def test_rebalance_dates_month_end_start_does_not_drift():
    dates = pd.date_range("2026-01-31", "2026-06-30")

    assert _dates(rebalance_dates(dates, "monthly")) == [
        "2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30", "2026-05-31", "2026-06-30"]


def test_rebalance_dates_use_next_available_date_when_target_has_no_price():
    dates = pd.date_range("2026-03-28", "2026-05-31").drop(pd.Timestamp("2026-04-28"))

    assert _dates(rebalance_dates(dates, "monthly")) == [
        "2026-03-28", "2026-04-29", "2026-05-28"]


def test_run_backtest_selects_asset_with_best_momentum(prices, config):
    source = FakeDataSource(prices)

    result = run_backtest(config, source)

    date = pd.Timestamp("2026-01-02")

    assert result.target_weights.loc[date, "BTC"] == pytest.approx(1.0)
    assert "ETH" not in result.target_weights.columns


def test_run_backtest_applies_weights_from_next_day(prices, config):
    source = FakeDataSource(prices)

    result = run_backtest(config, source)

    assert result.track_record.loc["2026-01-02"] == pytest.approx(100.0)
    assert result.track_record.loc["2026-01-03"] == pytest.approx(110.0)


def test_run_backtest_rebalances_only_once_per_month(prices, config):
    source = FakeDataSource(prices)

    result = run_backtest(config, source)

    assert list(result.target_weights.index) == [
        pd.Timestamp("2026-01-02")]


def test_run_backtest_rejects_less_than_two_price_dates(prices, config):
    config["start"] = "2026-01-02"
    config["end"] = "2026-01-02 12:00:00"

    source = FakeDataSource(prices)

    with pytest.raises(DataNotFoundError):
        run_backtest(config, source)


def test_run_backtest_rejects_no_eligible_assets(prices, config):
    config["universe"]["min_history_days"] = 10

    source = FakeDataSource(prices)

    with pytest.raises(DataNotFoundError):
        run_backtest(config, source)


def test_run_backtest_rejects_invalid_configuration(prices, config):
    config["rebalance"] = "yearly"

    source = FakeDataSource(prices)

    with pytest.raises(ConfigError):
        run_backtest(config, source)


# tests de valid_config
@pytest.fixture
def valid_config():
    return {
        "start": "2026-01-01",
        "end": "2026-12-31",
        "universe": {"type": "market"},
        "strategy": {
            "selection": {"type": "momentum"},
            "weighting": {"type": "equal"},
        },
    }


def test_check_config_accepts_valid_config(valid_config):
    _check_config(valid_config)


def test_check_config_rejects_missing_required_key(valid_config):
    del valid_config["start"]

    with pytest.raises(ConfigError):
        _check_config(valid_config)


def test_check_config_rejects_missing_strategy_component(valid_config):
    del valid_config["strategy"]["weighting"]

    with pytest.raises(ConfigError):
        _check_config(valid_config)


def test_check_config_rejects_invalid_dates(valid_config):
    valid_config["start"] = "not-a-date"

    with pytest.raises(ConfigError):
        _check_config(valid_config)


def test_check_config_rejects_start_after_end(valid_config):
    valid_config["start"] = "2027-01-01"
    valid_config["end"] = "2026-01-01"

    with pytest.raises(ConfigError):
        _check_config(valid_config)


def test_check_config_rejects_invalid_initial_value(valid_config):
    valid_config["initial_value"] = 0

    with pytest.raises(ConfigError):
        _check_config(valid_config)


def test_check_config_rejects_invalid_rebalance_frequency(valid_config):
    valid_config["rebalance"] = "yearly"

    with pytest.raises(ConfigError):
        _check_config(valid_config)



def test_build_universe_creates_market_universe():
    universe = build_universe(
        {"type": "market", "min_history_days": 10},
        None,
    )

    assert isinstance(universe, MarketUniverse)
    assert universe.min_history_days == 10


def test_build_universe_creates_theme_universe():
    class FakeDataSource:
        def get_theme_members(self, theme):
            return ["BTC", "ETH"]

    universe = build_universe(
        {"type": "theme", "themes": ["defi"]},
        FakeDataSource(),
    )

    assert isinstance(universe, ThemeUniverse)
    assert universe.themes == ["defi"]
    assert universe.candidates(
        pd.DataFrame(columns=["BTC", "ETH"])
    ) == ["BTC", "ETH"]


def test_build_universe_rejects_missing_themes():
    with pytest.raises(ConfigError):
        build_universe({"type": "theme"}, None)


def test_build_universe_rejects_unknown_type():
    with pytest.raises(ConfigError):
        build_universe({"type": "unknown"}, None)


def test_build_universe_rejects_theme_without_members():
    class FakeDataSource:
        def get_theme_members(self, theme):
            return []

    with pytest.raises(DataNotFoundError):
        build_universe(
            {"type": "theme", "themes": ["empty"]},
            FakeDataSource(),
        )

# test de target_weights
@pytest.fixture
def market_data():
    prices = pd.DataFrame(
        {
            "BTC": [100, 110, 120],
            "ETH": [100, 105, 110],
            "SOL": [100, 90, 80],
        },
        index=pd.date_range("2026-01-01", periods=3),
    )

    return prices


def test_target_weights_selects_best_asset(market_data):
    date = pd.Timestamp("2026-01-03")

    result = target_weights(
        date,
        market_data,
        None,
        MarketUniverse(min_history_days=2),
        Momentum(n=1, lookback=2),
        EqualWeighting(),
        [],
    )

    assert result.to_dict() == {"BTC": 1.0}


def test_target_weights_applies_constraints(market_data):
    date = pd.Timestamp("2026-01-03")

    result = target_weights(
        date,
        market_data,
        None,
        MarketUniverse(min_history_days=2),
        Momentum(n=2, lookback=2),
        EqualWeighting(),
        [MaxWeight(limit=0.6)],
    )

    assert result.sum() == pytest.approx(1.0)
    assert (result <= 0.6).all()


def test_target_weights_rejects_no_eligible_assets(market_data):
    date = pd.Timestamp("2026-01-03")

    prices = market_data.copy()
    prices.loc[date] = None

    with pytest.raises(DataNotFoundError):
        target_weights(
            date,
            prices,
            None,
            MarketUniverse(min_history_days=2),
            Momentum(n=1, lookback=2),
            EqualWeighting(),
            [],
        )


def test_run_backtest_applies_stablecoin_cap():
    prices = pd.DataFrame(
        {
            "BTCUSDT": [100, 110, 120, 130],
            "ETHUSDT": [100, 105, 110, 115],
            "SOLUSDT": [100, 103, 106, 109],
            "USDCUSDT": [1, 1, 1, 1],
            "DAIUSDT": [1, 1, 1, 1],
        },
        index=pd.date_range("2026-01-01", periods=4),
    )

    config = {
        "start": "2026-01-02",
        "end": "2026-01-04",
        "universe": {
            "type": "market",
            "min_history_days": 2,
            "include_stables": True,
        },
        "strategy": {
            "selection": {
                "type": "momentum",
                "n": 5,
                "lookback": 1,
            },
            "weighting": {
                "type": "equal",
            },
            "constraints": [
                {
                    "type": "max_stable",
                    "limit": 0.20,
                    "max_weight": 0.30,
                },
                {
                    "type": "max_weight",
                    "limit": 0.30,
                },
            ],
        },
        "rebalance": "monthly",
    }

    result = run_backtest(config, source=FakeDataSource(prices))

    weights = result.target_weights.iloc[0]

    # Tous les actifs sont bien sélectionnés.
    assert len(weights) == 5

    # Le portefeuille totalise 100 %.
    assert weights.sum() == pytest.approx(1.0)

    # Le poids total des stablecoins ne dépasse pas 20 %.
    stable_weights = weights[["USDCUSDT", "DAIUSDT"]]
    assert stable_weights.sum() == pytest.approx(0.20)

    # Chaque actif respecte le plafond individuel de 30 %.
    assert (weights <= 0.30 + 1e-12).all()

    # Les cryptos récupèrent proportionnellement le poids libéré.
    crypto_weights = weights[["BTCUSDT", "ETHUSDT", "SOLUSDT"]]
    assert crypto_weights.sum() == pytest.approx(0.80)
    assert all(w == pytest.approx(0.80 / 3)
        for w in crypto_weights
    )
