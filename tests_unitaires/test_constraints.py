
import pandas as pd
import pytest

from crypto_backtest.backtest.constraints import MaxWeight, MaxStable
from crypto_backtest.exceptions import ConfigError


def test_max_weight_caps_weights_and_redistributes_excess():
    constraint = MaxWeight(limit=0.5)

    weights = pd.Series(
        {"BTC": 0.6, "ETH": 0.3, "SOL": 0.1}
    )

    result = constraint.apply(weights)

    assert result["BTC"] == pytest.approx(0.5)
    assert result["ETH"] == pytest.approx(0.375)
    assert result["SOL"] == pytest.approx(0.125)

    assert result.sum() == pytest.approx(1.0)
    assert (result <= 0.5).all()


def test_max_weight_rejects_impossible_constraint():
    constraint = MaxWeight(limit=0.3)

    weights = pd.Series(
        {"BTC": 0.5, "ETH": 0.3, "SOL": 0.2}
    )

    with pytest.raises(ConfigError):
        constraint.apply(weights)


def test_max_weight_rejects_invalid_limit():
    with pytest.raises(ConfigError):
        MaxWeight(limit=0)


def test_constraints_respect_priority_regardless_of_declaration_order():
    weights = pd.Series({
        "BTCUSDT": 0.25,
        "ETHUSDT": 0.25,
        "SOLUSDT": 0.10,
        "USDCUSDT": 0.25,
        "DAIUSDT": 0.15,
    })

    constraints = [
        MaxStable(limit=0.20, max_weight=0.30),
        MaxWeight(limit=0.30),
    ]

    # Même logique que dans engine.py
    for constraint in sorted(constraints, key=lambda c: c.priority):
        weights = constraint.apply(weights)

    stable = weights.index.isin(
        ["USDCUSDT", "DAIUSDT"]
    )

    assert weights.sum() == pytest.approx(1.0)
    assert weights.max() <= 0.30 + 1e-12
    assert weights[stable].sum() == pytest.approx(0.20)


def test_max_stable_rejects_portfolio_with_only_stablecoins():
    constraint = MaxStable(limit=0.20)

    weights = pd.Series({
        "USDCUSDT": 0.60,
        "DAIUSDT": 0.40,
    })

    with pytest.raises(ConfigError, match="Pas assez de cryptos"):
        constraint.apply(weights)


def test_max_stable_rejects_insufficient_crypto_capacity():
    weights = pd.Series({
        "BTCUSDT": 0.20,
        "ETHUSDT": 0.20,
        "USDCUSDT": 0.60,
    })

    constraint = MaxStable(limit=0.20, max_weight=0.30)

    with pytest.raises(ConfigError, match="Pas assez de cryptos"):
        constraint.apply(weights)


def test_max_stable_does_nothing_without_stablecoins():
    weights = pd.Series({
        "BTCUSDT": 0.40,
        "ETHUSDT": 0.35,
        "SOLUSDT": 0.25,
    })

    constraint = MaxStable(limit=0.20)
    result = constraint.apply(weights)
    pd.testing.assert_series_equal(result, weights)


def test_max_stable_does_nothing_when_below_limit():
    weights = pd.Series({
        "BTCUSDT": 0.40,
        "ETHUSDT": 0.35,
        "USDCUSDT": 0.15,
        "DAIUSDT": 0.10,
    })

    constraint = MaxStable(limit=0.30)
    result = constraint.apply(weights)
    pd.testing.assert_series_equal(result, weights)