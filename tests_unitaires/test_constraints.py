
import pandas as pd
import pytest

from crypto_backtest.backtest.constraints import MaxWeight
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
