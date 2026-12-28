import pandas as pd
import pytest

from crypto_backtest.backtest.constraints import StableSleeve
from crypto_backtest.backtest.universe import MarketUniverse
from crypto_backtest.exceptions import ConfigError


def test_stable_jamais_eligible():
    dates = pd.date_range("2026-01-01", periods=40)
    prices = pd.DataFrame({"BTCUSDT": 100.0, "USDCUSDT": 1.0}, index=dates)
    assert MarketUniverse(30).eligible(prices, dates[-1]) == ["BTCUSDT"]


def test_part_stable():
    w = StableSleeve(0.2).apply(pd.Series({"BTCUSDT": 0.5, "ETHUSDT": 0.5}))
    assert w["USDCUSDT"] == pytest.approx(0.2)
    assert w["BTCUSDT"] == pytest.approx(0.4)
    assert w.sum() == pytest.approx(1.0)


def test_part_invalide():
    with pytest.raises(ConfigError):
        StableSleeve(1.0)