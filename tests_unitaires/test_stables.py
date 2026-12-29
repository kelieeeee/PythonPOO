import pandas as pd
import pytest

from crypto_backtest.backtest.constraints import MaxStable
from crypto_backtest.backtest.universe import MarketUniverse


def test_inclusion_des_stables():
    dates = pd.date_range("2026-01-01", periods=40)
    prices = pd.DataFrame({"BTCUSDT": 100.0, "USDCUSDT": 1.0}, index=dates)
    assert MarketUniverse(30).eligible(prices, dates[-1]) == ["BTCUSDT"]
    assert len(MarketUniverse(30, True).eligible(prices, dates[-1])) == 2


def test_plafond_des_stables():
    w = MaxStable(0.2).apply(pd.Series({"BTCUSDT": 0.25, "ETHUSDT": 0.25, "USDCUSDT": 0.5}))
    assert w["USDCUSDT"] == pytest.approx(0.2)
    assert w["BTCUSDT"] == pytest.approx(0.4)
    assert w.sum() == pytest.approx(1.0)