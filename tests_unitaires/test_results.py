
import numpy as np
import pandas as pd
import pytest

from crypto_backtest.backtest.results import compute_metrics
from crypto_backtest.exceptions import DataNotFoundError


def test_compute_total_return():
    track_record = pd.Series(
        [100, 110, 120],
        index=pd.date_range("2026-01-01", periods=3),
    )

    result = compute_metrics(track_record)

    assert result["total_return"] == pytest.approx(0.20)


def test_compute_annualized_return():
    track_record = pd.Series(
        [100, 110],
        index=pd.to_datetime(["2025-01-01", "2026-01-01"]),
    )

    result = compute_metrics(track_record)

    expected = 1.10 ** (365 / 365) - 1

    assert result["annualized_return"] == pytest.approx(expected)


def test_compute_annualized_volatility():
    track_record = pd.Series(
        [100, 110, 99],
        index=pd.date_range("2026-01-01", periods=3),
    )

    result = compute_metrics(track_record)

    daily_returns = track_record.pct_change().dropna()
    expected = daily_returns.std() * np.sqrt(365)

    assert result["annualized_volatility"] == pytest.approx(expected)


def test_compute_max_drawdown():
    track_record = pd.Series(
        [100, 120, 90, 110],
        index=pd.date_range("2026-01-01", periods=4),
    )

    result = compute_metrics(track_record)

    assert result["max_drawdown"] == pytest.approx(-0.25)


def test_compute_sharpe_ratio():
    track_record = pd.Series(
        [100, 110, 99, 108.9],
        index=pd.date_range("2026-01-01", periods=4),
    )

    result = compute_metrics(track_record, risk_free_rate=0.02)

    expected = (
        result["annualized_return"] - 0.02
    ) / result["annualized_volatility"]

    assert result["sharpe_ratio"] == pytest.approx(expected)


def test_compute_sharpe_ratio_with_zero_volatility():
    track_record = pd.Series(
        [100, 100, 100],
        index=pd.date_range("2026-01-01", periods=3),
    )

    result = compute_metrics(track_record)

    assert np.isnan(result["sharpe_ratio"])


def test_compute_metrics_rejects_insufficient_data():
    track_record = pd.Series(
        [100],
        index=pd.to_datetime(["2026-01-01"]),
    )

    with pytest.raises(DataNotFoundError):
        compute_metrics(track_record)
