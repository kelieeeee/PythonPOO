"""Sélections concrètes. Chaque classe s'enregistre sous le nom utilisé dans la config."""
import pandas as pd

from crypto_backtest.backtest.base_backtest import (MarketData, Selection, price_window,
                                          register_selection)
from crypto_backtest.exceptions import (ConfigError, DataNotFoundError,
                                        MarketCapHistoryUnavailableError)


def _check_n(n: int) -> None:
    if n < 1:
        raise ConfigError(f"n doit être >= 1 (reçu : {n}).")


def _check_params(n: int, lookback: int) -> None:
    _check_n(n)
    if lookback < 1:
        raise ConfigError(f"lookback doit être >= 1 (reçu : {lookback}).")


@register_selection("top_market_cap")
class TopMarketCap(Selection):
    """Les N plus grosses capitalisations à la date de rebalancement."""
    label = "Plus grosses market caps"
    requires_market_cap = True
    required_params =("n",)
    def __init__(self, n: int):
        _check_n(n)
        self.n = n

    def select(self, date: pd.Timestamp, pairs: list[str], data: MarketData) -> list[str]:
        caps = data.market_caps
        if date < caps.index.min():
            raise MarketCapHistoryUnavailableError(
                f"Market caps disponibles à partir du {caps.index.min().date()} seulement "
                f"(rebalancement demandé : {date.date()}).")
        if date not in caps.index:
            raise DataNotFoundError(f"Pas de market cap à la date {date.date()}.")
        row = caps.loc[date, caps.columns.intersection(pairs)].dropna()
        if len(row) < self.n:
            raise DataNotFoundError(
                f"{date.date()} : seulement {len(row)} actifs avec market cap pour n={self.n}.")
        return row.nlargest(self.n).index.tolist()


@register_selection("momentum")
class Momentum(Selection):
    """Les N meilleurs rendements sur `lookback` jours."""
    label = "Momentum (meilleurs rendements)"
    required_params = ("n","lookback")
    def __init__(self, n: int, lookback: int):
        _check_params(n, lookback)
        self.n = n
        self.lookback = lookback
        self.required_history = lookback + 1       # L rendements = L+1 prix

    def select(self, date: pd.Timestamp, pairs: list[str], data: MarketData) -> list[str]:
        window = price_window(date, pairs, data, self.lookback + 1)
        score = window.iloc[-1] / window.iloc[0] - 1
        if len(score) < self.n:
            raise DataNotFoundError(f"{date.date()} : seulement {len(score)} actifs pour n={self.n}.")
        return score.nlargest(self.n).index.tolist()


@register_selection("low_volatility")
class LowVolatility(Selection):
    """Les N actifs de plus faible volatilité sur `lookback` jours."""
    label = "Plus faible volatilité"
    required_params = ("n","lookback")
    def __init__(self, n: int, lookback: int):
        _check_params(n, lookback)
        self.n = n
        self.lookback = lookback
        self.required_history = lookback + 1

    def select(self, date: pd.Timestamp, pairs: list[str], data: MarketData) -> list[str]:
        window = price_window(date, pairs, data, self.lookback + 1)
        vol = window.pct_change().std()
        if len(vol) < self.n:
            raise DataNotFoundError(f"{date.date()} : seulement {len(vol)} actifs pour n={self.n}.")
        return vol.nsmallest(self.n).index.tolist()
