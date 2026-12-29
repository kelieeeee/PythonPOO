"""Pondérations concrètes. Chaque classe s'enregistre sous le nom utilisé dans la config."""
import pandas as pd

from crypto_backtest.backtest.base_backtest import (MarketData, Weighting, price_window,
                                          register_weighting)
from crypto_backtest.exceptions import ConfigError, DataNotFoundError


@register_weighting("equal")
class EqualWeighting(Weighting):
    """1/N pour chaque actif sélectionné."""
    label = "Équipondérée"
    required_params = ()
    def weights(self, date: pd.Timestamp, selected: list[str], data: MarketData) -> pd.Series:
        if not selected: # s'il n'y a aucun titre selectionné
            raise DataNotFoundError("Aucun actif sélectionné pour la pondération.")
        return pd.Series(1 / len(selected), index=selected)


@register_weighting("market_cap")
class MarketCapWeighting(Weighting):
    """Poids proportionnels à la market cap à la date de rebalancement."""
    label = "Pondérée par la market cap"
    requires_market_cap = True
    required_params = ()
    def weights(self, date: pd.Timestamp, selected: list[str], data: MarketData) -> pd.Series:
        caps = data.market_caps
        if date not in caps.index:
            raise DataNotFoundError(f"Pas de market cap à la date {date.date()}.")
        row = caps.loc[date, selected]
        if row.isna().any():
            raise DataNotFoundError(
                f"{date.date()} : market cap manquante pour {row[row.isna()].index.tolist()}.")
        return row / row.sum()


    
@register_weighting("inverse_volatility")
class InverseVolatilityWeighting(Weighting):
    """Poids proportionnels à 1 / volatilité sur `lookback` jours."""
    label = "Inverse de la volatilité"
    required_params = ("lookback",)
    
    def __init__(self, lookback: int):
        if lookback < 1:
            raise ConfigError(f"lookback doit être >= 1 (reçu : {lookback}).")
        self.lookback = lookback
        self.required_history = lookback + 1

    def weights(self, date: pd.Timestamp, selected: list[str], data: MarketData) -> pd.Series:
        window = price_window(date, selected, data, self.lookback + 1)
        vol = window.pct_change().std().reindex(selected)
        if vol.isna().any() or (vol <= 0).any():
            bad = vol[vol.isna() | (vol == 0)].index.tolist()
            raise DataNotFoundError(f"{date.date()} : volatilité inutilisable pour {bad}.")
        inv = 1 / vol
        return inv / inv.sum()
