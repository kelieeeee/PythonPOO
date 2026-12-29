"""Univers d'investissement : quels actifs sont éligibles à une date de rebalancement.

Règle unique, appliquée partout de la même façon : un actif est éligible à la date t si
  1. il appartient à l'univers (marché entier ou thème CoinGecko choisi) ;
  2. il a un prix à la date t ;
  3. il a au moins `max(min_history_days, required_history)` prix observés jusqu'à t inclus.
Seules les données antérieures ou égales à t sont lues (pas d'anticipation).
"""
from abc import ABC, abstractmethod

import pandas as pd

from crypto_backtest.exceptions import ConfigError, DataNotFoundError
from crypto_backtest.data.base_data import STABLE_PAIRS, DataSource

class Universe(ABC):
    """Classe abstraite : une sous-classe dit d'où viennent les candidats."""

    def __init__(self, min_history_days: int = 30, include_stables: bool = False):
        if min_history_days < 1:
            raise ConfigError(f"min_history_days doit être >= 1 (reçu : {min_history_days}).")
        self.min_history_days = min_history_days
        self.include_stables = include_stables

    @abstractmethod
    def candidates(self, prices: pd.DataFrame) -> list[str]:
        """Paires qui appartiennent à l'univers (avant filtres de données)."""


    def eligible(self, prices: pd.DataFrame, date, required_history: int = 0,
                 market_caps: pd.DataFrame | None = None) -> list[str]:
        """Paires éligibles à `date`. `required_history` = historique exigé par les briques.
        Si `market_caps` est fourni (une brique les utilise), il faut aussi une market cap à `date`."""
        date = pd.Timestamp(date)
        if date not in prices.index:
            raise DataNotFoundError(f"Pas de prix à la date {date.date()}.")
        needed = max(self.min_history_days, required_history)
        candidates = [p for p in self.candidates(prices)
              if self.include_stables or p not in STABLE_PAIRS]
        window = prices.loc[:date, candidates]    # on ne regarde jamais après `date`
        ok = (window.count() >= needed) & window.iloc[-1].notna()

        if market_caps is not None:
            if date not in market_caps.index:
                return []
            ok &= market_caps.loc[date].reindex(window.columns).notna()    
        return window.columns[ok].tolist()
    

class MarketUniverse(Universe):
    """Toutes les paires disponibles."""

    def candidates(self, prices: pd.DataFrame) -> list[str]:
        return list(prices.columns)


class ThemeUniverse(Universe):
    """Paires appartenant à au moins un des thèmes CoinGecko demandés (union)."""

    def __init__(self, themes: str | list[str], data_source: DataSource,
             min_history_days: int = 30, include_stables: bool = False):
        super().__init__(min_history_days, include_stables)
        self.themes = [themes] if isinstance(themes, str) else list(themes)
        if not self.themes:
            raise ConfigError("Au moins un thème est requis.")
        members: dict[str, None] = {}   # un dict garde l'ordre et supprime les doublons
        for theme in self.themes:
            members.update(dict.fromkeys(data_source.get_theme_members(theme)))
        self._members = list(members)
        if not self._members:
            raise DataNotFoundError(
                f"Les thèmes {self.themes} ne contiennent aucun actif coté en USDT sur Binance.")

    def candidates(self, prices: pd.DataFrame) -> list[str]:
        return [p for p in self._members if p in prices.columns]
