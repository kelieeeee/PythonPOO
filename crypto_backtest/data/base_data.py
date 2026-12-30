from abc import ABC, abstractmethod

import pandas as pd

# Paires de stablecoins et d'actifs adossés à une devise
STABLE_PAIRS = tuple(f"{c}USDT" for c in
                     ("USDC", "TUSD", "FDUSD", "USDP", "DAI", "BUSD", "USDE", "USD1", "XUSD",
                      "BFUSD", "RLUSD", "EUR", "EURI", "AEUR","RWUSD", "U", "USDS", "KGST"))


class DataSource(ABC):
    """Contrat commun des sources de données (CSV local, API en direct).

    Un actif est identifié par sa paire Binance (ex. "BTCUSDT") dans tout le framework.
    """

    @abstractmethod
    def get_prices(self, start, end) -> pd.DataFrame:
        """Clôtures quotidiennes : index = dates, colonnes = paires."""

    @abstractmethod
    def get_market_caps(self, start, end) -> pd.DataFrame:
        """Market caps quotidiennes (même forme). Lève MarketCapHistoryUnavailableError
        si `start` n'est pas couvert."""

    @abstractmethod
    def list_themes(self) -> list[str]:
        """Identifiants des thèmes CoinGecko disponibles."""

    @abstractmethod
    def get_theme_members(self, theme: str) -> list[str]:
        """Paires Binance appartenant au thème."""
