from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_backtest.exceptions import (DataError, DataNotFoundError,
                                        MarketCapHistoryUnavailableError)
from crypto_backtest.data.base_data import DataSource


class CsvDataSource(DataSource):
    """Lit les CSV téléchargés : prices, market_caps, categories, mapping."""

    def __init__(self, directory, prices_file="prices.csv", market_caps_file="marketcap.csv",
                 themes_file="categories.csv", mapping_file="mapping.csv"):
        self.directory = Path(directory)
        self.prices_file = prices_file
        self.market_caps_file = market_caps_file
        self.themes_file = themes_file
        self.mapping_file = mapping_file

    # --- lecture (paresseuse, une seule fois) ---
    def _read(self, filename: str, **kwargs) -> pd.DataFrame:
        path = self.directory / filename
        if not path.exists():
            raise DataNotFoundError(f"Fichier CSV introuvable : {path}")
        return pd.read_csv(path, encoding="utf-8", **kwargs)

    @cached_property
    def _prices(self) -> pd.DataFrame:
        df = self._read(self.prices_file, index_col="date", parse_dates=True)
        return df.sort_index()

    @cached_property
    def _market_caps(self) -> pd.DataFrame:
        df = self._read(self.market_caps_file, index_col="date", parse_dates=True)
        # une market cap de 0 est une donnée manquante, pas une vraie valeur
        return df.sort_index().replace(0, np.nan)

    @cached_property
    def _themes(self) -> pd.DataFrame:
        return self._read(self.themes_file, dtype=str, low_memory=False)

    @cached_property
    def _coin_to_pair(self) -> dict:
        m = self._read(self.mapping_file)
        if not m["coin_id"].is_unique:
            raise DataError("Le mapping contient des coin_id en double.")
        return dict(zip(m["coin_id"], m["symbol"]))

    # --- interface DataSource ---
    @staticmethod
    def _slice(df: pd.DataFrame, start, end, what: str) -> pd.DataFrame:
        out = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if out.empty:
            raise DataNotFoundError(f"Aucune donnée de {what} entre {start} et {end}.")
        return out

    def get_prices(self, start, end) -> pd.DataFrame:
        return self._slice(self._prices, start, end, "prix")

    def get_market_caps(self, start, end) -> pd.DataFrame:
        first = self._market_caps.index.min()
        if pd.Timestamp(start) < first:
            raise MarketCapHistoryUnavailableError(
                f"Market caps disponibles à partir du {first.date()} seulement "
                f"(début demandé : {pd.Timestamp(start).date()}).")
        return self._slice(self._market_caps, start, end, "market cap")

    def list_themes(self) -> list[str]:
        return list(self._themes.columns)

    def get_theme_members(self, theme: str) -> list[str]:
        if theme not in self._themes.columns:
            raise DataNotFoundError(f"Thème inconnu : {theme}")
        coin_ids = self._themes[theme].dropna()
        pairs = (self._coin_to_pair.get(c) for c in coin_ids)
        # on garde les membres cotés en USDT sur Binance ET présents dans les prix
        return [p for p in pairs if p is not None and p in self._prices.columns]
