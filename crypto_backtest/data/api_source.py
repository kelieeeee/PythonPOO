"""Source de données en direct : prix Binance, univers / thèmes / market caps CoinGecko.

Chaque récupération est mise en cache en CSV et réutilisée pendant la journée (UTC) :
un téléchargement interrompu reprend donc là où il s'est arrêté.
"""
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from binance.client import Client
from pycoingecko import CoinGeckoAPI

from crypto_backtest.data.base_data import DataSource
from crypto_backtest.exceptions import (DataNotFoundError,
                                        MarketCapHistoryUnavailableError, DataFetchError)

HISTORY_START = "2017-01-01"
MCAP_DAYS = 365          # limite du plan gratuit CoinGecko
PER_PAGE = 250



def _today() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None).normalize()


class ApiDataSource(DataSource):
    """Interroge les API publiques.

    symbols : paires à charger (ex. ["BTCUSDT", "ETHUSDT"]). None = toutes les paires USDT,
    ce qui est très long pour les market caps (un appel CoinGecko par actif).
    """

    def __init__(self, cache_dir="local_csv/api_cache", symbols=None, pause=13.0, retries=4,
                 binance_client=None, coingecko_client=None):
        self.cache_dir = Path(cache_dir)
        self.requested = None if symbols is None else list(dict.fromkeys(symbols))
        self.pause = pause
        self.retries = retries
        self._binance_client = binance_client
        self._cg_client = coingecko_client
        self._last_cg_call = 0.0
        self.on_progress = None

    def _progress(self, message: str, fraction: float | None = None) -> None:
        if self.on_progress is not None:
            self.on_progress(message, fraction)

    # --- clients et appels ---
    def _binance(self, method: str, *args):
        try:
            if self._binance_client is None:
                self._binance_client = Client()
            return getattr(self._binance_client, method)(*args)
        except Exception as exc:
            raise DataFetchError(f"Erreur Binance ({method}) : {exc}") from exc

    def _coingecko(self, method: str, **kwargs):
        if self._cg_client is None:
            self._cg_client = CoinGeckoAPI()
        for attempt in range(1, self.retries + 1):
            time.sleep(max(0.0, self._last_cg_call + self.pause - time.monotonic()))
            try:
                return getattr(self._cg_client, method)(**kwargs)
            except Exception as exc:
                if attempt == self.retries:
                    raise DataFetchError(f"Erreur CoinGecko ({method}) : {exc}") from exc
                wait = 65 if "429" in str(exc) else 5 * attempt
                self._progress(f"CoinGecko ne répond pas, nouvel essai dans {wait} s…")
                time.sleep(wait)
            finally:
                self._last_cg_call = time.monotonic()

    def _is_fresh(self, name: str) -> bool:
        path = self.cache_dir / f"{name}.csv"
        return (path.exists()
                and pd.Timestamp(path.stat().st_mtime, unit="s").normalize() == _today())
    # --- cache disque ---
    def _cached(self, name: str, fetch) -> pd.DataFrame:
        path = self.cache_dir / f"{name}.csv"
        if path.exists():
            written = pd.Timestamp(path.stat().st_mtime, unit="s").normalize()
            if written == _today():
                return pd.read_csv(path)
        frame = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
        return frame

    # --- univers ---
    @cached_property
    def _symbols(self) -> list[str]:
        info = self._binance("get_exchange_info")
        available = [s["symbol"] for s in info["symbols"]
                     if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"
                     and s["isSpotTradingAllowed"]]
        if self.requested is None:
            return available
        unknown = sorted(set(self.requested) - set(available))
        if unknown:
            raise DataNotFoundError(f"Paires non cotées sur Binance : {', '.join(unknown)}")
        return self.requested

    @cached_property
    def _mapping(self) -> pd.DataFrame:
        """Correspondance complète paire Binance <-> identifiant CoinGecko."""
        def fetch():
            rows, page = [], 1
            while True:
                self._progress(f"Correspondance Binance / CoinGecko : page {page}")
                data = self._coingecko("get_exchanges_tickers_by_id", id="binance", page=page)
                tickers = data.get("tickers", [])
                if not tickers:
                    break
                rows += [{"symbol": f"{t['base']}USDT", "coin_id": t["coin_id"]}
                         for t in tickers if t["target"] == "USDT" and t.get("coin_id")]
                page += 1
            if not rows:
                raise DataNotFoundError("Aucune correspondance Binance <-> CoinGecko.")
            return pd.DataFrame(rows).drop_duplicates("symbol").drop_duplicates("coin_id")

        return self._cached("mapping", fetch)

    # --- séries par actif ---
    def _price_series(self, symbol: str) -> pd.Series:
        def fetch():
            klines = self._binance("get_historical_klines", symbol,
                                   "1d", HISTORY_START)
            now_ms = time.time() * 1000
            klines = [k for k in klines if k[6] <= now_ms]     # bougie du jour exclue
            return pd.DataFrame({
                "date": pd.to_datetime([k[0] for k in klines], unit="ms").normalize(),
                "value": [float(k[4]) for k in klines]})

        return self._to_series(self._cached(f"prices/{symbol}", fetch))

    def _market_cap_series(self, symbol: str, coin_id: str) -> pd.Series:
        def fetch():
            data = self._coingecko("get_coin_market_chart_by_id", id=coin_id,
                                   vs_currency="usd", days=MCAP_DAYS, interval="daily")
            raw = data.get("market_caps", [])
            frame = pd.DataFrame({
                "date": pd.to_datetime([r[0] for r in raw], unit="ms").normalize(),
                "value": [r[1] for r in raw]})
            frame = frame[frame["date"] < _today()]
            return frame.drop_duplicates("date", keep="last")

        return self._to_series(self._cached(f"market_caps/{symbol}", fetch))

    @staticmethod
    def _to_series(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(frame["value"].to_numpy(dtype=float),
                         index=pd.DatetimeIndex(pd.to_datetime(frame["date"]), name="date"))


    # --- interface DataSource ---
    @staticmethod
    def _slice(df: pd.DataFrame, start, end, what: str) -> pd.DataFrame:
        out = df.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if out.empty:
            raise DataNotFoundError(f"Aucune donnée de {what} entre {start} et {end}.")
        return out

    def get_prices(self, start, end):
        symbols, series = self._symbols, {}
        for i, s in enumerate(symbols, 1):
            self._progress(f"Prix Binance : {i}/{len(symbols)} ({s})", i / len(symbols))
            series[s] = self._price_series(s)
        prices = pd.DataFrame(series).sort_index()

        if prices.empty:
            raise DataNotFoundError("Aucun prix renvoyé par Binance.")

        return self._slice(prices, start, end, "prix")


    def get_market_caps(self, start, end) -> pd.DataFrame:
        oldest = _today() - pd.Timedelta(days=MCAP_DAYS)

        if pd.Timestamp(start) < oldest:
            raise MarketCapHistoryUnavailableError(
                f"Market caps limitées aux {MCAP_DAYS} derniers jours "
                f"(début demandé : {pd.Timestamp(start).date()}).")

        ids = dict(zip(self._mapping["symbol"], self._mapping["coin_id"]))

        symbols = [s for s in self._symbols if s in ids]
        to_fetch = sum(not self._is_fresh(f"market_caps/{s}") for s in symbols)
        series = {}
        for i, s in enumerate(symbols, 1):
            if not self._is_fresh(f"market_caps/{s}"):
                minutes = max(1, round(to_fetch * self.pause / 60))
                self._progress(f"Market caps : {i}/{len(symbols)} ({s}), "
                               f"environ {minutes} min restante(s)", (i - 1) / len(symbols))
                to_fetch -= 1
            series[s] = self._market_cap_series(s, ids[s])
        caps = pd.DataFrame(series).sort_index()

        if caps.empty:
            raise DataNotFoundError("Aucune market cap renvoyée par CoinGecko.")

        caps = caps.replace(0, np.nan)
        first = caps.index.min()

        if pd.Timestamp(start) < first:
            raise MarketCapHistoryUnavailableError(
                f"Market caps disponibles à partir du {first.date()} seulement."
            )

        return self._slice(caps, start, end, "market cap")


    @cached_property
    def _theme_ids(self) -> list[str]:
        def fetch():
            data = self._coingecko("get_coins_categories_list")
            return pd.DataFrame({"category_id": [c["category_id"] for c in data]})

        return self._cached("themes", fetch)["category_id"].tolist()

    def list_themes(self) -> list[str]:
        return list(self._theme_ids)

    def get_theme_members(self, theme: str) -> list[str]:
        if theme not in self._theme_ids:
            raise DataNotFoundError(f"Thème inconnu : {theme}")

        def fetch():
            members, page = [], 1
            while True:
                batch = self._coingecko("get_coins_markets", vs_currency="usd", category=theme,
                                        order="market_cap_desc", per_page=PER_PAGE, page=page)
                members += [coin["id"] for coin in batch]
                if len(batch) < PER_PAGE:
                    return pd.DataFrame({"coin_id": members})
                page += 1

        coin_ids = self._cached(f"members/{theme}", fetch)["coin_id"]
        pairs = dict(zip(self._mapping["coin_id"], self._mapping["symbol"]))
        wanted = set(self._symbols)
        return [pairs[c] for c in coin_ids if pairs.get(c) in wanted]
