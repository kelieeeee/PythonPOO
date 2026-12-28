"""Télécharge toutes les données CSV du projet : prix, mapping, market caps, thèmes.

    py download_data.py          (tout)
    py download_data.py prix     (prix seulement, stablecoins inclus)

Peut être relancé après une interruption : ce qui est déjà à jour n'est pas retéléchargé.
Clé CoinGecko Demo facultative (beaucoup plus rapide) : fichier coingecko_key.txt ou variable COINGECKO_API_KEY.
"""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from binance.client import Client
from pycoingecko import CoinGeckoAPI

DATA_DIR = Path(__file__).resolve().parent / "data"
MCAP_DIR = DATA_DIR / "marketcap_raw"
THEMES_CACHE = DATA_DIR / "_themes_cache.json"

START = "2017-01-01"
STABLES = {"USDC", "TUSD", "FDUSD", "USDP", "DAI", "BUSD", "USDE", "EUR", "EURI", "AEUR"}
KEY_FILE = Path(__file__).resolve().parent / "coingecko_key.txt"     # fichier local, hors de Git
API_KEY = os.getenv("COINGECKO_API_KEY") or (
    KEY_FILE.read_text(encoding="utf-8-sig").strip() if KEY_FILE.exists() else None)
PAUSE = 2 if API_KEY else 13       # secondes entre deux appels CoinGecko
PER_PAGE = 250


class DataFetchError(Exception):
    """Erreur de récupération de données."""


def today() -> pd.Timestamp:
    return pd.Timestamp.now("UTC").tz_localize(None).normalize()


def atomic_to_csv(obj, path: Path, **kwargs) -> None:
    tmp = path.with_suffix(".tmp")
    obj.to_csv(tmp, **kwargs)
    tmp.replace(path)


def call_api(func, *args, retries=5, **kwargs):
    """Appel CoinGecko avec pause, nouvel essai et gestion du 429."""
    for attempt in range(1, retries + 1):
        try:
            result = func(*args, **kwargs)
            time.sleep(PAUSE)
            return result
        except Exception as e:
            if attempt == retries:
                raise DataFetchError(f"Échec après {retries} essais : {e}") from e
            wait = 65 if "429" in str(e) else 5 * attempt
            print(f"  erreur ({e}), nouvel essai dans {wait}s")
            time.sleep(wait)


# ------------------------------------------------------------------ 1. prix Binance
def download_prices() -> list[str]:
    client = Client()
    symbols = [s["symbol"] for s in client.get_exchange_info()["symbols"]
               if s["status"] == "TRADING" and s["quoteAsset"] == "USDT"
               and s["isSpotTradingAllowed"]]
    print(f"Prix : {len(symbols)} paires")

    series, failed = {}, []
    now_ms = time.time() * 1000
    for i, sym in enumerate(symbols, 1):
        try:
            klines = client.get_historical_klines(sym, Client.KLINE_INTERVAL_1DAY, START)
        except Exception as e:
            print(f"[{i}/{len(symbols)}] {sym} : ERREUR {e}")
            failed.append(sym)
            continue
        klines = [k for k in klines if k[6] <= now_ms]      # bougie du jour exclue
        dates = pd.to_datetime([k[0] for k in klines], unit="ms").normalize()
        series[sym] = pd.Series([float(k[4]) for k in klines], index=dates)
        print(f"[{i}/{len(symbols)}] {sym} : {len(klines)} jours")

    if failed:      # on n'écrase pas prices_v2.csv avec un fichier incomplet
        raise DataFetchError(f"Paires en échec, relance le script : {failed}")
    prices = pd.DataFrame(series).sort_index()
    prices.index.name = "date"
    atomic_to_csv(prices, DATA_DIR / "prices_v2.csv")
    return list(prices.columns)


# ------------------------------------------------------------------ 2. mapping et market caps
def download_mapping(cg, symbols: list[str]) -> pd.DataFrame:
    wanted = set(symbols) - {f"{c}USDT" for c in STABLES}     # pas de market cap
    rows, page = [], 1
    while True:
        tickers = call_api(cg.get_exchanges_tickers_by_id, id="binance", page=page).get("tickers", [])
        if not tickers:
            break
        for t in tickers:
            sym = f"{t['base']}USDT"
            if t["target"] == "USDT" and t.get("coin_id") and sym in wanted:
                rows.append({"symbol": sym, "coin_id": t["coin_id"]})
        print(f"Mapping, page {page} : {len(rows)} paires reliées")
        page += 1

    if not rows:
        raise DataFetchError("Aucune correspondance Binance <-> CoinGecko.")
    mapping = pd.DataFrame(rows).drop_duplicates("symbol").drop_duplicates("coin_id")
    atomic_to_csv(mapping, DATA_DIR / "mapping_v2.csv", index=False)
    return mapping


def update_marketcap(cg, sym: str, coin_id: str) -> str:
    """Complète l'historique local (les jours de plus de 365 jours sont conservés)."""
    path = MCAP_DIR / f"{sym}.csv"
    old = None
    if path.exists():
        old = pd.read_csv(path, index_col="date", parse_dates=True)["market_cap"]
        if not old.empty and old.index[-1] >= today() - pd.Timedelta(days=1):
            return "déjà à jour"

    raw = call_api(cg.get_coin_market_chart_by_id, id=coin_id, vs_currency="usd",
                   days=365, interval="daily").get("market_caps", [])
    if not raw:
        raise DataFetchError(f"{sym} ({coin_id}) : pas de market cap")
    new = pd.Series([r[1] for r in raw], name="market_cap",
                    index=pd.to_datetime([r[0] for r in raw], unit="ms").normalize())
    new = new[new.index < today()]

    full = new if old is None else pd.concat([old, new])
    full = full[~full.index.duplicated(keep="last")].sort_index()
    full.index.name = "date"
    atomic_to_csv(full, path)
    return "téléchargé"


def download_marketcaps(cg, mapping: pd.DataFrame) -> list[str]:
    series, failed = {}, []
    for i, row in enumerate(mapping.itertuples(index=False), 1):
        try:
            print(f"[{i}/{len(mapping)}] {row.symbol} : {update_marketcap(cg, row.symbol, row.coin_id)}")
        except DataFetchError as e:
            print(f"[{i}/{len(mapping)}] {row.symbol} : ERREUR {e}")
            failed.append(row.symbol)
        path = MCAP_DIR / f"{row.symbol}.csv"
        if path.exists():
            series[row.symbol] = pd.read_csv(path, index_col="date", parse_dates=True)["market_cap"]

    mcaps = pd.DataFrame(series).sort_index()
    mcaps.index.name = "date"
    atomic_to_csv(mcaps, DATA_DIR / "marketcap_v2.csv")
    return failed


# ------------------------------------------------------------------ 3. thèmes
def download_themes(cg) -> None:
    ids = [c["category_id"] for c in call_api(cg.get_coins_categories_list)]
    # le cache ne sert qu'à reprendre un téléchargement récent, pas à réutiliser d'anciennes données
    recent = THEMES_CACHE.exists() and time.time() - THEMES_CACHE.stat().st_mtime < 24 * 3600
    themes = json.loads(THEMES_CACHE.read_text()) if recent else {}

    for i, cat in enumerate(ids, 1):
        if cat in themes:
            continue
        members, page = [], 1
        while True:
            batch = call_api(cg.get_coins_markets, vs_currency="usd", category=cat,
                             order="market_cap_desc", per_page=PER_PAGE, page=page)
            members += [coin["id"] for coin in batch]
            if len(batch) < PER_PAGE:
                break
            page += 1
        themes[cat] = members
        THEMES_CACHE.write_text(json.dumps(themes))
        print(f"[{i}/{len(ids)}] {cat} : {len(members)} membres")

    categories = pd.DataFrame({cat: pd.Series(themes[cat], dtype=str) for cat in ids})
    atomic_to_csv(categories, DATA_DIR / "categories_v2.csv", index=False)
    THEMES_CACHE.unlink(missing_ok=True)


def main() -> None:
    MCAP_DIR.mkdir(parents=True, exist_ok=True)
    cg = CoinGeckoAPI(demo_api_key=API_KEY) if API_KEY else CoinGeckoAPI()

    symbols = download_prices()
    if "prix" in sys.argv[1:]:
        return
    mapping = download_mapping(cg, symbols)
    failed = download_marketcaps(cg, mapping)
    download_themes(cg)

    print(f"\nTerminé. Fichiers dans {DATA_DIR}")
    if failed:
        print("Market caps en échec (relance le script) :", failed)


if __name__ == "__main__":
    main()
