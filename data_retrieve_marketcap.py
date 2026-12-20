from pathlib import Path
import time
import pandas as pd
from pycoingecko import CoinGeckoAPI

REFRESH = False        # True = tout retélécharger
PAUSE = 13             # secondes entre deux appels (limite ~5 appels/min sans clé)
RATE_LIMIT_WAIT = 65   # attente si l'API répond 429

DATA_DIR = Path(__file__).resolve().parent / "data"
MCAP_DIR = DATA_DIR / "marketcap_raw"
MCAP_DIR.mkdir(parents=True, exist_ok=True)


class DataFetchError(Exception):
    """Erreur de récupération de données (à intégrer à ton package)."""


def atomic_to_csv(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    obj.to_csv(tmp)
    tmp.replace(path)


def call_api(func, *args, retries=4, **kwargs):
    """Appel API avec pause, retry et gestion du 429."""
    for attempt in range(retries):
        try:
            result = func(*args, **kwargs)
            time.sleep(PAUSE)
            return result
        except Exception as e:
            if attempt == retries - 1:
                raise DataFetchError(f"Échec après {retries} essais : {e}") from e
            wait = RATE_LIMIT_WAIT if "429" in str(e) else 2 ** attempt * 5
            print(f"  erreur ({e}), nouvel essai dans {wait}s")
            time.sleep(wait)


# 1. Correspondance paire Binance <-> identifiant CoinGecko
def get_mapping(cg) -> pd.DataFrame:
    path = DATA_DIR / "mapping.csv"
    if path.exists() and not REFRESH:
        return pd.read_csv(path)

    symbols = set(pd.read_csv(DATA_DIR / "prices.csv", nrows=0).columns) - {"date"}  # paires USDT de ton script prix
    rows, page = [], 1
    while True:
        data = call_api(cg.get_exchanges_tickers_by_id, id="binance", page=page)
        tickers = data.get("tickers", [])
        if not tickers:
            break
        for t in tickers:
            if t["target"] == "USDT" and t.get("coin_id"):
                sym = f"{t['base']}USDT"
                if sym in symbols:
                    rows.append({"symbol": sym, "coin_id": t["coin_id"]})
        print(f"tickers page {page} : {len(rows)} paires reliées")
        page += 1

    mapping = pd.DataFrame(rows).drop_duplicates("symbol")
    if mapping.empty:
        raise DataFetchError("Aucune correspondance Binance <-> CoinGecko trouvée")
    atomic_to_csv(mapping.set_index("symbol"), path)
    return pd.read_csv(path)


# 2. Historique de market cap d'un actif
def update_marketcap(cg, sym, coin_id) -> str:
    path = MCAP_DIR / f"{sym}.csv"
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()

    old = None
    if path.exists() and not REFRESH:
        old = pd.read_csv(path, index_col="date", parse_dates=True)["market_cap"]
        if not old.empty and old.index[-1] >= today - pd.Timedelta(days=1):
            return "cache"

    data = call_api(cg.get_coin_market_chart_by_id, id=coin_id,
                    vs_currency="usd", days=365, interval="daily")
    raw = data.get("market_caps", [])
    if not raw:
        raise DataFetchError(f"{sym} ({coin_id}) : pas de market cap")

    dates = pd.to_datetime([r[0] for r in raw], unit="ms").normalize()
    new = pd.Series([r[1] for r in raw], index=dates, name="market_cap")
    new.index.name = "date"
    new = new[new.index < today]                       # point du jour (incomplet) exclu
    new = new[~new.index.duplicated(keep="last")]

    full = new if old is None else pd.concat([old, new])
    full = full[~full.index.duplicated(keep="last")].sort_index()
    atomic_to_csv(full, path)
    return "nouveau" if old is None else "maj"


if __name__ == "__main__":
    cg = CoinGeckoAPI()   # sans clé. Avec clé Demo : CoinGeckoAPI(demo_api_key="...")
    mapping = get_mapping(cg)
    print(f"{len(mapping)} actifs à traiter. Dossier : {DATA_DIR}")

    failed = []
    for i, row in enumerate(mapping.itertuples(index=False), 1):
        try:
            status = update_marketcap(cg, row.symbol, row.coin_id)
            print(f"[{i}/{len(mapping)}] {row.symbol} : {status}")
        except Exception as e:
            print(f"[{i}/{len(mapping)}] {row.symbol} : ERREUR {e}")
            failed.append(row.symbol)

    # 3. Assemblage depuis les fichiers LOCAUX (aucun appel API)
    series = {}
    for sym in mapping["symbol"]:
        p = MCAP_DIR / f"{sym}.csv"
        if p.exists():
            series[sym] = pd.read_csv(p, index_col="date", parse_dates=True)["market_cap"]
    mcaps = pd.DataFrame(series).sort_index()
    mcaps.index.name = "date"
    atomic_to_csv(mcaps, DATA_DIR / "marketcap.csv")

    print(f"\nmarketcap.csv : {mcaps.shape[0]} dates x {mcaps.shape[1]} actifs")
    if failed:
        print("En échec (relance le script, seuls ceux-ci seront retéléchargés) :", failed)