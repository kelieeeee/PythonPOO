from pathlib import Path
import time
import pandas as pd
from binance.client import Client

START = "2017-01-01"
EXCLUDED = {"USDC", "TUSD", "FDUSD", "USDP", "DAI", "BUSD", "USDE", "EUR", "EURI", "AEUR"}  # stablecoins

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

client = Client()

# 1. Toutes les paires spot en trading contre USDT
exchange_info = client.get_exchange_info()
symbols = [
    s["symbol"]
    for s in exchange_info["symbols"]
    if s["status"] == "TRADING"
    and s["quoteAsset"] == "USDT"
    and s["isSpotTradingAllowed"]
    and s["baseAsset"] not in EXCLUDED
]
print(f"Nombre de paires : {len(symbols)}")

# 2. Historique de prix de clôture de chaque paire
series = {}
failed = []
now_ms = time.time() * 1000

for i, sym in enumerate(symbols, 1):
    try:
        klines = client.get_historical_klines(sym, Client.KLINE_INTERVAL_1DAY, START)
    except Exception as e:
        print(f"[{i}/{len(symbols)}] {sym} : ERREUR {e}")
        failed.append(sym)
        continue

    # on retire la bougie du jour (non terminée)
    klines = [k for k in klines if k[6] <= now_ms]
    dates = pd.to_datetime([k[0] for k in klines], unit="ms").normalize()
    series[sym] = pd.Series([float(k[4]) for k in klines], index=dates)
    print(f"[{i}/{len(symbols)}] {sym} : {len(klines)} jours")

# 3. Une colonne par paire, une ligne par date
prices = pd.DataFrame(series).sort_index()
prices.index.name = "date"
prices.to_csv(DATA_DIR / "prices.csv")

print(f"\nprices.csv : {prices.shape[0]} dates x {prices.shape[1]} paires")
if failed:
    print("Paires en échec :", failed)


