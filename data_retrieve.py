from binance.client import Client

client = Client()

exchange_info = client.get_exchange_info()

symbols = [
    symbol["symbol"]
    for symbol in exchange_info["symbols"]
    if symbol["status"] == "TRADING"
    and symbol["quoteAsset"] == "USDT"
    and symbol["isSpotTradingAllowed"]
]

print(f"Nombre de paires : {len(symbols)}")
print(symbols[:20])