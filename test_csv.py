from crypto_backtest.data import CsvDataSource

src = CsvDataSource("data", market_caps_file="marketcap.csv")

themes = src.list_themes()
print(len(themes), "thèmes, exemples :", themes[:5])

# nombre de membres retenus pour quelques thèmes
for t in themes[:5]:
    print(t, len(src.get_theme_members(t)))

prices = src.get_prices("2017-01-01", "2026-12-31")
print("prix :", prices.shape)

#mcaps = src.get_market_caps("2025-12-01", "2025-12-10")
#print("market caps :", mcaps.shape)

sizes = {t: len(src.get_theme_members(t)) for t in src.list_themes()}
top = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)[:10]
print(top)
print(sizes["layer-1"], sizes["decentralized-finance-defi"], sizes["stablecoins"])
print("thèmes vides :", sum(v == 0 for v in sizes.values()), "/", len(sizes))



import pandas as pd
from crypto_backtest.backtest.universe import MarketUniverse, ThemeUniverse

date = prices.index[-1]
market = MarketUniverse(min_history_days=30)
print("marché aujourd'hui :", len(market.eligible(prices, date)))

old = prices.index[prices.index >= pd.Timestamp("2022-01-01")][0]
print("marché en 2022 :", len(market.eligible(prices, old)))

theme = ThemeUniverse(["layer-1", "decentralized-finance-defi"], src)
print("thèmes aujourd'hui :", len(theme.eligible(prices, date)))


from crypto_backtest.backtest.base import build, MarketData # test de la brique sélection

mcaps = src.get_market_caps("2025-11-28", "2026-12-31")
data = MarketData(prices, mcaps)
sel = build("selection", {"type": "top_market_cap", "n": 10})
date = mcaps.index[-1]
print(sel.select(date, market.eligible(prices, date), data))