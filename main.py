import pandas as pd
from pycoingecko import CoinGeckoAPI

cg = CoinGeckoAPI()

categories = pd.DataFrame(cg.get_coins_categories_list())
categories.to_csv("data/categories.csv", index=False)

print(categories.head())