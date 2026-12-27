from pathlib import Path
import json
import time
import pandas as pd
from pycoingecko import CoinGeckoAPI

from crypto_backtest.exceptions import DataFetchError

PAUSE = 13          # sans clé : ~5 appels/min. Avec clé Demo : mettre 2
PER_PAGE = 250

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CACHE = DATA_DIR / "_themes_cache.json"     # permet de reprendre si le script s'arrête

cg = CoinGeckoAPI()      # avec clé : CoinGeckoAPI(demo_api_key="TA_CLE")


def cg_call(func, **kwargs):
    """Appel CoinGecko avec pause obligatoire, et nouvel essai si limite atteinte."""
    for attempt in range(1, 6):
        try:
            result = func(**kwargs)
            time.sleep(PAUSE)
            return result
        except Exception as e:
            print(f"  erreur ({e}) -> pause 60 s, tentative {attempt}/5")
            time.sleep(60)
    raise DataFetchError(f"Échec de l'appel {func.__name__}({kwargs})")


# 1. Liste de tous les thèmes
category_ids = [c["category_id"] for c in cg_call(cg.get_coins_categories_list)]
print(f"{len(category_ids)} thèmes")

# 2. Membres de chaque thème (reprise possible grâce au cache)
themes = json.loads(CACHE.read_text()) if CACHE.exists() else {}

for i, cat in enumerate(category_ids, 1):
    if cat in themes:
        continue
    members = []
    page = 1
    while True:
        batch = cg_call(
            cg.get_coins_markets,
            vs_currency="usd", category=cat,
            order="market_cap_desc", per_page=PER_PAGE, page=page,
        )
        members += [coin["id"] for coin in batch]
        if len(batch) < PER_PAGE:
            break
        page += 1

    themes[cat] = members
    CACHE.write_text(json.dumps(themes))        # sauvegarde après chaque thème
    print(f"[{i}/{len(category_ids)}] {cat} : {len(members)} membres")

# 3. categories.csv : une colonne par thème, les membres en dessous
categories = pd.DataFrame({cat: pd.Series(members) for cat, members in themes.items()})
categories.to_csv(DATA_DIR / "categories.csv", index=False)
print(f"categories.csv : {categories.shape[1]} thèmes, max {categories.shape[0]} membres")