# PythonPOO : backtesting de stratégies crypto long-only

Framework Python de backtest d'indices de marché, d'indices thématiques et de stratégies quantitatives long-only sur les crypto-actifs cotés en USDT sur Binance. Une stratégie se décrit par un dictionnaire de configuration : passer d'une stratégie à une autre ne demande pas de modifier le code.

## Installation

```powershell
py -m pip install pandas numpy streamlit python-binance pycoingecko pytest
```

## Utilisation

### 1. Télécharger les données (source CSV)

```powershell
py download_data.py
```

Le script écrit dans `local_csv/` les fichiers `prices.csv`, `mapping.csv`, `marketcap.csv` et `categories.csv`. Sans clé CoinGecko, le téléchargement complet prend plusieurs heures.

### 2. Lancer l'interface

```powershell
py -m streamlit run app.py
```

### 3. Ou appeler le moteur en Python

L'interface Streamlit constitue le mode d'utilisation principal : l'utilisateur y définit sa stratégie et ses paramètres. Le moteur peut également être utilisé indépendamment de l'interface, en lui passant directement un dictionnaire Python config, comme dans l'exemple ci-dessous.


```python
from crypto_backtest.backtest import run_backtest

config = {
    "start": "2026-02-01",
    "end": "2026-12-01",
    "universe": {"type": "market"},
    "strategy": {
        "selection": {"type": "momentum", "n": 10, "lookback": 30},
        "weighting": {"type": "equal"},
    },
}
result = run_backtest(config)

print(result.metrics)
result.track_record.to_csv("track_record.csv")
result.target_weights.to_csv("target_weights.csv")
result.effective_weights.to_csv("effective_weights.csv")
```

## Configuration

| Clé | Description | Défaut |
|---|---|---|
| `start`, `end` | période du backtest | obligatoire |
| `initial_value` | valeur initiale du track record | `100` |
| `rebalance` | `daily`, `weekly`, `monthly`, `quarterly` | `monthly` |
| `risk_free_rate` | taux sans risque annuel | `0` |
| `data_source` | `csv` ou `api` | `csv` |
| `data_dir` | dossier des CSV | `./local_csv` |
| `api_symbols` | paires chargées en mode API | toutes |
| `universe.type` | `market` ou `theme` | `market` |
| `universe.themes` | identifiants de thèmes CoinGecko | obligatoire si `theme` |
| `universe.min_history_days` | historique minimal pour être éligible | `30` |
| `universe.include_stables` | inclure les stablecoins et devises | `False` |
| `strategy.selection` | bloc de sélection | obligatoire |
| `strategy.weighting` | bloc de pondération | obligatoire |
| `strategy.constraints` | liste de contraintes, appliquées dans l'ordre | aucune |

### Briques disponibles

| Famille | `type` | Paramètres |
|---|---|---|
| Sélection | `top_market_cap` | `n` |
| Sélection | `momentum` | `n`, `lookback` |
| Sélection | `low_volatility` | `n`, `lookback` |
| Pondération | `equal` | aucun |
| Pondération | `market_cap` | aucun |
| Pondération | `inverse_volatility` | `lookback` |
| Contrainte | `max_weight` | `limit` (par actif) |
| Contrainte | `max_stable` | `limit` (total des stablecoins), `max_weight` |

`max_stable` se place **après** `max_weight`, et on lui transmet le même poids maximal.

### Exemples

Thématique + quantitatif : les 5 actifs DeFi au meilleur momentum sur 90 jours, équipondérés.

```python
{
    "start": "2026-02-01", "end": "2026-12-01",
    "universe": {"type": "theme", "themes": ["decentralized-finance-defi"]},
    "strategy": {
        "selection": {"type": "momentum", "n": 5, "lookback": 90},
        "weighting": {"type": "equal"},
    },
}
```

Thématique + quantitatif + market cap : les 5 actifs Layer 1 les moins volatils, pondérés par la market cap, 30 % maximum par actif.

```python
{
    "start": "2026-02-01", "end": "2026-12-01",
    "universe": {"type": "theme", "themes": ["layer-1"]},
    "strategy": {
        "selection": {"type": "low_volatility", "n": 5, "lookback": 90},
        "weighting": {"type": "market_cap"},
        "constraints": [{"type": "max_weight", "limit": 0.3}],
    },
}
```

Avec stablecoins, plafonnés à 20 % au total :

```python
{
    "start": "2026-02-01", "end": "2026-12-01",
    "universe": {"type": "market", "include_stables": True},
    "strategy": {
        "selection": {"type": "low_volatility", "n": 10, "lookback": 30},
        "weighting": {"type": "equal"},
        "constraints": [
            {"type": "max_weight", "limit": 0.3},
            {"type": "max_stable", "limit": 0.2, "max_weight": 0.3},
        ],
    },
}
```

## Sorties

- `track_record` : série quotidienne, en base 100 par défaut.
- `target_weights` : poids cibles à chaque rebalancement.
- `effective_weights` : poids quotidiens après dérive des prix.
- `metrics` : rendement total et annualisé, volatilité annualisée, ratio de Sharpe, max drawdown.

L'interface permet d'exporter ces quatre sorties en CSV.

## Règles du backtest

- Les poids calculés à la date D avec les données disponibles à D s'appliquent à partir de D+1.
- Le rebalancement a lieu à la date de début, puis tous les jours, semaines, mois ou trimestres à partir de cette date (départ le 28/03 en `monthly` : 28/03, 28/04, 28/05…). Si la date cible n'a pas de prix, la première date suivante est utilisée.
- Entre deux rebalancements, les poids dérivent avec les prix (buy and hold).
- Un actif est éligible s'il a un prix à la date et au moins `max(min_history_days, historique exigé par les briques)` prix observés.
- Un prix manquant en cours de période donne un rendement nul.

## Architecture

```
app.py                  interface Streamlit, sans logique de stratégie
download_data.py        téléchargement des CSV
crypto_backtest/
  exceptions.py         exceptions du package
  data/
    base_data.py        DataSource (classe abstraite), STABLE_PAIRS
    csv_source.py       lecture des CSV locaux
    api_source.py       Binance et CoinGecko en direct, avec cache
  backtest/
    base_backtest.py    Selection, Weighting, Constraint et registre
    selections.py       sélections
    weightings.py       pondérations
    constraints.py      contraintes
    universe.py         univers marché et thématique
    engine.py           run_backtest
    results.py          résultat et métriques
```

### Choix de conception

- **Classes abstraites** : le moteur ne connaît que les interfaces `DataSource`, `Universe`, `Selection`, `Weighting` et `Constraint`.
- **Registre et décorateurs** : chaque brique s'enregistre avec `@register_selection`, `@register_weighting` ou `@register_constraint`, et la fonction `build` la crée depuis la configuration.
- **Sources interchangeables** : CSV et API exposent les mêmes méthodes.
- **Exceptions propres au package** : une donnée absente, une erreur d'API ou une configuration invalide lève une sous-classe de `BacktestError`.

### Ajouter une brique

```python
@register_selection("ma_selection")
class MaSelection(Selection):
    label = "Ma sélection"
    required_params = ("n",)

    def __init__(self, n: int):
        self.n = n

    def select(self, date, pairs, data):
        return sorted(pairs)[: self.n]
```

Le moteur ne change pas. Placée dans un module importé par le package, la sélection apparaît dans l'interface. Un paramètre autre que `n` ou `lookback`, ou une nouvelle contrainte, demande en plus un champ dans `app.py`.

## Limites

- **Market caps** : en mode API, CoinGecko ne fournit que les 365 derniers jours ; tout backtest nécessitant des market caps avant cette période est refusé (`MarketCapHistoryUnavailableError`). En mode CSV local, le moteur utilise tout l'historique disponible dans `local_csv/marketcap.csv`, sans limite fixe d'un an. Le script `download_data.py` conserve les anciennes données et les complète avec les nouvelles récupérées auprès de CoinGecko : l'historique local peut donc dépasser 365 jours après plusieurs mises à jour.
- **Biais du survivant** : seules les paires encore cotées au moment du téléchargement sont prises en compte.
- **Thèmes** : leur composition est celle du jour du téléchargement, y compris pour les dates passées.
- **Mode API** : environ 13 secondes par appel CoinGecko. Restreindre `api_symbols`.
- **Stablecoins** : la liste (`STABLE_PAIRS`) est tenue à la main. S'ils sont inclus, la sélection `low_volatility` les choisit en priorité.
- **Coûts** : les frais de transaction et le slippage ne sont pas modélisés.

## Tests

```powershell
py -m pytest
```
