"""Moteur de backtest : point d'entrée unique `run_backtest(config)`.

À chaque date de rebalancement D : univers -> sélection -> pondération -> contraintes.
Convention : les poids calculés à D avec les données de D s'appliquent à partir de D+1.
Entre deux rebalancements, les poids dérivent avec les prix (buy & hold).

Config :
{
  "start": "2025-12-01", "end": "2026-12-01",
  "initial_value": 100.0,                 # défaut 100
  "rebalance": "monthly",                 # daily | weekly | monthly | quarterly (défaut monthly)
  "risk_free_rate": 0.0,                  # annuel, défaut 0
  "data_source": "csv",                   # défaut csv
  "data_dir": "local_csv",                     # défaut $CRYPTO_DATA_DIR ou ./local_csv
  "market_caps_file": "marketcap.csv",    # défaut marketcap.csv
  "universe": {"type": "market" | "theme", "themes": [...], "min_history_days": 30},
  "strategy": {"selection": {...}, "weighting": {...}, "constraints": [{...}]},
}
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_backtest.backtest.base_backtest import MarketData, build
from crypto_backtest.backtest.results import BacktestResult, compute_metrics
from crypto_backtest.backtest.universe import MarketUniverse, ThemeUniverse, Universe
from crypto_backtest.data.base_data import DataSource
from crypto_backtest.data import CsvDataSource
from crypto_backtest.data.api_source import ApiDataSource
from crypto_backtest.exceptions import BacktestError, ConfigError, DataNotFoundError

# Pas entre deux rebalancements, mesuré à partir de la date de début du backtest.
_STEPS = {
    "daily": pd.DateOffset(days=1),
    "weekly": pd.DateOffset(weeks=1),
    "monthly": pd.DateOffset(months=1),
    "quarterly": pd.DateOffset(months=3),
}

# ------------------------------------------------------------------ construction depuis la config
def _build_source(cfg: dict) -> DataSource:
    kind = cfg.get("data_source", "csv")
    if kind == "csv":
        directory = cfg.get("data_dir") or os.getenv("CRYPTO_DATA_DIR") or Path.cwd() / "local_csv"
        return CsvDataSource(directory, market_caps_file=cfg.get("market_caps_file", "marketcap.csv"))
    if kind == "api":
        return ApiDataSource(cfg.get("cache_dir", "local_csv/api_cache"), symbols=cfg.get("api_symbols"))
    raise ConfigError(f"Source de données inconnue : '{kind}' (csv ou api).")

def build_universe(cfg: dict, source: DataSource) -> Universe:
    kind = cfg.get("type", "market")
    min_history = cfg.get("min_history_days", 30)
    include = cfg.get("include_stables", False)
    if kind == "market":
        return MarketUniverse(min_history, include)
    if kind == "theme":
        themes = cfg.get("themes")
        if not themes:
            raise ConfigError("Un univers 'theme' demande une clé 'themes' non vide.")
        return ThemeUniverse(themes, source, min_history, include)
    raise ConfigError(f"Univers inconnu : '{kind}' (market ou theme).")


def _check_config(config: dict) -> None:
    for key in ("start", "end", "universe", "strategy"):
        if key not in config:
            raise ConfigError(f"Clé obligatoire absente de la config : '{key}'.")
    for key in ("selection", "weighting"):
        if key not in config["strategy"]:
            raise ConfigError(f"Clé obligatoire absente de 'strategy' : '{key}'.")
    try:
        start, end = pd.Timestamp(config["start"]), pd.Timestamp(config["end"])
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"Dates invalides dans la config : {exc}") from exc
    if start >= end:
        raise ConfigError("La date de début doit précéder la date de fin.")
    
    if config.get("initial_value", 100.0) <= 0:
        raise ConfigError("initial_value doit être strictement positive.")
    freq = config.get("rebalance", "monthly")
    if freq not in _STEPS:
        raise ConfigError(f"Fréquence inconnue : '{freq}'. Disponibles : {', '.join(_STEPS)}.")
# ------------------------------------------------------------------ calendrier
def rebalance_dates(index: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    """Date de début, puis une date par pas (jour, semaine, mois, trimestre) à partir du départ.

    Chaque date cible est calculée depuis le départ (départ + k pas).
    Si la date cible n'a pas de prix, on prend la première date disponible qui suit.
    """
    dates, k = set(), 0
    while (target := index[0] + _STEPS[frequency] * k) <= index[-1]:
        position = index.searchsorted(target)
        if position < len(index):
            dates.add(index[position])
        k += 1
    return dates
# ------------------------------------------------------------------ poids cibles à une date de rebalancement

def target_weights(date, prices, market_caps, universe, selection, weighting, constraints) -> pd.Series:
    prices = prices.loc[:date]
    caps = market_caps.loc[:date] if market_caps is not None else None
    data = MarketData(prices=prices, market_caps=caps if caps is not None else pd.DataFrame())

    required = max(selection.required_history, weighting.required_history)
    pairs = universe.eligible(prices, date, required, market_caps=caps)
    if not pairs:
        raise DataNotFoundError(f"Aucun actif éligible au {date.date()}.")
    
    selected = selection.select(date, pairs, data)
    weights = weighting.weights(date, selected, data)
    for constraint in sorted(constraints, key=lambda c: c.priority):
        weights = constraint.apply(weights)
    missing = [p for p in weights.index if p not in prices.columns or pd.isna(prices.at[date, p])]
    if missing:
        raise DataNotFoundError(f"{date.date()} : pas de prix pour {missing}.")
    if not np.isclose(weights.sum(), 1.0):
        raise BacktestError(f"{date.date()} : les poids somment à {weights.sum():.6f} au lieu de 1.")
    return weights


# ------------------------------------------------------------------ point d'entrée
def run_backtest(config: dict, source: DataSource | None = None) -> BacktestResult:
    _check_config(config)
    source = source or _build_source(config)

    selection = build("selection", config["strategy"]["selection"])
    weighting = build("weighting", config["strategy"]["weighting"])
    constraints = [build("constraint", c) for c in config["strategy"].get("constraints", [])]
    universe = build_universe(config["universe"], source)

    prices = source.get_prices("2017-01-01", config["end"])
    dates = prices.loc[config["start"]:config["end"]].index
    if len(dates) < 2:
        raise DataNotFoundError(f"Moins de 2 dates de prix entre {config['start']} et {config['end']}.")

    market_caps = None
    if selection.requires_market_cap or weighting.requires_market_cap: #cad si une des briques (sélection ou pondération) a besoin de market cap
        market_caps = source.get_market_caps(dates[0], dates[-1])


    # un prix manquant en cours de route = prix inchangé (rendement nul), jamais de NaN dans les rendements
    returns = prices.ffill().pct_change(fill_method=None).fillna(0.0)
    columns = prices.columns
    rebalances = rebalance_dates(dates, config.get("rebalance", "monthly"))

    level = float(config.get("initial_value", 100.0))
    weights = np.zeros(len(columns))
    levels, effective, targets = [], [], {}

    for i, date in enumerate(dates):
        if i > 0:  # rendement de la journée avec les poids hérités de la veille
            r = returns.loc[date].to_numpy()
            portfolio_return = float(weights @ r)
            level *= 1 + portfolio_return
            weights = weights * (1 + r) / (1 + portfolio_return)
        if date in rebalances:
            target = target_weights(date, prices, market_caps, universe, selection, weighting, constraints)
            targets[date] = target.reindex(columns, fill_value=0.0)
            weights = targets[date].to_numpy()
        levels.append(level)
        effective.append(weights)

    track_record = pd.Series(levels, index=dates, name="track_record")
    target_df = pd.DataFrame(targets).T.sort_index()
    effective_df = pd.DataFrame(np.vstack(effective), index=dates, columns=columns)

    traded = (target_df != 0).any() | (effective_df != 0).any()   # on ne garde que les actifs détenus
    return BacktestResult(
        config=config,
        track_record=track_record,
        target_weights=target_df.loc[:, traded],
        effective_weights=effective_df.loc[:, traded],
        metrics=compute_metrics(track_record, config.get("risk_free_rate", 0.0)),
    )
