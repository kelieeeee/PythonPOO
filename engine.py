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
  "data_dir": "data",                     # défaut $CRYPTO_DATA_DIR ou ./data
  "market_caps_file": "marketcap.csv",    # défaut marketcap.csv
  "universe": {"type": "market" | "theme", "themes": [...], "min_history_days": 30},
  "strategy": {"selection": {...}, "weighting": {...}, "constraints": [{...}]},
}
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_backtest.backtest.base import MarketData, build
from crypto_backtest.backtest.results import BacktestResult, compute_metrics
from crypto_backtest.backtest.selections import TopMarketCap
from crypto_backtest.backtest.universe import MarketUniverse, ThemeUniverse, Universe
from crypto_backtest.backtest.weightings import MarketCapWeighting
from crypto_backtest.data import CsvDataSource
from crypto_backtest.data.base import DataSource
from crypto_backtest.exceptions import BacktestError, ConfigError, DataNotFoundError

_PERIODS = {"weekly": "W", "monthly": "M", "quarterly": "Q"}


# ------------------------------------------------------------------ construction depuis la config
def _build_source(cfg: dict) -> DataSource:
    kind = cfg.get("data_source", "csv")
    if kind == "csv":
        directory = cfg.get("data_dir") or os.getenv("CRYPTO_DATA_DIR") or Path.cwd() / "data"
        return CsvDataSource(directory, market_caps_file=cfg.get("market_caps_file", "marketcap.csv"))
    if kind == "api":
        raise ConfigError("La source 'api' n'est pas encore disponible : utilisez 'csv'.")
    raise ConfigError(f"Source de données inconnue : '{kind}' (csv ou api).")


def _build_universe(cfg: dict, source: DataSource) -> Universe:
    params = dict(cfg)
    kind = params.pop("type", "market")
    min_history = params.get("min_history_days", 30)
    if kind == "market":
        return MarketUniverse(min_history)
    if kind == "theme":
        if not params.get("themes"):
            raise ConfigError("Un univers 'theme' demande une clé 'themes' non vide.")
        return ThemeUniverse(params["themes"], source, min_history)
    raise ConfigError(f"Univers inconnu : '{kind}' (market ou theme).")


def _needs_market_cap(*bricks) -> bool:
    """Une brique peut déclarer `requires_market_cap`, sinon on reconnaît les briques natives."""
    native = (TopMarketCap, MarketCapWeighting)
    return any(getattr(b, "requires_market_cap", isinstance(b, native)) for b in bricks)


def _check_config(config: dict) -> None:
    for key in ("start", "end", "universe", "strategy"):
        if key not in config:
            raise ConfigError(f"Clé obligatoire absente de la config : '{key}'.")
    for key in ("selection", "weighting"):
        if key not in config["strategy"]:
            raise ConfigError(f"Clé obligatoire absente de 'strategy' : '{key}'.")
    if pd.Timestamp(config["start"]) >= pd.Timestamp(config["end"]):
        raise ConfigError("La date de début doit précéder la date de fin.")
    if config.get("initial_value", 100.0) <= 0:
        raise ConfigError("initial_value doit être strictement positive.")
    freq = config.get("rebalance", "monthly")
    if freq != "daily" and freq not in _PERIODS:
        raise ConfigError(f"Fréquence inconnue : '{freq}'. Disponibles : daily, {', '.join(_PERIODS)}.")


# ------------------------------------------------------------------ calendrier
def rebalance_dates(index: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    """Première date de chaque période (la date de début est toujours un rebalancement)."""
    if frequency == "daily":
        return set(index)
    periods = index.to_period(_PERIODS[frequency])
    return set(index.to_series().groupby(periods).first())


# ------------------------------------------------------------------ poids cibles à une date
def with_market_cap(pairs: list[str], date, market_caps: pd.DataFrame | None) -> list[str]:
    """Quand une brique lit la market cap, seuls les actifs qui en ont une à `date` restent candidats.
    Permet de combiner par exemple low_volatility (qui ne regarde que les prix) avec la pondération
    market_cap : sans ce filtre, un actif retenu sans market cap ferait planter la pondération."""
    if market_caps is None or market_caps.empty or date not in market_caps.index:
        return pairs
    row = market_caps.loc[date, market_caps.columns.intersection(pairs)]
    return row.dropna().index.tolist()


def _target_weights(date, prices, market_caps, universe, selection, weighting, constraints) -> pd.Series:
    prices = prices.loc[:date]
    caps = market_caps.loc[:date] if market_caps is not None else pd.DataFrame()
    data = MarketData(prices=prices, market_caps=caps)

    required = max(selection.required_history, weighting.required_history)
    pairs = with_market_cap(universe.eligible(prices, date, required), date, caps)
    if not pairs:
        raise DataNotFoundError(f"Aucun actif éligible au {date.date()}.")

    if market_caps is not None:   # une brique utilise la market cap : on ne garde que les actifs qui en ont une
        row = caps.loc[date] if date in caps.index else pd.Series(dtype=float)
        pairs = [p for p in pairs if pd.notna(row.get(p))]

    weights = weighting.weights(date, selection.select(date, pairs, data), data)
    for constraint in constraints:
        weights = constraint.apply(weights)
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
    universe = _build_universe(config["universe"], source)

    prices = source.get_prices("2000-01-01", config["end"])
    dates = prices.loc[config["start"]:config["end"]].index
    if len(dates) < 2:
        raise DataNotFoundError(f"Moins de 2 dates de prix entre {config['start']} et {config['end']}.")

    market_caps = None
    if _needs_market_cap(selection, weighting):
        # MarketCapHistoryUnavailableError si la période dépasse la fenêtre de 365 jours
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
            target = _target_weights(date, prices, market_caps, universe, selection, weighting, constraints)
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
