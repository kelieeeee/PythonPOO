"""Objet résultat du backtest et calcul des métriques de performance."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_backtest.exceptions import DataNotFoundError

DAYS_PER_YEAR = 365  # les crypto cotent 7j/7


def compute_metrics(track_record: pd.Series, risk_free_rate: float = 0.0) -> dict[str, float]:
    """Métriques à partir du track record quotidien (taux sans risque annuel)."""
    if len(track_record) < 2:
        raise DataNotFoundError("Il faut au moins deux points pour calculer des métriques.")
    returns = track_record.pct_change().dropna()
    n_days = (track_record.index[-1] - track_record.index[0]).days
    total = track_record.iloc[-1] / track_record.iloc[0] - 1
    annualized = (1 + total) ** (DAYS_PER_YEAR / n_days) - 1
    volatility = returns.std() * np.sqrt(DAYS_PER_YEAR)
    sharpe = (annualized - risk_free_rate) / volatility if volatility > 0 else np.nan
    drawdown = track_record / track_record.cummax() - 1
    return {
        "total_return": float(total),
        "annualized_return": float(annualized),
        "annualized_volatility": float(volatility),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(drawdown.min()),
    }


@dataclass
class BacktestResult:
    config: dict
    track_record: pd.Series
    target_weights: pd.DataFrame      # une ligne par rebalancement
    effective_weights: pd.DataFrame   # une ligne par jour (poids dérivants)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_csv(self, directory) -> Path:
        """Exporte track record, poids cibles, poids effectifs et métriques."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.track_record.rename("track_record").rename_axis("date").to_csv(directory / "track_record.csv")
        self.target_weights.rename_axis("date").to_csv(directory / "target_weights.csv")
        self.effective_weights.rename_axis("date").to_csv(directory / "effective_weights.csv")
        pd.Series(self.metrics, name="value").rename_axis("metric").to_csv(directory / "metrics.csv")
        return directory

    def __str__(self) -> str:
        m = self.metrics
        tr = self.track_record
        lines = [
            "=== Résultat du backtest ===",
            f"Période            : {tr.index[0].date()} -> {tr.index[-1].date()} ({len(tr)} jours)",
            f"Rebalancements     : {len(self.target_weights)}",
            f"Valeur initiale    : {tr.iloc[0]:.2f}",
            f"Valeur finale      : {tr.iloc[-1]:.2f}",
            f"Rendement total    : {m['total_return']:.2%}",
            f"Rendement annualisé: {m['annualized_return']:.2%}",
            f"Volatilité annuelle: {m['annualized_volatility']:.2%}",
            f"Ratio de Sharpe    : {m['sharpe_ratio']:.2f}",
            f"Max drawdown       : {m['max_drawdown']:.2%}",
        ]
        last = self.target_weights.iloc[-1]
        top = last[last > 0].sort_values(ascending=False).head(10)
        lines.append(f"Derniers poids cibles ({self.target_weights.index[-1].date()}) :")
        lines += [f"  {pair:<12}{w:>8.2%}" for pair, w in top.items()]
        return "\n".join(lines)
