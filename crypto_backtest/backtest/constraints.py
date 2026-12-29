"""Contraintes sur les poids cibles."""
import pandas as pd

from crypto_backtest.backtest.base_backtest import Constraint, register_constraint
from crypto_backtest.data.base_data import STABLE_PAIRS
from crypto_backtest.exceptions import ConfigError


@register_constraint("max_weight")
class MaxWeight(Constraint):
    """Plafonne chaque poids à `limit` et redistribue l'excès au prorata."""

    def __init__(self, limit: float):
        if not 0 < limit <= 1:
            raise ConfigError(f"limit doit être dans ]0, 1] (reçu : {limit}).")
        self.limit = limit

    def apply(self, weights: pd.Series) -> pd.Series:
        if len(weights) * self.limit < 1 - 1e-12:
            raise ConfigError(
                f"Impossible : {len(weights)} actifs avec un poids maximal de {self.limit} "
                f"ne peuvent pas totaliser 100 %."
            )

        w = weights.astype(float).copy()

        while True:
            over = w > self.limit + 1e-12
            if not over.any():
                break
            excess = (w[over] - self.limit).sum()
            w[over] = self.limit

            free = w < self.limit
            w[free] += excess * w[free] / w[free].sum()

        return w

@register_constraint("max_stable")
class MaxStable(Constraint):
    """Plafonne le poids total des stablecoins, l'excès va aux cryptos."""
    priority = 100
    def __init__(self, limit: float, max_weight: float = 1.0):
        if not 0 <= limit <= 1:
            raise ConfigError(f"limit doit être dans [0, 1] (reçu : {limit}).")
        self.limit, self.max_weight = limit, max_weight
        if not 0 < max_weight <= 1:
            raise ConfigError(f"max_weight doit être dans ]0, 1] (reçu : {max_weight}).")

    def apply(self, weights: pd.Series) -> pd.Series:
        stable = weights.index.isin(STABLE_PAIRS)
        total = weights[stable].sum()
        if total <= self.limit + 1e-12:
            return weights
        cryptos, rest = weights[~stable], 1 - self.limit
        if len(cryptos) * self.max_weight < rest - 1e-12:
            raise ConfigError("Pas assez de cryptos pour respecter le plafond des "
                              "stablecoins : augmentez N ou le plafond.")
        result = weights.astype(float).copy()
        result[stable] *= self.limit / total
        cap = MaxWeight(min(1.0, self.max_weight / rest))
        result[~stable] = cap.apply(cryptos / cryptos.sum()) * rest
        return result