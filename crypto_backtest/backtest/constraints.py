"""Contraintes sur les poids cibles."""
import pandas as pd

from crypto_backtest.backtest.base import Constraint, register_constraint
from crypto_backtest.exceptions import ConfigError
from crypto_backtest.data.base import STABLE_PAIRS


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

@register_constraint("stable_sleeve")
class StableSleeve(Constraint):
    """Réserve une part fixe en stablecoin / devise, le reste suit la stratégie."""

    def __init__(self, share: float, pair: str = "USDCUSDT"):
        if not 0 <= share < 1:
            raise ConfigError(f"share doit être dans [0, 1[ (reçu : {share}).")
        if pair not in STABLE_PAIRS:
            raise ConfigError(f"'{pair}' n'est pas un stablecoin connu.")
        self.share, self.pair = share, pair

    def apply(self, weights: pd.Series) -> pd.Series:
        if self.share == 0:
            return weights
        result = weights * (1 - self.share)
        result[self.pair] = self.share
        return result