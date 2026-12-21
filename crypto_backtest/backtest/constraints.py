"""Contraintes sur les poids cibles."""
import pandas as pd

from crypto_backtest.backtest.base import Constraint, register_constraint
from crypto_backtest.exceptions import ConfigError

# pour kelie : peut etre on devrait mettre un poids min as well ? idkkkkkk

@register_constraint("max_weight")
class MaxWeight(Constraint):
    """Plafonne chaque poids à `limit` et redistribue l'excès, au prorata, sur les autres."""

    def __init__(self, limit: float):
        if not 0 < limit <= 1:
            raise ConfigError(f"limit doit être dans ]0, 1] (reçu : {limit}).")
        self.limit = limit

    def apply(self, weights: pd.Series) -> pd.Series:
        if len(weights) * self.limit < 1 - 1e-12:
            raise ConfigError(
                f"Impossible : {len(weights)} actifs avec un poids maximal de {self.limit} "
                f"ne peuvent pas totaliser 100 %.")
        w = weights.astype(float).copy()
        capped = pd.Series(False, index=w.index)
        while True:
            over = (w > self.limit + 1e-12) & ~capped
            if not over.any():
                break
            capped |= over
            w[capped] = self.limit
            free = ~capped
            if not free.any():
                break
            w[free] = w[free] / w[free].sum() * (1 - w[capped].sum())
        return w
