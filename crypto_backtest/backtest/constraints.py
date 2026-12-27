"""Contraintes sur les poids cibles."""
import pandas as pd

from crypto_backtest.backtest.base import Constraint, register_constraint
from crypto_backtest.exceptions import ConfigError


"""Contraintes sur les poids cibles."""
import pandas as pd

from crypto_backtest.backtest.base import Constraint, register_constraint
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
