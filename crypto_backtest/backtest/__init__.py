# Importer les modules déclenche les décorateurs d'enregistrement (registre des briques).
import crypto_backtest.backtest.selections # noqua: F401
import crypto_backtest.backtest.weightings # noqua: F401
import crypto_backtest.backtest.constraints # noqua: F401

from crypto_backtest.backtest.engine import run_backtest  # noqa: E402  (après l'enregistrement)
from crypto_backtest.backtest.results import BacktestResult  # noqa: E402

__all__ = ["run_backtest", "BacktestResult"]
