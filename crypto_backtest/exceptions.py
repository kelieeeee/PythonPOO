"""Exceptions propres au package (jamais de print pour signaler une erreur)."""


class BacktestError(Exception):
    """Racine de toutes les erreurs du package."""


class ConfigError(BacktestError):
    """Configuration invalide ou incomplète."""


class DataError(BacktestError):
    """Erreur générique de la couche de données."""

class DataFetchError(DataError):
    """L'API est injoignable ou répond en erreur."""

class DataNotFoundError(DataError):
    """Donnée absente : fichier manquant, thème inconnu, période sans données."""


class MarketCapHistoryUnavailableError(DataError):
    """Market cap indisponible à la date demandée (historique limité à 365 jours).

    Utiliser la market cap actuelle pour une date passée est interdit (biais d'anticipation).
    """
