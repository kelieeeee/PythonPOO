"""Contrats du moteur : classes abstraites, données partagées et registre des briques.

Le moteur ne connaît que ces interfaces. Ajouter une brique = écrire une classe qui
hérite de Selection / Weighting / Constraint et la décorer avec @register_...("nom").
"""
import pandas as pd
from abc import ABC, abstractmethod
from dataclasses import dataclass

from crypto_backtest.exceptions import ConfigError, DataNotFoundError


@dataclass(frozen=True)
class MarketData:
    """Données passées aux briques : prix et market caps (format large, colonnes = paires)."""

    prices: pd.DataFrame
    market_caps: pd.DataFrame


class Selection(ABC):
    """Choisit les actifs parmi les paires éligibles."""

    #: historique de prix minimal dont la sélection a besoin (lookback, L...)
    required_history: int = 0
    requires_market_cap: bool = False
    required_params: tuple = ()

    @abstractmethod
    def select(self, date: pd.Timestamp, pairs: list[str], data: MarketData) -> list[str]:
        """Paires retenues à `date`, avec les seules données disponibles à cette date."""


class Weighting(ABC):
    """Attribue un poids à chaque actif sélectionné (somme = 1)."""

    #: historique de prix minimal dont la pondération a besoin (ex. fenêtre de volatilité)
    required_history: int = 0
    requires_market_cap: bool = False
    required_params: tuple = ()

    @abstractmethod
    def weights(self, date: pd.Timestamp, selected: list[str], data: MarketData) -> pd.Series:
        """Poids cibles indexés par paire."""


class Constraint(ABC):
    """Modifie des poids cibles (ex. poids maximal) en conservant une somme de 1."""

    priority: int = 0

    @abstractmethod
    def apply(self, weights: pd.Series) -> pd.Series:
        """Poids après contrainte."""


# une méthode commune réutilisé dans les briques de sélection
def price_window(date: pd.Timestamp, pairs: list[str], data: MarketData, length: int) -> pd.DataFrame:
    """Les `length` derniers prix jusqu'à `date` inclus (jamais après), pour les actifs
    dont l'historique est complet sur toute la fenêtre."""
    prices = data.prices.loc[:date, data.prices.columns.intersection(pairs)]
    window = prices.tail(length)
    if len(window) < length:
        raise DataNotFoundError(f"{date.date()} : moins de {length} dates de prix disponibles.")
    return window.dropna(axis=1)


# --- c'est ce qui traduit la configuration (input) en nos classe ---
_REGISTRY: dict[str, dict[str, type]] = {"selection": {}, "weighting": {}, "constraint": {}}

def available(kind: str) -> list[str]: # pour ne pas coder en dur le steamlit
    """Noms des briques enregistrées par les décorateurs."""
    return list(_REGISTRY[kind])

def label(kind: str, name: str) -> str:
    """Nom affiché d'une brique, ou son nom technique si elle n'en a pas."""
    return getattr(_REGISTRY[kind][name], "label", name)

def get_required_params(kind: str, name: str) -> tuple:
    """Paramètres nécessaires à chaque brique."""
    return _REGISTRY[kind][name].required_params

def _register(kind: str, name: str):
    def decorator(cls):
        if name in _REGISTRY[kind]:
            raise ConfigError(f"{kind} '{name}' déjà enregistrée.")
        _REGISTRY[kind][name] = cls
        return cls

    return decorator


def register_selection(name: str):
    return _register("selection", name)


def register_weighting(name: str):
    return _register("weighting", name)


def register_constraint(name: str):
    return _register("constraint", name)


def build(kind: str, params: dict):
    """Construit une brique depuis un bloc de config : {"type": "momentum", "n": 10, ...}."""
    params = dict(params)
    name = params.pop("type", None)
    if name is None:
        raise ConfigError(f"Le bloc '{kind}' doit contenir une clé 'type'.")
    if name not in _REGISTRY[kind]:
        raise ConfigError(f"{kind} inconnue : '{name}'. Disponibles : {sorted(_REGISTRY[kind])}")
    try:
        return _REGISTRY[kind][name](**params)
    except TypeError as exc:
        raise ConfigError(f"Paramètres invalides pour {kind} '{name}' : {exc}") from exc
