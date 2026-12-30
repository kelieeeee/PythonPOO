"""Interface Streamlit : l'utilisateur choisit sa stratégie, l'app fabrique le dictionnaire de
configuration, le valide avec les briques du framework, puis lance le moteur (run_backtest)
et affiche track record, poids et métriques.

Lancer depuis la racine du repo :  python -m streamlit run app.py

L'app n'a AUCUNE logique de stratégie : elle ne fait que
    1. produire un dictionnaire (le format lu par le moteur) ;
    2. appeler build(), les Universe, la source de données et run_backtest du framework ;
    3. afficher les erreurs du package (BacktestError) au lieu de planter.
"""
import os
from pathlib import Path
import pandas as pd
import streamlit as st

from crypto_backtest.backtest import BacktestResult, run_backtest
from crypto_backtest.backtest.base_backtest import build, available, label, get_required_params
from crypto_backtest.backtest.engine import build_universe, target_weights
from crypto_backtest.data import CsvDataSource

from crypto_backtest.data.api_source import ApiDataSource
from crypto_backtest.exceptions import BacktestError, ConfigError


DATA_DIR = Path(os.getenv("CRYPTO_DATA_DIR", Path(__file__).parent / "local_csv"))
MARKET_CAPS_FILE = "marketcap.csv"

REBALANCE = {"Quotidien": "daily", "Hebdomadaire": "weekly", "Mensuel": "monthly",
             "Trimestriel": "quarterly"}

ALL_SELECTIONS = available("selection")
ALL_WEIGHTINGS = available("weighting")
# Les trois familles de l'énoncé = trois configurations de départ. Toutes les briques restent
# choisissables dans chacune : c'est ainsi qu'on les combine, ça permet juste d'afficher des familles par défaut dans st.
FAMILIES = {
    "Indice de marché": {"universe": "market", "selection": "top_market_cap", "weighting": "market_cap", "n": 10},
    "Indice thématique": {"universe": "theme", "selection": "top_market_cap", "weighting": "market_cap", "n": 5},
    "Quantitatif long-only": {"universe": "market", "selection": "momentum", "weighting": "equal", "n": 10},
}


st.set_page_config(page_title="Backtest crypto", layout="wide")
st.title("Backtest de stratégies crypto long-only")


# ------------------------------------------------------------------ chargement des données (1 seule fois)
data_source = st.sidebar.radio("Source de données", ["csv", "api"])
symbols = None
if data_source == "api":
    text = st.sidebar.text_area(
        "Paires à charger",
        "BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, ADAUSDT, DOGEUSDT, AVAXUSDT, "
        "LINKUSDT, DOTUSDT, LTCUSDT, UNIUSDT, USDCUSDT")
    symbols = tuple(s.strip().upper() for s in text.split(",") if s.strip())


@st.cache_resource(ttl=3600)
def get_source(kind: str, symbols: tuple | None):
    if kind == "api":
        return ApiDataSource(DATA_DIR / "api_cache", symbols=symbols)
    return CsvDataSource(DATA_DIR, market_caps_file=MARKET_CAPS_FILE)


def market_cap_window(kind: str):
    if kind == "api":
        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        return today - pd.Timedelta(days=364), today - pd.Timedelta(days=1)
    dates = pd.read_csv(DATA_DIR / MARKET_CAPS_FILE, usecols=["date"], parse_dates=["date"])["date"]
    return dates.min(), dates.max()

progress_box = st.empty()


def show_progress(message: str, fraction: float | None = None) -> None:
    if fraction is None:
        progress_box.info(message)
    else:
        progress_box.progress(fraction, text=message)


if data_source == "api":
    st.info("Mode API : le premier chargement peut prendre plusieurs minutes. Ce n'est pas un blocage.")
try:
    source = get_source(data_source, symbols)
    if data_source == "api":
        source.on_progress = show_progress
    with st.spinner("Chargement des données…"):
        prices_all = source.get_prices("2017-01-01", "2100-01-01")
        themes_available = source.list_themes()
    mcap_first, mcap_last = market_cap_window(data_source)
except (BacktestError, OSError, ValueError) as exc:
    st.error(f"Impossible de charger les données : {exc}")
    st.stop()
prices_first, prices_last = prices_all.index.min().date(), prices_all.index.max().date()


# ------------------------------------------------------------------ 1. stratégie
st.sidebar.header("1. Stratégie")
family = st.sidebar.selectbox("Famille (point de départ)", list(FAMILIES))
spec = FAMILIES[family]

# définition de l'univers
universe_cfg: dict = {"min_history_days": st.sidebar.slider("Historique minimal (jours)", 1, 365, 30)}
mode = "theme" if st.sidebar.radio(
    "Univers", ["Tout le marché", "Thème(s)"], index=int(spec["universe"] == "theme"),
    key=f"univers_{family}") == "Thème(s)" else "market"
if mode == "theme":
    universe_cfg["type"] = "theme"
    universe_cfg["themes"] = st.sidebar.multiselect(
        "Thème(s) CoinGecko (union des membres)", themes_available, help="Tapez pour filtrer la liste")
else:
    universe_cfg["type"] = "market"

universe_cfg["include_stables"] = st.sidebar.checkbox("Inclure les stablecoins", value=False)

# ################################## pour la sélection des titres #####################################
sel_type = st.sidebar.selectbox("Sélection", ALL_SELECTIONS, index=ALL_SELECTIONS.index(spec["selection"]),
                                format_func=lambda x: label("selection", x), key=f"sel_{family}")

selection_cfg = {"type": sel_type, "n": int(st.sidebar.number_input("Nombre d'actifs (N)", 1, 200, spec["n"], key=f"n_{family}"))}
if "lookback" in get_required_params("selection", sel_type):
    selection_cfg["lookback"] = int(st.sidebar.number_input("Lookback sélection (jours)", 1, 365, 30))

# ##################################### pondérations #####################################
w_type = st.sidebar.selectbox("Pondération", ALL_WEIGHTINGS, index=ALL_WEIGHTINGS.index(spec["weighting"]),
                              format_func=lambda x: label("weighting", x), key=f"w_{family}")

weighting_cfg = {"type": w_type}
if "lookback" in get_required_params("weighting", w_type):
    weighting_cfg["lookback"] = int(st.sidebar.number_input("Lookback pondération (jours)", 1, 365, 30))


constraints_cfg = []
max_weight = None
if st.sidebar.checkbox("Poids maximal par actif", value=True):
    max_weight = st.sidebar.slider("Poids max (%)", 5, 100, 30) / 100
    constraints_cfg.append({"type": "max_weight", "limit": max_weight})

if universe_cfg["include_stables"] and st.sidebar.checkbox("Plafonner le total des stablecoins"):
    cap = {"type": "max_stable",
           "limit": st.sidebar.slider("Total stablecoins max (%)", 0, 100, 20) / 100}
    if max_weight:
        cap["max_weight"] = max_weight
    constraints_cfg.append(cap)

_sel, _wgt = build("selection", selection_cfg), build("weighting", weighting_cfg)
needs_market_cap = _sel.requires_market_cap or _wgt.requires_market_cap

# ------------------------------------------------------------------ 2. période et paramètres généraux
st.sidebar.header("2. Période")
if needs_market_cap:
    min_date, max_date = mcap_first.date(), min(mcap_last.date(), prices_last)
    st.sidebar.caption(f"Cette stratégie utilise la market cap, disponible du {min_date} au {max_date} "
                       "seulement (limite CoinGecko : 365 jours).")
    default_start = min_date
else:
    min_date, max_date = prices_first, prices_last
    st.sidebar.caption(f"Prix disponibles du {min_date} au {max_date}.")
    default_start = max(min_date, max_date - pd.Timedelta(days=730))
start = st.sidebar.date_input("Début", value=default_start, min_value=min_date, max_value=max_date)
end = st.sidebar.date_input("Fin", value=max_date, min_value=min_date, max_value=max_date)
rebalance = REBALANCE[st.sidebar.selectbox("Rebalancement", list(REBALANCE), index=2)]
initial_value = st.sidebar.number_input("Valeur initiale du track record", min_value=1.0, value=100.0)
risk_free_pct = st.sidebar.number_input("Taux sans risque annuel (%)", value=0.0, step=0.25)

# ------------------------------------------------------------------ le dictionnaire de configuration
config = {
    "start": str(start), "end": str(end), "initial_value": initial_value,
    "rebalance": rebalance, "risk_free_rate": risk_free_pct / 100, "data_source": data_source,
    "universe": universe_cfg,
    "strategy": {"selection": selection_cfg, "weighting": weighting_cfg, "constraints": constraints_cfg},
}

if symbols:
    config["api_symbols"] = list(symbols)
# ------------------------------------------------------------------ construction et validation

def build_strategy_components(cfg: dict):
    return (build("selection", cfg["selection"]), build("weighting", cfg["weighting"]),
            [build("constraint", c) for c in cfg["constraints"]])

def compute_weights(cfg: dict, date) -> tuple[pd.Series, int]: # pour avoir les poids cibles à une date choisie !
    """Aperçu des poids cibles à une date donnée."""
    date = pd.Timestamp(date)
    selection, weighting, constraints = build_strategy_components(cfg["strategy"])
    universe = build_universe(cfg["universe"], source)

    prices = source.get_prices("2017-01-01", date)
    caps = source.get_market_caps(date, date) if needs_market_cap else None

    required = max(selection.required_history, weighting.required_history)
    pairs = universe.eligible(prices, date, required, market_caps=caps)

    weights = target_weights(date, prices, caps, universe, selection, weighting, constraints)

    return weights.sort_values(ascending=False), len(pairs)


# ------------------------------------------------------------------ affichage des résultats
def show_result(result: BacktestResult) -> None:
    m = result.metrics # de l'engine
    cols = st.columns(5)
    cols[0].metric("Rendement total", f"{m['total_return']:.2%}")
    cols[1].metric("Rendement annualisé", f"{m['annualized_return']:.2%}")
    cols[2].metric("Volatilité annualisée", f"{m['annualized_volatility']:.2%}")
    cols[3].metric("Ratio de Sharpe", "n/a" if pd.isna(m["sharpe_ratio"]) else f"{m['sharpe_ratio']:.2f}")
    cols[4].metric("Max drawdown", f"{m['max_drawdown']:.2%}")

    st.markdown("**Track record**")
    st.line_chart(result.track_record)

    effective = result.effective_weights
    top = effective.mean().nlargest(10).index
    chart = effective[top].copy()
    chart["Autres"] = effective.drop(columns=top).sum(axis=1)
    st.markdown("**Poids effectifs quotidiens** (10 plus gros en moyenne, le reste regroupé)")
    st.area_chart(chart)

    tab_target, tab_effective, tab_metrics = st.tabs(["Poids cibles", "Poids effectifs", "Métriques"])
    tab_target.dataframe((result.target_weights * 100).round(2).rename_axis("date"))
    tab_effective.dataframe((effective * 100).round(2).rename_axis("date"))
    tab_metrics.dataframe(pd.Series(m, name="valeur").rename_axis("métrique").to_frame())

    st.markdown("**Export CSV**")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Track record", result.track_record.rename("track_record").rename_axis("date").to_csv(),
                       "track_record.csv", "text/csv")
    d2.download_button("Poids cibles", result.target_weights.rename_axis("date").to_csv(),
                       "target_weights.csv", "text/csv")
    d3.download_button("Poids effectifs", effective.rename_axis("date").to_csv(),
                       "effective_weights.csv", "text/csv")
    d4.download_button("Métriques", pd.Series(m, name="value").rename_axis("metric").to_csv(),
                       "metrics.csv", "text/csv")


# ------------------------------------------------------------------ page
st.subheader("Validation")

try: # checks préalables pour être sûr que la config est ok
    if pd.Timestamp(config["start"]) >= pd.Timestamp(config["end"]):
        raise ConfigError("La date de début doit précéder la date de fin.")
    build_universe(config["universe"],source)
    build_strategy_components(config["strategy"])
    source.get_prices(config["start"], config["end"])
    if needs_market_cap:
        source.get_market_caps(config["start"], config["end"])     # MarketCapHistoryUnavailableError si hors fenêtre
    progress_box.empty()
    st.success("Configuration valide")
except BacktestError as exc:
    st.error(f"{type(exc).__name__} : {exc}")
    st.stop()


st.divider()
st.subheader("Backtest")
if st.button("Lancer le backtest", type="primary"):
    try:
        with st.spinner("Backtest en cours…"):
            st.session_state["result"] = run_backtest(config, source=source)
            progress_box.empty()    
    except BacktestError as exc:
        st.session_state.pop("result", None)
        st.error(f"{type(exc).__name__} : {exc}")

result = st.session_state.get("result")
if result is not None:
    if result.config != config:
        st.warning("Les paramètres ont changé depuis ce résultat : relancez le backtest pour le mettre à jour.")
    show_result(result)

st.divider()
with st.expander("Aperçu des poids cibles à une date"):
    preview_date = st.date_input("Date de rebalancement à visualiser", value=start,
                                 min_value=start, max_value=end)
    if st.button("Calculer les poids"):
        try:
            weights, n_eligible = compute_weights(config, preview_date)
        except BacktestError as exc:
            st.error(f"{type(exc).__name__} : {exc}")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Actifs éligibles", n_eligible)
            c2.metric("Actifs retenus", len(weights))
            c3.metric("Somme des poids", f"{weights.sum():.2%}")
            table = (weights * 100).round(2).rename("poids (%)").rename_axis("paire").to_frame()
            st.dataframe(table)
            st.bar_chart(weights.rename("poids").rename_axis("paire").reset_index(), x="paire", y="poids")
