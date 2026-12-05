"""Fonctions d'évaluation, de calibration purgée, de backtest et d'interprétation SHAP.

Spécification des modèles (corrigée le 05/12/2026) :

- les modèles apprennent log(y), avec y la variance réalisée future ; leurs variables
  d'échelle « variance » ou « volatilité » sont donc passées au logarithme
  (``transformer_variables``), sinon un modèle linéaire extrapole les pics de crise
  et l'exponentielle fait exploser la prévision ;
- repasser de log(y) à y par exp() donne la médiane, pas l'espérance, donc sous-estime
  la variance : chaque prévision est multipliée par le facteur de Duan (1983), estimé
  sur l'apprentissage seul ;
- un modèle HAR (Corsi, 2009) en logarithme sert de modèle linéaire de référence, avec les
  variables d'options de l'ensemble en plus (``colonnes_har``).
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from portefeuille.config import HORIZON, POIDS_IEF, POIDS_SPY, SEANCES_PAR_AN

# Variables d'échelle « variance » (en décimal annualisé) : passées au logarithme.
PREFIXES_VARIANCE = ("var_", "semivar_")
# Volatilités en % (IV Bloomberg, volatilité locale, indices VIX) : passées en log-variance.
PREFIXES_VOLATILITE = ("iv_", "vl_")
COLONNES_VIX = ("vix9d", "vix", "vix3m", "vix6m")
# Modèle HAR : composantes hebdomadaire, mensuelle et trimestrielle, puis variables d'options.
COLONNES_HAR = ("var_panier_5", "var_panier_21", "var_panier_63")
COLONNES_HAR_OPTIONS = ("vix", "iv_30j_100spot_pct", "pente_60j_30j_points", "skew_30j_points",
                        "vl_30j_100spot_pct", "skew_vl_30j_points")


def transformer_variables(X: pd.DataFrame) -> pd.DataFrame:
    """Met les variables sur l'échelle de la cible, log(variance).

        variance v (var_*, semivar_*)        →  ln(max(v, 10⁻⁸))
        volatilité σ en % (iv_*, vl_*, VIX)   →  ln((σ / 100)²), une log-variance

    Les autres variables (rendements, corrélations, skews, pentes, indice SKEW) gardent leur
    échelle : elles peuvent être négatives et ne sont pas des variances. Le plancher 10⁻⁸
    protège des fenêtres de 5 séances sans baisse (semi-variance nulle).
    """
    resultat = X.copy()
    for colonne in X.columns:
        if colonne.startswith(PREFIXES_VARIANCE):
            resultat[colonne] = np.log(X[colonne].clip(lower=1e-8))
        elif colonne.startswith(PREFIXES_VOLATILITE) or colonne in COLONNES_VIX:
            resultat[colonne] = np.log((X[colonne] / 100.0) ** 2)
    return resultat


def colonnes_har(colonnes) -> list[str]:
    """Colonnes du HAR : les trois variances du panier, plus les variables d'options présentes."""
    return [c for c in (*COLONNES_HAR, *COLONNES_HAR_OPTIONS) if c in colonnes]


def facteur_duan(log_y_train: pd.Series, log_pred_train: np.ndarray) -> float:
    """Facteur de retransformation de Duan, estimé sur l'apprentissage.

        f = moyenne_i exp(ln y_i − ln ŷ_i)        prévision corrigée = f · exp(ln ŷ)

    Si les résidus en logarithme ont une variance s², f ≈ exp(s²/2) > 1 : sans lui,
    exp(ln ŷ) estime la médiane de y, plus basse que sa moyenne.
    """
    return float(np.mean(np.exp(np.asarray(log_y_train) - np.asarray(log_pred_train))))


GRILLES_MODELES = {
    "har": (
        lambda p: LinearRegression(),
        {},
    ),
    "ridge": (
        lambda p: make_pipeline(StandardScaler(), Ridge(**p)),
        {"alpha": [0.1, 1., 10., 100., 300., 1000., 3000., 10000., 30000.]},
    ),
    "foret": (
        lambda p: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, **p),
        {"max_depth": [1, 2, 3, 6, 10], "min_samples_leaf": [5, 10, 30]},
    ),
    "xgboost": (
        lambda p: xgb.XGBRegressor(random_state=42, n_jobs=1, **p),
        {"max_depth": [1, 2, 3, 4], "learning_rate": [0.01, 0.03, 0.1], "n_estimators": [25, 50, 100, 250]},
    ),
}


def verifier_cibles(cibles: pd.DataFrame, seances: pd.DatetimeIndex) -> None:
    """Vérifie les dates de réalisation et la cohérence des deux unités de cible."""
    calendrier = seances.to_series()
    for colonne, decalage in (("execution", 1), ("fin_cible", HORIZON + 1)):
        attendu = calendrier.shift(-decalage).reindex(cibles.index).astype(cibles[colonne].dtype)
        if not cibles[colonne].equals(attendu):
            raise ValueError(f"Dates incohérentes dans {colonne}.")
    disponible = cibles.fin_cible.notna()
    variance = cibles.loc[disponible, "variance_21j_ann"]
    if (cibles.loc[~disponible, ["variance_21j_ann", "vol_21j_ann"]].notna().any().any()
            or not np.isfinite(variance).all() or not (variance > 0).all()
            or not np.allclose(np.sqrt(variance), cibles.loc[disponible, "vol_21j_ann"],
                               rtol=1e-8, atol=0)):
        raise ValueError("Cibles manquantes, non positives ou incohérentes.")


def scores_prevision(observe: pd.Series | np.ndarray, predit: pd.Series | np.ndarray) -> dict[str, float]:
    """Calcule MAE (vol), RMSE (vol), QLIKE (variance) et R² (vol) sur des variances annualisées."""
    if isinstance(observe, pd.Series) and isinstance(predit, pd.Series) and not observe.index.equals(predit.index):
        raise ValueError("Les dates des cibles et des prévisions doivent correspondre.")
    obs = np.asarray(observe, dtype=float)
    pred = np.asarray(predit, dtype=float)
    if (obs.shape != pred.shape or obs.size < 2 or not np.isfinite(obs).all()
            or not np.isfinite(pred).all() or (obs <= 0).any() or (pred <= 0).any()):
        raise ValueError("Les scores exigent des variances positives, finies et alignées.")
    erreur = np.sqrt(pred) - np.sqrt(obs)
    ratio = obs / pred
    return {
        "mae_vol_points": float(100.0 * np.mean(np.abs(erreur))),
        "rmse_vol_points": float(100.0 * np.sqrt(np.mean(erreur ** 2))),
        "qlike": float(np.mean(ratio - np.log(ratio) - 1.0)),
        "r2_vol": float(r2_score(np.sqrt(obs), np.sqrt(pred))),
    }


def decoupages_purges(
    index_valide: pd.DatetimeIndex,
    fin_cible: pd.Series,
    debut_test: pd.Timestamp = pd.Timestamp("2020-01-01"),
) -> list[tuple[str, pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Construit la validation croissante purgée (2015–2019) puis le découpage train/test."""
    fin = fin_cible.loc[index_valide]
    if (not index_valide.is_monotonic_increasing or not index_valide.is_unique
            or not (fin > fin.index).all()):
        raise ValueError("Signaux et fins de cible incohérents pour le découpage.")
    entrainement = index_valide[fin < debut_test]
    test = index_valide[index_valide >= debut_test]
    decoupages = []
    for annee in range(2015, 2020):
        debut = pd.Timestamp(annee, 1, 1)
        fin_an = pd.Timestamp(annee + 1, 1, 1)
        apprentissage = index_valide[fin < debut]
        validation = entrainement[(entrainement >= debut) & (entrainement < fin_an)]
        decoupages.append((str(annee), apprentissage, validation))
    decoupages.append(("test", entrainement, test))
    if any(len(train) < 2 or len(evaluation) < 2 for _, train, evaluation in decoupages):
        raise ValueError("Échantillon insuffisant pour un découpage.")
    return decoupages


def estimer_garch(
    rendements: pd.Series,
    dates: pd.DatetimeIndex,
    borne: pd.Timestamp,
) -> tuple[pd.Series, dict[str, float]]:
    """Estime un GARCH(1,1) à moyenne nulle avant ``borne`` puis prévoit la variance à 21 séances."""
    carres = (100.0 * rendements).pow(2)
    historique = carres.loc[carres.index < borne].to_numpy()
    initiale = historique.mean()

    def variances(parametres, observations):
        omega, alpha, beta = parametres
        entrees = np.r_[0.0, omega + alpha * observations]
        filtre, _ = lfilter([1.0], [1.0, -beta], entrees, zi=[initiale])
        return filtre

    def perte(parametres):
        variance = variances(parametres, historique)[:-1]
        return np.mean(np.log(variance) + historique / variance)

    resultat = minimize(
        perte, [0.05 * initiale, 0.05, 0.9], method="SLSQP",
        bounds=[(1e-8, None), (0.0, 0.999), (0.0, 0.999)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
    )
    if not resultat.success:
        raise RuntimeError(f"Échec de l'estimation GARCH avant {borne.date()} ({resultat.message}).")
    omega, alpha, beta = resultat.x
    persistance = alpha + beta
    long_terme = omega / (1.0 - persistance)
    prochain = pd.Series(variances(resultat.x, carres.to_numpy())[1:], index=carres.index)
    facteur = np.mean(persistance ** np.arange(1, HORIZON + 1))
    prevision = long_terme + (prochain.loc[dates] - long_terme) * facteur
    return prevision * SEANCES_PAR_AN / 100.0 ** 2, {
        "omega": float(omega), "alpha": float(alpha), "beta": float(beta),
    }


def calibrer_et_prevoir(
    X: pd.DataFrame,
    y: pd.Series,
    decoupages: list[tuple[str, pd.DatetimeIndex, pd.DatetimeIndex]],
    X_backtest: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame | None, dict]:
    """Calibre HAR, Ridge, Forêt aléatoire et XGBoost sur log(y) par QLIKE croissante purgée.

    Les variables passent par ``transformer_variables`` ; le HAR n'en garde que
    ``colonnes_har``. Chaque prévision, en validation comme en test, est
    f · exp(ln ŷ), avec f le facteur de Duan de l'apprentissage du pli : la sélection des
    hyperparamètres porte donc sur les prévisions réellement utilisées.

    Retourne les modèles ajustés, les prévisions de variance (corrigées) sur le test et
    sur ``X_backtest``, et pour chaque modèle ses paramètres, sa QLIKE de validation, son
    facteur de Duan et ses colonnes.
    """
    if (not X.index.equals(y.index) or not X.columns.is_unique
            or not np.isfinite(X.to_numpy()).all()
            or not np.isfinite(y).all() or not (y > 0).all()):
        raise ValueError("Les variables et les cibles d'apprentissage doivent être alignées et finies.")
    log_y = np.log(y)
    X = transformer_variables(X)
    X_backtest = transformer_variables(X_backtest) if X_backtest is not None else None
    folds = decoupages[:-1]
    _, entrainement, test = decoupages[-1]

    modeles_ajustes = {}
    predictions_test = pd.DataFrame(index=test)
    predictions_bt = pd.DataFrame(index=X_backtest.index) if X_backtest is not None else None
    infos_retenus = {}

    if X_backtest is not None:
        if not X_backtest.columns.equals(X.columns):
            raise ValueError("Les variables de simulation doivent correspondre à celles de l'apprentissage.")
        valides_bt = np.isfinite(X_backtest).all(axis=1)

    for nom, (construire, grille) in GRILLES_MODELES.items():
        colonnes = colonnes_har(X.columns) if nom == "har" else list(X.columns)
        Xm = X[colonnes]
        candidats = []
        essais = []
        for params in ParameterGrid(grille):
            morceaux = []
            for periode, train, validation in folds:
                modele = construire(params).fit(Xm.loc[train], log_y.loc[train])
                f = facteur_duan(log_y.loc[train], modele.predict(Xm.loc[train]))
                predit = pd.Series(f * np.exp(modele.predict(Xm.loc[validation])), index=validation)
                morceaux.append(predit)
                essais.append({"periode": periode, "parametres": str(params), **params,
                               **scores_prevision(y.loc[validation], predit)})
            concat = pd.concat(morceaux)
            bilan = scores_prevision(y.loc[concat.index], concat)
            essais.append({"periode": "2015-2019", "parametres": str(params), **params, **bilan})
            qlike_cv = bilan["qlike"]
            candidats.append((qlike_cv, params))

        cv_qlike, meilleurs_params = min(candidats, key=lambda c: c[0])
        modele = construire(meilleurs_params).fit(Xm.loc[entrainement], log_y.loc[entrainement])
        modeles_ajustes[nom] = modele
        f = facteur_duan(log_y.loc[entrainement], modele.predict(Xm.loc[entrainement]))
        predictions_test[nom] = f * np.exp(modele.predict(Xm.loc[test]))

        if X_backtest is not None:
            serie_bt = pd.Series(np.nan, index=X_backtest.index, dtype=float)
            serie_bt.loc[valides_bt] = f * np.exp(modele.predict(X_backtest.loc[valides_bt, colonnes]))
            predictions_bt[nom] = serie_bt

        infos_retenus[nom] = {
            "parametres": meilleurs_params,
            "cv_qlike": float(cv_qlike),
            "facteur_duan_train": f,
            "colonnes": colonnes,
            "essais": essais,
        }

    return modeles_ajustes, predictions_test, predictions_bt, infos_retenus


def simuler_portefeuille(
    vol_prevue: pd.Series | None,
    marche: pd.DataFrame,
    pas_reallocation: int = 1,
    frais_pb: float = 5.0,
    objectif_vol: float = 0.08,
) -> pd.DataFrame:
    """Simule le portefeuille 60/40 + cash avec exécution en s+1, dérive des poids et frais.

    Si ``vol_prevue`` est ``None``, simule le panier 60/40 toujours investi à 100 %.
    """
    if len(marche) < 3:
        raise ValueError("La fenêtre de marché doit contenir au moins 3 séances.")
    colonnes_req = ["spy_return", "ief_return", "cash_tbill_rendement_jour"]
    if not np.isfinite(marche[colonnes_req].to_numpy()).all():
        raise ValueError("Les séries de marché et de cash doivent être finies.")
    if pas_reallocation < 1:
        raise ValueError("pas_reallocation doit être >= 1.")

    dates = marche.index
    r_spy = marche["spy_return"].to_numpy()
    r_ief = marche["ief_return"].to_numpy()
    r_cash = marche["cash_tbill_rendement_jour"].to_numpy()

    w_spy, w_ief, w_cash = 0.0, 0.0, 1.0
    richesse = 1.0
    lignes = []

    for k in range(len(dates) - 2):
        s_k, u_k, t_k = dates[k], dates[k + 1], dates[k + 2]
        reallouer = False
        a_cible = np.nan

        if k % pas_reallocation == 0:
            if vol_prevue is None:
                a_cible = 1.0
                reallouer = True
            else:
                sigma = vol_prevue.get(s_k, np.nan)
                if np.isfinite(sigma) and sigma > 0.0:
                    a_cible = min(1.0, objectif_vol / float(sigma))
                    reallouer = True

        if reallouer:
            w_spy_cible = POIDS_SPY * a_cible
            w_ief_cible = POIDS_IEF * a_cible
            w_cash_cible = 1.0 - a_cible
            echange = abs(w_spy_cible - w_spy) + abs(w_ief_cible - w_ief)
            cout = (frais_pb * 1e-4) * echange
            w_spy, w_ief, w_cash = w_spy_cible, w_ief_cible, w_cash_cible
        else:
            echange = 0.0
            cout = 0.0

        exposition = w_spy + w_ief
        rs, ri, rc = float(r_spy[k + 2]), float(r_ief[k + 2]), float(r_cash[k + 2])
        r_brut = w_spy * rs + w_ief * ri + w_cash * rc
        r_net = (1.0 - cout) * (1.0 + r_brut) - 1.0
        richesse *= 1.0 + r_net

        lignes.append({
            "date": t_k,
            "signal_date": s_k,
            "execution_date": u_k,
            "exposition": exposition,
            "echange_etf": echange,
            "cout": cout,
            "rendement_brut": r_brut,
            "rendement_net": r_net,
            "rendement_cash": rc,
            "richesse": richesse,
        })

        denom = 1.0 + r_brut
        w_spy = w_spy * (1.0 + rs) / denom
        w_ief = w_ief * (1.0 + ri) / denom
        w_cash = w_cash * (1.0 + rc) / denom

    return pd.DataFrame(lignes).set_index("date")


def metriques_portefeuille(trajectoire: pd.DataFrame) -> dict[str, float]:
    """Calcule les indicateurs de gestion (rendement net, vol, Sharpe, max drawdown, turnover)."""
    n = len(trajectoire)
    rend_net = trajectoire["rendement_net"]
    exces = rend_net - trajectoire["rendement_cash"]
    richesse_compl = np.r_[1.0, trajectoire["richesse"].to_numpy()]
    drawdowns = richesse_compl / np.maximum.accumulate(richesse_compl) - 1.0

    vol_ann = float(100.0 * np.sqrt(SEANCES_PAR_AN) * rend_net.std(ddof=1))
    std_exces = float(exces.std(ddof=1))
    sharpe = float(np.sqrt(SEANCES_PAR_AN) * exces.mean() / std_exces) if std_exces > 0 else np.nan

    return {
        "rendement_ann_pct": float(100.0 * (trajectoire["richesse"].iloc[-1] ** (SEANCES_PAR_AN / n) - 1.0)),
        "vol_realisee_pct": vol_ann,
        "ecart_cible_8pct": vol_ann - 8.0,
        "sharpe": sharpe,
        "max_drawdown_pct": float(100.0 * drawdowns.min()),
        "exposition_moy_pct": float(100.0 * trajectoire["exposition"].mean()),
        "turnover_ann_pct": float(100.0 * SEANCES_PAR_AN * trajectoire["echange_etf"].mean()),
        "frais_ann_pb": float(1e4 * SEANCES_PAR_AN * trajectoire["cout"].mean()),
    }


def extraire_shap_et_importances(
    modeles_ajustes: dict,
    X_test: pd.DataFrame,
    familles: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extrait TreeSHAP exact (XGBoost), coefficients standardisés (Ridge) et importances (Forêt)."""
    colonnes = list(X_test.columns)
    xgb_mod = modeles_ajustes["xgboost"]
    contribs = xgb_mod.get_booster().predict(xgb.DMatrix(X_test), pred_contribs=True)
    if not np.allclose(contribs.sum(axis=1), xgb_mod.predict(X_test), atol=1e-4):
        raise ValueError("L'additivité exacte TreeSHAP n'est pas satisfaite.")
    shap_xgb = contribs[:, :-1].astype(float)
    shap_xgb_df = pd.DataFrame(shap_xgb, index=X_test.index, columns=colonnes)

    pipe_ridge = modeles_ajustes["ridge"]
    scaler = pipe_ridge.named_steps["standardscaler"]
    reg_ridge = pipe_ridge.named_steps["ridge"]
    coef_std = reg_ridge.coef_
    shap_ridge = scaler.transform(X_test) * coef_std

    imp_foret = modeles_ajustes["foret"].feature_importances_

    shap_abs_moy = np.abs(shap_xgb).mean(axis=0)
    total_shap = shap_abs_moy.sum()
    corrs = [
        float(np.corrcoef(X_test[col], shap_xgb[:, i])[0, 1])
        if np.std(X_test[col]) > 0 and np.std(shap_xgb[:, i]) > 0 else np.nan
        for i, col in enumerate(colonnes)
    ]

    resume = pd.DataFrame({
        "variable": colonnes,
        "famille": [familles[c] for c in colonnes],
        "shap_abs_moy_xgb": shap_abs_moy,
        "part_shap_xgb_pct": 100.0 * shap_abs_moy / total_shap if total_shap > 0 else 0.0,
        "shap_moy_signe_xgb": shap_xgb.mean(axis=0),
        "corr_variable_shap_xgb": corrs,
        "coef_std_ridge": coef_std,
        "shap_abs_moy_ridge": np.abs(shap_ridge).mean(axis=0),
        "importance_foret": imp_foret,
    }).sort_values("shap_abs_moy_xgb", ascending=False).reset_index(drop=True)

    return resume, shap_xgb_df
