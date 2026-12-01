"""Calibre et évalue les prévisions de risque sur les variables historiques A."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portefeuille.config import (  # noqa: E402
    ETUDE, HORIZON, POIDS_IEF, POIDS_SPY, PREPARE, SEANCES, SEANCES_PAR_AN,
)

DEBUT_TEST = pd.Timestamp("2020-01-01")
CIBLE = "variance_21j_ann"
SORTIE = PREPARE.parent / "modeles" / "baseline_A"


def charger():
    a = pd.read_csv(PREPARE / "variables_A.csv", index_col="date", parse_dates=True)
    cibles = pd.read_csv(PREPARE / "cibles_futures.csv", index_col="date",
                        parse_dates=["date", "execution", "fin_cible"])
    prix = pd.read_csv(PREPARE / "prix_etf_et_spx.csv", index_col="date", parse_dates=True)
    if not (a.index.equals(ETUDE) and cibles.index.equals(ETUDE) and prix.index.equals(SEANCES)):
        raise ValueError("Les CSV préparés ne correspondent pas au calendrier NYSE attendu.")
    if a.shape[1] != 13 or not np.isfinite(a.to_numpy()).all():
        raise ValueError("Les 13 variables historiques doivent être complètes et finies.")
    calendrier = SEANCES.to_series()
    for colonne, decalage in (("execution", 1), ("fin_cible", HORIZON + 1)):
        attendu = calendrier.shift(-decalage).reindex(ETUDE).astype(cibles[colonne].dtype)
        if not cibles[colonne].equals(attendu):
            raise ValueError(f"Dates incohérentes dans {colonne}.")
    disponible = cibles.fin_cible.notna()
    variance = cibles.loc[disponible, CIBLE]
    if (cibles.loc[~disponible, [CIBLE, "vol_21j_ann"]].notna().any().any()
            or not np.isfinite(variance).all() or not (variance > 0).all()
            or not np.allclose(np.sqrt(variance), cibles.loc[disponible, "vol_21j_ann"],
                               rtol=1e-8, atol=0)):
        raise ValueError("Cibles manquantes, non positives ou incohérentes hors fin de série.")
    rendements = (POIDS_SPY * prix.spy_return + POIDS_IEF * prix.ief_return).iloc[1:]
    if not np.isfinite(rendements).all():
        raise ValueError("Rendements manquants ou non finis après l'amorçage.")
    return a.loc[disponible], cibles.loc[disponible], rendements


def scores(observe, predit):
    erreur = np.sqrt(predit) - np.sqrt(observe)
    ratio = observe / predit
    return {
        "mae_vol_points": 100 * np.abs(erreur).mean(),
        "rmse_vol_points": 100 * np.sqrt(np.mean(erreur**2)),
        "qlike": np.mean(ratio - np.log(ratio) - 1),
        "r2_vol": r2_score(np.sqrt(observe), np.sqrt(predit)),
    }


def garch(rendements, dates, borne):
    """Estime le GARCH avant la borne et filtre les rendements connus au signal."""
    carres = (100 * rendements).pow(2)
    historique = carres.loc[carres.index < borne].to_numpy()
    initiale = historique.mean()

    def variances(parametres, observations):
        omega, alpha, beta = parametres
        entrees = np.r_[0., omega + alpha * observations]
        filtre, _ = lfilter([1.], [1., -beta], entrees, zi=[initiale])
        return filtre

    def perte(parametres):
        variance = variances(parametres, historique)[:-1]
        return np.mean(np.log(variance) + historique / variance)

    resultat = minimize(
        perte, [0.05 * initiale, 0.05, 0.9], method="SLSQP",
        bounds=[(1e-8, None), (0., 0.999), (0., 0.999)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}],
    )
    if not resultat.success:
        raise RuntimeError(f"Échec de l'estimation GARCH avant {borne.date()} ({resultat.message}).")
    omega, alpha, beta = resultat.x
    persistance = alpha + beta
    long_terme = omega / (1 - persistance)
    prochain = pd.Series(variances(resultat.x, carres.to_numpy())[1:], index=carres.index)
    # La cible commence au deuxième rendement après le signal.
    facteur = np.mean(persistance ** np.arange(1, HORIZON + 1))
    prevision = long_terme + (prochain.loc[dates] - long_terme) * facteur
    return prevision * SEANCES_PAR_AN / 100**2, dict(
        omega=float(omega), alpha=float(alpha), beta=float(beta),
    )


def tracer(calibration, retenus, predictions):
    """Affiche les profils de validation et les prévisions hors échantillon."""
    figure = Figure(figsize=(12, 8), layout="constrained")
    axes = figure.subplots(2, 2).ravel()
    globales = calibration.loc[calibration.periode == "2015-2019"]
    ridge = globales.loc[globales.modele == "ridge"].sort_values("alpha")
    axes[0].plot(ridge.alpha, ridge.qlike, marker="o")
    axes[0].set(xscale="log", xlabel="Pénalité alpha", title="Ridge")
    for feuilles, profil in globales.loc[globales.modele == "foret"].groupby("min_samples_leaf"):
        profil = profil.sort_values("max_depth")
        axes[1].plot(profil.max_depth, profil.qlike, marker="o", label=f"Feuille min. {feuilles:g}")
    axes[1].set(xlabel="Profondeur maximale", title="Forêt aléatoire")
    axes[1].legend()
    for taux, profil in globales.loc[globales.modele == "xgboost"].groupby("learning_rate"):
        profil = profil.groupby("n_estimators").qlike.min()
        axes[2].plot(profil.index, profil, marker="o", label=f"Taux {taux:g}")
    axes[2].set(xlabel="Nombre d’arbres", title="XGBoost · meilleure profondeur par point")
    axes[2].legend()
    for axe, nom in zip(axes[:3], ("ridge", "foret", "xgboost"), strict=True):
        meilleur = globales.loc[(globales.modele == nom)
                                & (globales.parametres == str(retenus[nom]))].iloc[0]
        abscisse = {"ridge": "alpha", "foret": "max_depth", "xgboost": "n_estimators"}[nom]
        axe.scatter(meilleur[abscisse], meilleur.qlike, marker="*", s=155, color="#bd351d", zorder=5)
        axe.axhline(globales.loc[globales.modele == "garch", "qlike"].iloc[0],
                    color="#666666", linestyle="--", linewidth=1)
    for nom, params in retenus.items():
        par_an = calibration.loc[(calibration.modele == nom)
                                 & (calibration.periode != "2015-2019")]
        if nom != "garch":
            par_an = par_an.loc[par_an.parametres == str(params)]
        axes[3].plot(par_an.periode, par_an.qlike, marker="o", label=nom)
    axes[3].set(title="Réglages retenus et références par année")
    axes[3].legend(ncol=2, fontsize=9)
    for axe in axes:
        axe.set_ylabel("QLIKE (plus faible = meilleur)")
        axe.grid(alpha=0.25)
    figure.suptitle("Validation 2015–2019 · étoile = optimum · pointillés = GARCH")
    figure.savefig(SORTIE / "calibration.png", dpi=150)

    figure = Figure(figsize=(12, 7), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    for axe, noms, titre in zip(
        axes, (("persistance", "ewma", "garch"), ("ridge", "foret", "xgboost")),
        ("Références", "Modèles ML calibrés"), strict=True,
    ):
        axe.plot(predictions.index, 100 * predictions.vol_21j_ann, color="black",
                 linewidth=1.5, label="Réalisée")
        for nom in noms:
            axe.plot(predictions.index, 100 * np.sqrt(predictions[nom]),
                     linewidth=0.9, alpha=0.85, label=nom)
        axe.set(title=titre, ylabel="Volatilité annualisée (%)", yscale="log")
        axe.grid(alpha=0.25)
        axe.legend(ncol=4)
    figure.suptitle("Prévisions sur le test 2020–2025 · échelle logarithmique")
    figure.savefig(SORTIE / "previsions_test.png", dpi=150)


def main():
    a, cibles, rendements = charger()
    y = cibles[CIBLE]
    log_y = np.log(y)
    test = a.index[a.index >= DEBUT_TEST]
    entrainement = a.index[cibles.fin_cible < DEBUT_TEST]
    decoupages = []
    for annee in range(2015, 2020):
        debut = pd.Timestamp(annee, 1, 1)
        fin = pd.Timestamp(annee + 1, 1, 1)
        apprentissage = a.index[cibles.fin_cible < debut]
        validation = entrainement[(entrainement >= debut) & (entrainement < fin)]
        decoupages.append((str(annee), apprentissage, validation))
    decoupages.append(("test", entrainement, test))
    audit = pd.DataFrame([
        {"periode": periode, "n_train": len(train), "n_evaluation": len(evaluer),
         "derniere_fin_cible_train": cibles.loc[train, "fin_cible"].max(),
         "premier_signal_evaluation": evaluer.min(), "dernier_signal_evaluation": evaluer.max()}
        for periode, train, evaluer in decoupages
    ])
    print(f"{len(a)} cibles utilisables sur {len(ETUDE)} séances, {a.shape[1]} variables A.")
    print(audit.to_string(index=False), flush=True)

    modeles = {
        "ridge": (lambda p: make_pipeline(StandardScaler(), Ridge(**p)),
                  {"alpha": [0.1, 1., 10., 100., 300., 1000., 3000., 10000., 30000.]}),
        "foret": (lambda p: RandomForestRegressor(n_estimators=200, random_state=42, **p),
                  {"max_depth": [1, 2, 3, 6, 10], "min_samples_leaf": [5, 10, 30]}),
        "xgboost": (lambda p: XGBRegressor(random_state=42, n_jobs=1, **p),
                    {"max_depth": [1, 2, 3, 4], "learning_rate": [0.01, 0.03, 0.1],
                     "n_estimators": [25, 50, 100, 250]}),
    }
    predictions = cibles.loc[test].copy()
    references = {
        "ewma": SEANCES_PAR_AN * rendements.pow(2).ewm(alpha=0.06, adjust=False).mean(),
        "persistance": a[f"var_panier_{HORIZON}"],
    }
    for nom, serie in references.items():
        predictions[nom] = serie.loc[test]
    predictions["garch"], parametres_garch = garch(rendements, test, DEBUT_TEST)
    calibration = []
    retenus = {"persistance": {}, "ewma": {"lambda": 0.94}, "garch": parametres_garch}
    folds = decoupages[:-1]
    # Les références suivent les mêmes dates de validation que les modèles ML.
    for nom in retenus:
        morceaux = []
        for periode, _, validation in folds:
            params = retenus[nom]
            if nom == "garch":
                predit, params = garch(rendements, validation, pd.Timestamp(int(periode), 1, 1))
            else:
                predit = references[nom].loc[validation]
            morceaux.append(predit)
            calibration.append({"modele": nom, "parametres": str(params),
                                "periode": periode, **scores(y.loc[validation], predit)})
        predit = pd.concat(morceaux)
        calibration.append({"modele": nom, "parametres": "réestimé par pli" if nom == "garch" else str(params),
                            "periode": "2015-2019", **scores(y.loc[predit.index], predit)})
    for nom, (construire, grille) in modeles.items():
        candidats = []
        for params in ParameterGrid(grille):
            morceaux = []
            for periode, train, validation in folds:
                modele = construire(params).fit(a.loc[train], log_y.loc[train])
                predit = pd.Series(np.exp(modele.predict(a.loc[validation])), index=validation)
                morceaux.append(predit)
                calibration.append({"modele": nom, "parametres": str(params),
                                    "periode": periode, **params,
                                    **scores(y.loc[validation], predit)})
            predit = pd.concat(morceaux)
            bilan = scores(y.loc[predit.index], predit)
            calibration.append({"modele": nom, "parametres": str(params),
                                "periode": "2015-2019", **params, **bilan})
            candidats.append((bilan["qlike"], params))
        _, params = min(candidats, key=lambda candidat: candidat[0])
        retenus[nom] = params
        modele = construire(params).fit(a.loc[entrainement], log_y.loc[entrainement])
        predictions[nom] = np.exp(modele.predict(a.loc[test]))

    bilan = pd.DataFrame([
        {"modele": nom, "parametres": str(params), **scores(y.loc[test], predictions[nom])}
        for nom, params in retenus.items()
    ]).sort_values("qlike")
    SORTIE.mkdir(parents=True, exist_ok=True)
    audit.to_csv(SORTIE / "decoupages.csv", index=False)
    calibration = pd.DataFrame(calibration)
    calibration.to_csv(SORTIE / "calibration.csv", index=False)
    predictions.to_csv(SORTIE / "predictions_test.csv")
    bilan.to_csv(SORTIE / "scores_test.csv", index=False)
    tracer(calibration, retenus, predictions)
    print(bilan.to_string(index=False))
    print(f"Résultats enregistrés dans {SORTIE}")


if __name__ == "__main__":
    main()
