"""Calibre et évalue les prévisions de risque sur les variables historiques A."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portefeuille.config import (  # noqa: E402
    ETUDE, HORIZON, POIDS_IEF, POIDS_SPY, PREPARE, SEANCES, SEANCES_PAR_AN,
)

from src.evaluation_backtest import (  # noqa: E402
    calibrer_et_prevoir, decoupages_purges, estimer_garch, scores_prevision, verifier_cibles,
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
    verifier_cibles(cibles, SEANCES)
    disponible = cibles.fin_cible.notna()
    rendements = (POIDS_SPY * prix.spy_return + POIDS_IEF * prix.ief_return).iloc[1:]
    if not np.isfinite(rendements).all():
        raise ValueError("Rendements manquants ou non finis après l'amorçage.")
    return a.loc[disponible], cibles.loc[disponible], rendements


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
        axes, (("persistance", "ewma", "garch"), ("har", "ridge", "foret", "xgboost")),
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
    decoupages = decoupages_purges(a.index, cibles.fin_cible, DEBUT_TEST)
    _, _, test = decoupages[-1]
    audit = pd.DataFrame([
        {"periode": periode, "n_train": len(train), "n_evaluation": len(evaluer),
         "derniere_fin_cible_train": cibles.loc[train, "fin_cible"].max(),
         "premier_signal_evaluation": evaluer.min(), "dernier_signal_evaluation": evaluer.max()}
        for periode, train, evaluer in decoupages
    ])
    print(f"{len(a)} cibles utilisables sur {len(ETUDE)} séances, {a.shape[1]} variables A.")
    print(audit.to_string(index=False), flush=True)

    predictions = cibles.loc[test].copy()
    references = {
        "ewma": SEANCES_PAR_AN * rendements.pow(2).ewm(alpha=0.06, adjust=False).mean(),
        "persistance": a[f"var_panier_{HORIZON}"],
    }
    for nom, serie in references.items():
        predictions[nom] = serie.loc[test]
    predictions["garch"], parametres_garch = estimer_garch(rendements, test, DEBUT_TEST)
    calibration = []
    retenus = {"persistance": {}, "ewma": {"lambda": 0.94}, "garch": parametres_garch}
    folds = decoupages[:-1]
    # Les références suivent les mêmes dates de validation que les modèles ML.
    for nom in retenus:
        morceaux = []
        for periode, _, validation in folds:
            params = retenus[nom]
            if nom == "garch":
                predit, params = estimer_garch(rendements, validation, pd.Timestamp(int(periode), 1, 1))
            else:
                predit = references[nom].loc[validation]
            morceaux.append(predit)
            calibration.append({"modele": nom, "parametres": str(params),
                                "periode": periode, **scores_prevision(y.loc[validation], predit)})
        predit = pd.concat(morceaux)
        calibration.append({"modele": nom, "parametres": "réestimé par pli" if nom == "garch" else str(params),
                            "periode": "2015-2019", **scores_prevision(y.loc[predit.index], predit)})
    _, predictions_ml, _, infos = calibrer_et_prevoir(a, y, decoupages)
    predictions = predictions.join(predictions_ml)
    for nom, info in infos.items():
        retenus[nom] = info["parametres"]
        calibration.extend({"modele": nom, **essai} for essai in info["essais"])

    bilan = pd.DataFrame([
        {"modele": nom, "parametres": str(params), **scores_prevision(y.loc[test], predictions[nom])}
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
