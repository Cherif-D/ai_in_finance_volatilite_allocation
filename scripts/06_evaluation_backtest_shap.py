"""Étapes 6 et 7 : évaluation multi-ensembles (A, Cboe, B, C), backtest 60/40 + cash et SHAP.

Modèles : HAR, Ridge, forêt aléatoire et XGBoost, sur variables en log-variance et prévisions
corrigées par le facteur de Duan (voir ``src/evaluation_backtest.py``), plus les références
persistance, EWMA et GARCH(1,1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portefeuille.config import (  # noqa: E402
    DIFFUSION_VIX9D_VIX6M, ETUDE, HORIZON, POIDS_IEF, POIDS_SPY, PREPARE, SEANCES, SEANCES_PAR_AN,
)
from portefeuille.utilitaires import ecrire_csv  # noqa: E402
from src.evaluation_backtest import (  # noqa: E402
    calibrer_et_prevoir,
    decoupages_purges,
    estimer_garch,
    extraire_shap_et_importances,
    metriques_portefeuille,
    scores_prevision,
    simuler_portefeuille,
    transformer_variables,
    verifier_cibles,
)

DEBUT_TEST = pd.Timestamp("2020-01-01")
CIBLE = "variance_21j_ann"
SORTIE = PREPARE.parent / "modeles" / "evaluation_complete"
COLS_CBOE_5 = ["vix9d", "vix", "vix3m", "vix6m", "skew"]
COLS_VIX_2 = ["vix", "vix3m"]


def charger_donnees():
    """Charge les CSV préparés (dont B et C privés) et vérifie l'alignement NYSE."""
    a = pd.read_csv(PREPARE / "variables_A.csv", index_col="date", parse_dates=True)
    b = pd.read_csv(PREPARE / "variables_B.csv", index_col="date", parse_dates=True)
    c = pd.read_csv(PREPARE / "variables_C.csv", index_col="date", parse_dates=True)
    quotidien = pd.read_csv(PREPARE / "donnees_quotidiennes.csv", index_col="date", parse_dates=True)
    cibles = pd.read_csv(PREPARE / "cibles_futures.csv", index_col="date",
                         parse_dates=["date", "execution", "fin_cible"])
    prix = pd.read_csv(PREPARE / "prix_etf_et_spx.csv", index_col="date", parse_dates=True)

    for df in (a, b, c, quotidien, cibles):
        if not df.index.equals(ETUDE):
            raise ValueError("Les fichiers préparés ne correspondent pas au calendrier ETUDE.")
    if not prix.index.equals(SEANCES):
        raise ValueError("prix_etf_et_spx.csv ne correspond pas au calendrier SEANCES.")
    if (a.shape[1], b.shape[1], c.shape[1]) != (13, 8, 8):
        raise ValueError("Nombre de variables inattendu pour A, B ou C.")
    verifier_cibles(cibles, SEANCES)

    rendements = (POIDS_SPY * prix.spy_return + POIDS_IEF * prix.ief_return).iloc[1:]
    if not np.isfinite(rendements).all():
        raise ValueError("Rendements manquants ou non finis après l'amorçage.")
    return a, b, c, quotidien, cibles, rendements


def evaluer_references(a, rendements, y, decoupages):
    """Évalue persistance, EWMA et GARCH(1,1) sur exactement les mêmes dates de validation et test."""
    folds = decoupages[:-1]
    _, _, test = decoupages[-1]
    ewma_serie = SEANCES_PAR_AN * rendements.pow(2).ewm(alpha=0.06, adjust=False).mean()
    pers_serie = a[f"var_panier_{HORIZON}"]

    lignes = []
    preds_test = pd.DataFrame(index=test)
    params_garch = {}

    for nom in ("persistance", "ewma", "garch"):
        morceaux = []
        for periode, _, val in folds:
            if nom == "garch":
                pred_val, _ = estimer_garch(rendements, val, pd.Timestamp(int(periode), 1, 1))
            elif nom == "ewma":
                pred_val = ewma_serie.loc[val]
            else:
                pred_val = pers_serie.loc[val]
            morceaux.append(pred_val)
        cv_qlike = scores_prevision(y.loc[pd.concat(morceaux).index], pd.concat(morceaux))["qlike"]

        if nom == "garch":
            pred_test, params_garch = estimer_garch(rendements, test, DEBUT_TEST)
            param_txt = f"alpha={params_garch['alpha']:.3f}, beta={params_garch['beta']:.3f}"
        elif nom == "ewma":
            pred_test = ewma_serie.loc[test]
            param_txt = "lambda=0.94"
        else:
            pred_test = pers_serie.loc[test]
            param_txt = "fenetre=21"

        preds_test[nom] = pred_test
        lignes.append({
            "ensemble": "reference",
            "modele": nom,
            "parametres": param_txt,
            "cv_qlike": cv_qlike,
            **scores_prevision(y.loc[test], pred_test),
        })
    return lignes, preds_test, ewma_serie, pers_serie


def scores_par_sous_periodes(y_test, preds_par_nom):
    """Calcule les scores sur 2020-2025, 2020 (Covid), 2022 (choc de taux) et hors crises."""
    masques = {
        "2020-2025": np.ones(len(y_test), dtype=bool),
        "Crise_Covid_2020": y_test.index.year == 2020,
        "Choc_taux_2022": y_test.index.year == 2022,
        "Hors_crises": ~y_test.index.year.isin([2020, 2022]),
    }
    lignes = []
    for periode, m in masques.items():
        y_sub = y_test.loc[m]
        for etiquette, pred in preds_par_nom.items():
            lignes.append({
                "periode": periode,
                "n_obs": int(m.sum()),
                "strategie": etiquette,
                **scores_prevision(y_sub, pred.loc[m]),
            })
    return pd.DataFrame(lignes)


def tracer_figures(scores_df, trajectoires_bt, shap_abc):
    """Enregistre les trois figures synthétiques (scores, backtest, SHAP) dans SORTIE."""
    # 1. Comparaison des scores QLIKE et MAE
    fig = Figure(figsize=(11.5, 4.8), layout="constrained")
    axes = fig.subplots(1, 2)
    ensembles = ["A", "A_vix", "A_B", "A_B_C"]
    etiquettes_ens = ["A (Passé)", "A + VIX/3M", "A + B (IV BBG)", "A + B + C (Dupire)"]
    modeles = ["har", "ridge", "foret", "xgboost"]
    couleurs = {"har": "#6C3483", "ridge": "#16324A", "foret": "#087F83", "xgboost": "#C9731C"}
    x = np.arange(len(ensembles))
    largeur = 0.2

    garch_row = scores_df[(scores_df.ensemble == "reference") & (scores_df.modele == "garch")].iloc[0]
    pers_row = scores_df[(scores_df.ensemble == "reference") & (scores_df.modele == "persistance")].iloc[0]

    for axe, metrique, titre, ref_g, ref_p in (
        (axes[0], "qlike", "QLIKE hors échantillon (2020–2025)", garch_row.qlike, pers_row.qlike),
        (axes[1], "mae_vol_points", "MAE volatilité (points de %, 2020–2025)",
         garch_row.mae_vol_points, pers_row.mae_vol_points),
    ):
        noms_mod = {"har": "HAR", "ridge": "Ridge", "foret": "Forêt", "xgboost": "XGBoost"}
        for i, mod in enumerate(modeles):
            vals = [
                scores_df.loc[(scores_df.ensemble == e) & (scores_df.modele == mod), metrique].iloc[0]
                for e in ensembles
            ]
            axe.bar(x + (i - 1.5) * largeur, vals, width=largeur, label=noms_mod[mod], color=couleurs[mod])
        axe.axhline(ref_g, color="#2E7D4F", linestyle="--", linewidth=1.4, label="GARCH(1,1)")
        axe.axhline(ref_p, color="#5F7381", linestyle=":", linewidth=1.3, label="Persistance")
        axe.set_xticks(x, etiquettes_ens, rotation=12)
        axe.set_title(titre)
        axe.grid(axis="y", alpha=0.25)
        axe.legend(fontsize=8.5)
    fig.savefig(SORTIE / "scores_ensembles.png", dpi=150)

    # 2. Backtest portefeuille : richesse, drawdowns et exposition
    fig = Figure(figsize=(11.5, 8.0), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    styles = {
        "panier_60_40": ("60/40 passif (100 %)", "#22313F", "-", 1.5),
        "garch": ("GARCH(1,1)", "#2E7D4F", "--", 1.3),
        "A__har": ("A · HAR", "#B23A48", "-.", 1.2),
        "A_B__har": ("A + B · HAR", "#6C3483", "-", 1.6),
        "A_B_C__har": ("A + B + C · HAR", "#C9731C", ":", 1.4),
    }
    for cle, (label, col, ls, lw) in styles.items():
        if cle not in trajectoires_bt:
            continue
        tr = trajectoires_bt[cle]
        axes[0].plot(tr.index, tr.richesse, label=label, color=col, linestyle=ls, linewidth=lw)
        dd = 100.0 * (tr.richesse / np.maximum(1.0, tr.richesse.cummax()) - 1.0)
        axes[1].plot(tr.index, dd, label=label, color=col, linestyle=ls, linewidth=lw)
        if cle != "panier_60_40":
            axes[2].plot(tr.index, 100.0 * tr.exposition, label=label, color=col, linestyle=ls, linewidth=1.0, alpha=0.85)

    axes[0].set(title="Richesse cumulée (base 1, net de 5 pb de frais, réallocation quotidienne)", ylabel="Richesse")
    axes[1].set(title="Drawdown (%)", ylabel="Drawdown (%)")
    axes[2].set(title="Exposition au panier 60/40 (%)", ylabel="Exposition (%)")
    for axe in axes:
        axe.grid(alpha=0.25)
        axe.legend(ncol=3, fontsize=8.5)
    fig.savefig(SORTIE / "backtest_portefeuille.png", dpi=150)

    # 3. Top 12 SHAP (XGBoost) & Ridge sur A+B+C
    from matplotlib.patches import Patch

    fig = Figure(figsize=(11.5, 5.2), layout="constrained")
    axes = fig.subplots(1, 2)
    couleurs_fam = {"A": "#16324A", "B": "#087F83", "C": "#C9731C"}
    legendes_fam = [
        Patch(facecolor=couleurs_fam["A"], label="A : Historique"),
        Patch(facecolor=couleurs_fam["B"], label="B : Implicite BBG"),
        Patch(facecolor=couleurs_fam["C"], label="C : Locale Dupire"),
    ]
    top_xgb = shap_abc.head(12).iloc[::-1]
    axes[0].barh(top_xgb.variable, top_xgb.shap_abs_moy_xgb,
                 color=[couleurs_fam[f] for f in top_xgb.famille])
    axes[0].set(title="XGBoost · Top 12 TreeSHAP (|SHAP| moyen)", xlabel="|SHAP| sur log(variance)")
    axes[0].legend(handles=legendes_fam, loc="lower right", frameon=True, fontsize=8.5)
    axes[0].grid(axis="x", alpha=0.25)

    top_ridge = shap_abc.assign(abs_r=shap_abc.coef_std_ridge.abs()).sort_values("abs_r", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_ridge.variable, top_ridge.coef_std_ridge,
                 color=[couleurs_fam[f] for f in top_ridge.famille])
    axes[1].axvline(0.0, color="#22313F", linewidth=0.9)
    axes[1].set(title="Ridge · Top 12 coefficients standardisés", xlabel="Coefficient standardisé")
    axes[1].grid(axis="x", alpha=0.25)
    fig.savefig(SORTIE / "shap_importances.png", dpi=150)


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    a, b, c, quotidien, cibles, rendements = charger_donnees()
    y = cibles[CIBLE]

    # 1. Comparaison principale 2012–2025 (dates communes strictes)
    ensembles_2012 = {
        "A": a,
        "A_vix": a.join(quotidien[COLS_VIX_2]),
        "A_B": a.join(b),
        "A_B_C": a.join(b).join(c),
    }
    valide_2012 = (
        np.isfinite(ensembles_2012["A_B_C"]).all(axis=1)
        & np.isfinite(quotidien[COLS_VIX_2]).all(axis=1) & cibles.fin_cible.notna()
    )
    dates_2012 = a.index[valide_2012]
    decoupages_2012 = decoupages_purges(dates_2012, cibles.fin_cible, DEBUT_TEST)
    _, train_2012, test_2012 = decoupages_2012[-1]
    print(f"Comparaison 2012–2025 : {len(dates_2012)} séances communes | "
          f"train purgé = {len(train_2012)} | test = {len(test_2012)}")

    lignes_scores, preds_ref_test, ewma_serie, pers_serie = evaluer_references(
        a, rendements, y, decoupages_2012
    )
    preds_sous_periodes = {nom: preds_ref_test[nom] for nom in ("persistance", "ewma", "garch")}
    lignes_smearing = []
    modeles_par_ensemble = {}
    essais = []

    dates_bt_signals = a.index[a.index >= DEBUT_TEST]
    vols_bt = {
        "persistance": np.sqrt(pers_serie.loc[dates_bt_signals]),
        "ewma": np.sqrt(ewma_serie.loc[dates_bt_signals]),
        "garch": np.sqrt(estimer_garch(rendements, dates_bt_signals, DEBUT_TEST)[0]),
    }

    for nom_ens, X_ens in ensembles_2012.items():
        X_valide = X_ens.loc[dates_2012]
        X_bt = X_ens.loc[dates_bt_signals]
        mods, preds_t, preds_bt, infos = calibrer_et_prevoir(X_valide, y.loc[dates_2012], decoupages_2012, X_bt)
        modeles_par_ensemble[nom_ens] = mods

        for nom_mod, info in infos.items():
            essais.extend({"comparaison": "2012-2025", "ensemble": nom_ens,
                           "modele": nom_mod, **essai} for essai in info["essais"])
            pred = preds_t[nom_mod]
            sc = scores_prevision(y.loc[test_2012], pred)
            lignes_scores.append({
                "ensemble": nom_ens,
                "modele": nom_mod,
                "parametres": str(info["parametres"]),
                "cv_qlike": info["cv_qlike"],
                **sc,
            })
            cle = f"{nom_ens}__{nom_mod}"
            preds_sous_periodes[cle] = pred
            vols_bt[cle] = np.sqrt(preds_bt[nom_mod])

            # Diagnostic : la même prévision sans la correction de Duan (exp seul).
            sc_brut = scores_prevision(y.loc[test_2012], pred / info["facteur_duan_train"])
            lignes_smearing.append({
                "ensemble": nom_ens,
                "modele": nom_mod,
                "facteur_duan_train": info["facteur_duan_train"],
                "qlike_exp_seul": sc_brut["qlike"],
                "qlike_duan": sc["qlike"],
                "gain_qlike": sc_brut["qlike"] - sc["qlike"],
                "mae_exp_seul": sc_brut["mae_vol_points"],
                "mae_duan": sc["mae_vol_points"],
            })

    scores_2012_df = pd.DataFrame(lignes_scores).sort_values("qlike").reset_index(drop=True)
    sous_periodes_df = scores_par_sous_periodes(y.loc[test_2012], preds_sous_periodes)
    smearing_df = pd.DataFrame(lignes_smearing)

    ecrire_csv(scores_2012_df, SORTIE / "scores_2012_2025.csv", index_label=None)
    ecrire_csv(sous_periodes_df, SORTIE / "scores_sous_periodes.csv", index_label=None)
    ecrire_csv(smearing_df, SORTIE / "diagnostic_smearing.csv", index_label=None)
    ecrire_csv(cibles.loc[test_2012].join(pd.DataFrame(preds_sous_periodes)),
               SORTIE / "predictions_test_2012_2025.csv", index_label="date")

    # 2. Contrôle dédié 2013–2025 (5 indices Cboe temps réel)
    valide_2013 = (
        valide_2012 & (quotidien.index >= DIFFUSION_VIX9D_VIX6M)
        & np.isfinite(quotidien[COLS_CBOE_5]).all(axis=1)
    )
    dates_2013 = a.index[valide_2013]
    decoupages_2013 = decoupages_purges(dates_2013, cibles.fin_cible, DEBUT_TEST)
    _, train_2013, test_2013 = decoupages_2013[-1]
    print(f"Contrôle 2013–2025 (5 Cboe temps réel) : {len(dates_2013)} séances | "
          f"train purgé = {len(train_2013)} | test = {len(test_2013)}")

    ensembles_2013 = {
        "A": a,
        "A_cboe5": a.join(quotidien[COLS_CBOE_5]),
        "A_B": a.join(b),
        "A_B_C": a.join(b).join(c),
    }
    lignes_2013, _, _, _ = evaluer_references(a, rendements, y, decoupages_2013)
    for nom_ens, X_ens in ensembles_2013.items():
        _, preds_t, _, infos = calibrer_et_prevoir(X_ens.loc[dates_2013], y.loc[dates_2013], decoupages_2013)
        for nom_mod, info in infos.items():
            essais.extend({"comparaison": "2013-2025", "ensemble": nom_ens,
                           "modele": nom_mod, **essai} for essai in info["essais"])
            lignes_2013.append({
                "ensemble": nom_ens,
                "modele": nom_mod,
                "parametres": str(info["parametres"]),
                "cv_qlike": info["cv_qlike"],
                **scores_prevision(y.loc[test_2013], preds_t[nom_mod]),
            })
    scores_2013_df = pd.DataFrame(lignes_2013).sort_values("qlike").reset_index(drop=True)
    ecrire_csv(scores_2013_df, SORTIE / "scores_controle_2013_2025.csv", index_label=None)
    ecrire_csv(pd.DataFrame(essais), SORTIE / "calibration.csv", index_label=None)
    audit = [
        {"comparaison": comparaison, "periode": periode, "n_train": len(train),
         "n_evaluation": len(evaluation), "dernier_signal_train": train.max(),
         "derniere_fin_cible_train": cibles.loc[train, "fin_cible"].max(),
         "premier_signal_evaluation": evaluation.min(), "dernier_signal_evaluation": evaluation.max()}
        for comparaison, decoupages in (("2012-2025", decoupages_2012), ("2013-2025", decoupages_2013))
        for periode, train, evaluation in decoupages
    ]
    ecrire_csv(pd.DataFrame(audit), SORTIE / "decoupages.csv", index_label=None)
    ecrire_csv(pd.DataFrame([
        {"comparaison": comparaison, "ensemble": nom, "variable": col}
        for comparaison, ensembles in (("2012-2025", ensembles_2012), ("2013-2025", ensembles_2013))
        for nom, variables in ensembles.items() for col in variables.columns
    ]), SORTIE / "variables.csv", index_label=None)

    # 3. Backtest du portefeuille 60/40 + Cash (2020–2025)
    marche_bt = quotidien.loc["2020-01-02":, ["spy_return", "ief_return", "cash_tbill_rendement_jour"]]
    strategies = {"panier_60_40": None, **vols_bt}

    lignes_bt_1j, lignes_bt_21j = [], []
    trajectoires_1j = {}
    for nom_strat, vol_s in strategies.items():
        tr_1j = simuler_portefeuille(vol_s, marche_bt, pas_reallocation=1, frais_pb=5.0)
        trajectoires_1j[nom_strat] = tr_1j
        lignes_bt_1j.append({"strategie": nom_strat, **metriques_portefeuille(tr_1j)})

        tr_21j = simuler_portefeuille(vol_s, marche_bt, pas_reallocation=HORIZON, frais_pb=5.0)
        lignes_bt_21j.append({"strategie": nom_strat, **metriques_portefeuille(tr_21j)})

    bt_1j_df = pd.DataFrame(lignes_bt_1j).sort_values("sharpe", ascending=False).reset_index(drop=True)
    bt_21j_df = pd.DataFrame(lignes_bt_21j).sort_values("sharpe", ascending=False).reset_index(drop=True)
    ecrire_csv(bt_1j_df, SORTIE / "backtest_quotidien_5pb.csv", index_label=None)
    ecrire_csv(bt_21j_df, SORTIE / "backtest_21j_5pb.csv", index_label=None)

    strats_sens = [
        "panier_60_40", "garch", "ewma", "persistance",
        "A__har", "A__ridge", "A__xgboost", "A_vix__har", "A_vix__ridge", "A_vix__xgboost",
        "A_B__har", "A_B__ridge", "A_B__foret", "A_B__xgboost",
        "A_B_C__har", "A_B_C__ridge", "A_B_C__foret", "A_B_C__xgboost",
    ]
    lignes_sens = []
    for pas, lib_pas in ((1, "quotidien"), (HORIZON, "21_seances")):
        for frais in (0.0, 5.0, 10.0, 20.0):
            for nom_strat in strats_sens:
                tr = simuler_portefeuille(strategies[nom_strat], marche_bt, pas_reallocation=pas, frais_pb=frais)
                lignes_sens.append({
                    "frequence": lib_pas,
                    "frais_pb": frais,
                    "strategie": nom_strat,
                    **metriques_portefeuille(tr),
                })
    sensibilite_df = pd.DataFrame(lignes_sens)
    ecrire_csv(sensibilite_df, SORTIE / "sensibilite_frais.csv", index_label=None)

    # 4. Interprétation : SHAP (XGBoost), Ridge et Forêt aléatoire
    familles = {
        **{col: "A" for col in a.columns},
        **{col: "B" for col in b.columns},
        **{col: "C" for col in c.columns},
    }
    resume_ab, _ = extraire_shap_et_importances(
        modeles_par_ensemble["A_B"], transformer_variables(ensembles_2012["A_B"].loc[test_2012]), familles
    )
    resume_abc, shap_abc_df = extraire_shap_et_importances(
        modeles_par_ensemble["A_B_C"], transformer_variables(ensembles_2012["A_B_C"].loc[test_2012]), familles
    )
    ecrire_csv(resume_ab, SORTIE / "importances_shap_AB.csv", index_label=None)
    ecrire_csv(resume_abc, SORTIE / "importances_shap_ABC.csv", index_label=None)

    parts_fam = []
    for periode, m in (
        ("2020-2025", np.ones(len(shap_abc_df), dtype=bool)),
        ("2020_Covid", shap_abc_df.index.year == 2020),
        ("2022_Taux", shap_abc_df.index.year == 2022),
    ):
        abs_moy = shap_abc_df.loc[m].abs().mean(axis=0)
        tot = abs_moy.sum()
        for fam in ("A", "B", "C"):
            cols_f = [col for col in shap_abc_df.columns if familles[col] == fam]
            parts_fam.append({
                "periode": periode,
                "famille": fam,
                "part_shap_pct": float(100.0 * abs_moy[cols_f].sum() / tot),
            })
    parts_fam_df = pd.DataFrame(parts_fam)
    ecrire_csv(parts_fam_df, SORTIE / "parts_familles_shap.csv", index_label=None)

    tracer_figures(scores_2012_df, trajectoires_1j, resume_abc)

    # 5. Synthèse console
    print(f"\n1. Scores de prévision 2012–2025 (test 2020–2025, {len(test_2012)} séances communes)")
    print(scores_2012_df.round(4).to_string(index=False))

    print(f"\n2. Contrôle 2013–2025 (5 indices Cboe temps réel, {len(test_2013)} séances de test)")
    print(scores_2013_df.round(4).to_string(index=False))

    print("\n3. Scores par sous-période (QLIKE et MAE en points de volatilité)")
    sel_sp = sous_periodes_df[sous_periodes_df.strategie.isin(
        ["garch", "persistance", "A__har", "A_vix__har", "A_B__har", "A_B_C__har",
         "A__ridge", "A_B__ridge", "A_B_C__ridge", "A_B__xgboost", "A_B_C__xgboost"]
    )]
    print(sel_sp.pivot(index="strategie", columns="periode", values=["qlike", "mae_vol_points"]).round(3).to_string())

    print("\n4. Effet de la correction de Duan (appliquée à toutes les prévisions, comparée à exp seul)")
    print(smearing_df.round(4).to_string(index=False))

    print("\n5. Backtest quotidien (2020–2025, 5 pb de frais)")
    print(bt_1j_df.round(3).to_string(index=False))

    print("\n6. Backtest toutes les 21 séances (2020–2025, 5 pb de frais)")
    print(bt_21j_df.round(3).to_string(index=False))

    print("\n7. Top 12 des variables sur A + B + C (TreeSHAP, Ridge, Forêt)")
    print(resume_abc.head(12).round(4).to_string(index=False))

    print("\n8. Part des familles dans |TreeSHAP| sur A + B + C (%)")
    print(parts_fam_df.pivot(index="famille", columns="periode", values="part_shap_pct").round(2).to_string())
    print(f"\nSorties enregistrées dans {SORTIE}")


if __name__ == "__main__":
    main()
