"""Tests unitaires du module d'évaluation, de backtest et d'interprétation SHAP."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from portefeuille import features  # noqa: E402
from src.evaluation_backtest import (  # noqa: E402
    calibrer_et_prevoir,
    colonnes_har,
    decoupages_purges,
    extraire_shap_et_importances,
    facteur_duan,
    scores_prevision,
    simuler_portefeuille,
    transformer_variables,
)


class TestBacktestEtEvaluation(unittest.TestCase):
    """Vérifie le calendrier sans fuite, les frais, la dérive et l'additivité SHAP."""

    def test_purge_et_calibration_sans_cibles_test(self):
        dates = pd.bdate_range("2014-01-01", "2020-03-31")
        fins = dates.to_series().shift(-22).dropna()
        decoupages = decoupages_purges(fins.index, fins)
        for _, train, evaluer in decoupages:
            self.assertLess(fins.loc[train].max(), evaluer.min())
        _, train, _ = decoupages[-1]
        self.assertEqual(len(fins.loc["2019-01-01":"2019-12-31"]) - (train.year == 2019).sum(), 22)
        x = pd.DataFrame({"signal": np.arange(len(fins), dtype=float)}, index=fins.index)
        y = pd.Series(0.01 + 0.001 * np.sin(x.signal / 20), index=x.index)
        y_modifie = y.copy()
        y_modifie.loc[fins >= pd.Timestamp("2020-01-01")] *= 100
        grilles = {"ridge": (lambda p: make_pipeline(StandardScaler(), Ridge(**p)), {"alpha": [1., 10.]})}
        with patch("src.evaluation_backtest.GRILLES_MODELES", grilles):
            modeles, avant, _, infos = calibrer_et_prevoir(x, y, decoupages)
            _, apres, _, infos_modifiees = calibrer_et_prevoir(x, y_modifie, decoupages)
        pd.testing.assert_frame_equal(avant, apres)
        self.assertEqual(infos, infos_modifiees)
        np.testing.assert_allclose(modeles["ridge"].named_steps["standardscaler"].mean_, x.loc[train].mean())

    def test_calendrier_execution_et_absence_de_fuite(self):
        """Un saut de prix à l'achat (s+1) est exclu ; modifier le futur ne change pas le passé."""
        dates = pd.bdate_range("2022-01-03", periods=10)
        marche = pd.DataFrame({
            "spy_return": [0.0, 0.50, 0.01, -0.02, 0.015, 0.0, 0.01, -0.01, 0.005, 0.01],
            "ief_return": [0.0, -0.30, 0.005, 0.01, -0.005, 0.002, 0.0, 0.004, -0.002, 0.003],
            "cash_tbill_rendement_jour": np.full(10, 0.0001),
        }, index=dates)
        vol = pd.Series(0.16, index=dates)  # exposition cible a = 0.50 -> 0.30 SPY, 0.20 IEF

        traj_avant = simuler_portefeuille(vol, marche, pas_reallocation=1, frais_pb=0.0)
        # Le premier rendement encaissé correspond à dates[2] (s=dates[0], achat=dates[1]).
        self.assertEqual(traj_avant.index[0], dates[2])
        self.assertEqual(traj_avant.signal_date.iloc[0], dates[0])
        self.assertEqual(traj_avant.execution_date.iloc[0], dates[1])
        self.assertAlmostEqual(traj_avant.rendement_brut.iloc[0], 0.30 * 0.01 + 0.20 * 0.005 + 0.50 * 0.0001)

        # Modifier rendements et prévisions à partir de dates[6] ne doit rien changer jusqu'à dates[5].
        marche_mod = marche.copy()
        marche_mod.iloc[6:, :] *= -4.0
        vol_mod = vol.copy()
        vol_mod.iloc[4:] = 0.04
        traj_apres = simuler_portefeuille(vol_mod, marche_mod, pas_reallocation=1, frais_pb=5.0)
        traj_avant_5pb = simuler_portefeuille(vol, marche, pas_reallocation=1, frais_pb=5.0)
        pd.testing.assert_frame_equal(traj_avant_5pb.loc[:dates[5]], traj_apres.loc[:dates[5]])

    def test_plafonnement_sans_emprunt_et_derive_identique_a_la_cible(self):
        """Plafonnement à 100 % et reproduction exacte de la variance cible à 21 séances."""
        dates = pd.bdate_range("2022-01-03", periods=25)
        rng = np.random.default_rng(7)
        r_spy = rng.normal(0.0004, 0.012, size=len(dates))
        r_ief = rng.normal(0.0001, 0.005, size=len(dates))
        p_spy = 100.0 * np.cumprod(1.0 + r_spy)
        p_ief = 100.0 * np.cumprod(1.0 + r_ief)

        prix = pd.DataFrame({
            "spy_adj": p_spy, "ief_adj": p_ief,
            "spy_return": pd.Series(p_spy, index=dates).pct_change(),
            "ief_return": pd.Series(p_ief, index=dates).pct_change(),
        }, index=dates)
        cible = features.cible_future(prix)

        marche = pd.DataFrame({
            "spy_return": prix["spy_return"].fillna(0.0),
            "ief_return": prix["ief_return"].fillna(0.0),
            "cash_tbill_rendement_jour": np.zeros(len(dates)),
        }, index=dates)
        # σ̂ = 0.04 (< 0.08) -> a = 1.0 (plafonné sans emprunt) ; réallocation tous les 21 jours, 0 pb.
        vol = pd.Series(0.04, index=dates)
        traj = simuler_portefeuille(vol, marche, pas_reallocation=21, frais_pb=0.0)
        self.assertTrue((traj["exposition"] <= 1.0 + 1e-12).all())
        self.assertAlmostEqual(traj["exposition"].iloc[0], 1.0)

        var_sim = 252.0 / 21.0 * np.sum(traj["rendement_net"].iloc[:21].to_numpy() ** 2)
        self.assertAlmostEqual(var_sim, cible["variance_21j_ann"].iloc[0], places=12)

    def test_frais_et_maintien_de_position_sur_signal_manquant(self):
        """Frais de 5 pb exacts et aucun échange lorsque le signal du jour est NaN."""
        dates = pd.bdate_range("2022-01-03", periods=6)
        marche = pd.DataFrame({
            "spy_return": [0.0, 0.0, 0.02, 0.01, -0.01, 0.005],
            "ief_return": [0.0, 0.0, -0.01, 0.005, 0.005, 0.002],
            "cash_tbill_rendement_jour": np.zeros(6),
        }, index=dates)
        vol = pd.Series([0.16, np.nan, 0.08, 0.08, 0.08, 0.08], index=dates)
        traj = simuler_portefeuille(vol, marche, pas_reallocation=1, frais_pb=5.0)

        # Jour 0 : passage de 0 % à 50 % investi (echange = 0.50, cout = 5e-4 * 0.50 = 0.00025).
        self.assertAlmostEqual(traj["echange_etf"].iloc[0], 0.50)
        self.assertAlmostEqual(traj["cout"].iloc[0], 5.0 * 1e-4 * 0.50)
        # Jour 1 : signal NaN en dates[1] -> maintien des poids dérivés, zéro échange et zéro frais.
        self.assertEqual(traj["echange_etf"].iloc[1], 0.0)
        self.assertEqual(traj["cout"].iloc[1], 0.0)

    def test_additivite_treeshap_et_scores(self):
        """Scores parfaits à l'identité et additivité exacte de TreeSHAP sur XGBoost."""
        rng = np.random.default_rng(12)
        X = pd.DataFrame(rng.normal(size=(80, 4)), columns=["f1", "f2", "f3", "f4"])
        y_log = 0.5 * X["f1"] - 0.3 * X["f2"] + rng.normal(scale=0.05, size=80)
        y = np.exp(y_log)

        sc = scores_prevision(y, y)
        self.assertEqual(sc["mae_vol_points"], 0.0)
        self.assertEqual(sc["rmse_vol_points"], 0.0)
        self.assertEqual(sc["qlike"], 0.0)
        self.assertEqual(sc["r2_vol"], 1.0)

        modeles = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y_log),
            "foret": RandomForestRegressor(n_estimators=20, max_depth=3, random_state=42).fit(X, y_log),
            "xgboost": xgb.XGBRegressor(n_estimators=15, max_depth=2, random_state=42, n_jobs=1).fit(X, y_log),
        }
        familles = {c: "A" for c in X.columns}
        resume, shap_df = extraire_shap_et_importances(modeles, X.iloc[:20], familles)
        self.assertAlmostEqual(resume["part_shap_xgb_pct"].sum(), 100.0, places=5)
        self.assertEqual(shap_df.shape, (20, 4))


class TestSpecificationDesModeles(unittest.TestCase):
    """Variables en log-variance, correction de Duan et colonnes du HAR."""

    def test_variables_en_log_variance(self):
        """Variances → ln(v) ; volatilités en % → ln((σ/100)²) ; le reste inchangé."""
        X = pd.DataFrame({"var_panier_5": [0.04, 0.0], "semivar_baisse_21": [0.01, 0.02],
                          "iv_30j_100spot_pct": [20., 10.], "vix": [25., 12.], "vl_30j_95spot_pct": [30., 15.],
                          "rend_panier_21": [-0.05, 0.02], "skew": [130., 120.], "pente_60j_30j_points": [-1., 0.5]})
        T = transformer_variables(X)
        self.assertAlmostEqual(T.var_panier_5.iloc[0], np.log(0.04))
        self.assertAlmostEqual(T.var_panier_5.iloc[1], np.log(1e-8))        # plancher : jamais −∞
        self.assertAlmostEqual(T.iv_30j_100spot_pct.iloc[0], np.log(0.2 ** 2))
        self.assertAlmostEqual(T.vix.iloc[1], np.log(0.12 ** 2))
        self.assertAlmostEqual(T.vl_30j_95spot_pct.iloc[0], np.log(0.3 ** 2))
        for col in ("rend_panier_21", "skew", "pente_60j_30j_points"):
            pd.testing.assert_series_equal(T[col], X[col])
        self.assertTrue(np.isfinite(T.to_numpy()).all())

    def test_facteur_de_duan(self):
        """Résidus log-normaux de variance s² : facteur ≈ exp(s²/2) ; corrigée, la moyenne est juste."""
        rng = np.random.default_rng(3)
        residus = rng.normal(0., 0.5, size=200_000)
        f = facteur_duan(residus, np.zeros_like(residus))
        self.assertAlmostEqual(f, np.exp(0.5 ** 2 / 2), places=2)
        # Sans correction, la prévision exp(0) = 1 est la médiane ; corrigée, elle vaut la moyenne de y.
        self.assertAlmostEqual(f * np.exp(0.0), np.mean(np.exp(residus)), places=12)

    def test_colonnes_du_har(self):
        """HAR : les trois variances du panier, puis les variables d'options présentes, dans l'ordre."""
        colonnes = ["corr_spy_ief_21", "var_panier_63", "skew_30j_points", "var_panier_5", "var_panier_21",
                    "iv_30j_100spot_pct", "vl_30j_100spot_pct", "iv_60j_95spot_pct"]
        self.assertEqual(colonnes_har(colonnes), ["var_panier_5", "var_panier_21", "var_panier_63",
                                                  "iv_30j_100spot_pct", "skew_30j_points", "vl_30j_100spot_pct"])
        self.assertEqual(colonnes_har(["var_panier_5", "var_panier_21", "var_panier_63", "vix", "vix3m"]),
                         ["var_panier_5", "var_panier_21", "var_panier_63", "vix"])


if __name__ == "__main__":
    unittest.main()
