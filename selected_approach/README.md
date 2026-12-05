# Approche retenue (étapes 5 à 7)

## Référence sur les variables historiques A

Depuis la racine du dépôt, après installation des dépendances de `requirements.txt` :

```powershell
.venv\Scripts\python.exe scripts/05_baseline.py
```

Le script lit les CSV préparés du dépôt. HAR, Ridge, forêt aléatoire et XGBoost
apprennent le logarithme de la variance annualisée du panier 60/40, à partir de
variables elles aussi en logarithme (variances → ln v ; volatilités en % → ln((σ/100)²)).
Leurs prévisions sont reconverties par exponentiation **puis corrigées par le facteur
de Duan**, estimé sur l'apprentissage de chaque pli : sans lui, exp(ŷ) donne la médiane
et sous-estime la variance. Les hyperparamètres sont choisis sur la QLIKE de ces
prévisions corrigées, pour toutes les validations 2015–2019. Chaque
année de validation utilise une fenêtre d'apprentissage croissante dont toutes
les cibles sont terminées avant le 1er janvier. Les cibles de validation doivent
aussi être terminées avant 2020. Les paramètres retenus sont réestimés sur
l'apprentissage purgé avant 2020, puis évalués sur les signaux 2020–2025 avec
cible observable.

Le HAR (Corsi, 2009) est une régression linéaire de la log-variance future sur les
log-variances du panier à 5, 21 et 63 séances. Les références sont la variance
historique sur 21 séances, l'EWMA avec λ = 0,94 et le GARCH(1,1) à moyenne nulle. Ce dernier est estimé sur les
rendements quotidiens du panier avant 2020 puis met son état à jour à chaque
clôture avec les rendements connus. Sa prévision moyenne couvre les rendements
des séances signal +2 à signal +22, conformément à la cible.

Les sorties locales se trouvent dans `data/modeles/baseline_A/` :

- `decoupages.csv` indique les effectifs et les bornes de la purge.
- `calibration.csv` donne les scores par combinaison et par période.
- `calibration.png` montre les profils de QLIKE selon les hyperparamètres et
  les scores par année. Le GARCH de référence est réestimé avant chaque pli.
- `scores_test.csv` donne les paramètres retenus et les scores hors échantillon.
- `predictions_test.csv` contient les prévisions en variance annualisée et les
  cibles observées. La MAE et la RMSE sont exprimées en points de volatilité,
  le R² est calculé sur la volatilité et la QLIKE sur la variance.
- `previsions_test.png` compare les prévisions à la volatilité réalisée
  sur une échelle logarithmique.

## Évaluation multi-ensembles, backtest et interprétation (étapes 6 et 7)

Cette suite prolonge `scripts/05_baseline.py` en comparant sur dates communes les ensembles **A** (historique), **A + VIX/VIX3M**, **A + B** (surface implicite Bloomberg), **A + B + C** (volatilité locale de Dupire), ainsi qu'un contrôle **2013–2025** incluant les 5 indices Cboe temps réel (`vix9d`, `vix`, `vix3m`, `vix6m`, `skew`).

Avant d'exécuter le script ou le notebook, placer les deux fichiers privés Bloomberg dans `data/prepare/` (`variables_B.csv` et `variables_C.csv`, ignorés par `.gitignore`). Depuis la racine du dépôt :

```powershell
.venv\Scripts\python.exe -m pip install notebook ipykernel
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe scripts/06_evaluation_backtest_shap.py
```

*(Sous macOS, XGBoost nécessite OpenMP : `brew install libomp`.)*

- `src/evaluation_backtest.py` : fonctions réutilisables (découpages purgés, métriques MAE/RMSE/QLIKE/R², estimation GARCH(1,1), passage des variables en log-variance, calibration HAR/Ridge/Forêt/XGBoost avec correction de Duan appliquée à toutes les prévisions, backtest `a = min(1, 8 % / σ̂)` avec dérive des poids, cash T-bill et frais, extraction TreeSHAP/Ridge/Forêt). Le HAR reçoit les variances du panier et, selon l'ensemble, le VIX, l'IV au cours, la pente et le skew (B), la volatilité locale et son skew (C).
- `tests/test_backtest.py` : 8 tests unitaires vérifiant que modifier les cibles de test ne change ni la calibration ni les prévisions, le calendrier d'exécution sans fuite (`s → s+1 → s+2`), le plafonnement sans emprunt, les frais, l'additivité TreeSHAP, le passage en log-variance, le facteur de Duan et les colonnes du HAR.
- `scripts/06_evaluation_backtest_shap.py` : exécute les comparaisons hors échantillon, le backtest quotidien (5 pb) et la variante à 21 séances (sensibilité 0/5/10/20 pb), et exporte les tableaux CSV et figures PNG dans `data/modeles/evaluation_complete/`.
- `selected_approach/02_evaluation_backtest_interpretation.ipynb` : notebook final exécuté présentant les tableaux, graphiques (scores, richesse, drawdown, exposition, sensibilité aux frais, TreeSHAP) et l'interprétation économique.

## Correction du 5 décembre 2026

Les premières versions passaient les variances aux modèles **en niveau** et n'appliquaient la correction de
Duan qu'en diagnostic. Résultat : des prévisions qui explosaient en crise (R² de −3 pour Ridge) et aucun
modèle d'apprentissage au niveau des références. Les variables sont désormais en log-variance, toutes les
prévisions sont corrigées par Duan, et le HAR sert de modèle linéaire de référence. Les rapports PDF du
1er et du 2 décembre (`docs/pdf/`) décrivent l'ancienne version ; les chiffres à jour sont ceux du notebook
`02_evaluation_backtest_interpretation.ipynb` et des CSV produits par les scripts 05 et 06.

Les scripts 05 et 06 utilisent le même code de calibration. Le script 06 ajuste
les hyperparamètres séparément pour chaque ensemble, sur la même grille et les
mêmes dates au sein de chaque comparaison. Les fichiers `variables.csv`,
`decoupages.csv`, `calibration.csv` et `predictions_test_2012_2025.csv` permettent de
vérifier les colonnes utilisées, la purge, les résultats des essais et les prévisions.
Le backtest conserve les poids en cours lorsqu'un signal manque à une date de
réallocation. Les stratégies peuvent donc traiter différemment les dates où une
surface est indisponible. Le pas de 21 séances correspond à l'horizon de la cible.
Le pas quotidien réutilise la même prévision mensuelle pour une règle de
réallocation plus fréquente. La correction de Duan est appliquée à toutes les prévisions ; le fichier
`diagnostic_smearing.csv` compare chaque prévision à sa version sans correction.
