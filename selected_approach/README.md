# Approche retenue (étapes 5 à 7)

## Référence sur les variables historiques A

Depuis la racine du dépôt, après installation des dépendances de `requirements.txt` :

```powershell
.venv\Scripts\python.exe scripts/05_baseline.py
```

Le script lit les CSV préparés du dépôt. Ridge, forêt aléatoire et XGBoost
apprennent le logarithme de la variance annualisée du panier 60/40. Le script
reconvertit leurs prévisions par exponentiation et sélectionne les hyperparamètres
sur la QLIKE moyenne de toutes les prévisions de validation 2015–2019. Chaque
année de validation utilise une fenêtre d'apprentissage croissante dont toutes
les cibles sont terminées avant le 1er janvier. Les cibles de validation doivent
aussi être terminées avant 2020. Les paramètres retenus sont réestimés sur
l'apprentissage purgé avant 2020, puis évalués sur les signaux 2020–2025 avec
cible observable.

Les références sont la variance historique sur 21 séances, l'EWMA avec
λ = 0,94 et le GARCH(1,1) à moyenne nulle. Ce dernier est estimé sur les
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

## Comparaisons prévues

Notebook du modèle final : références (persistance, EWMA, GARCH), Ridge, forêt aléatoire et XGBoost sur A, A + Cboe et A + surface, puis scores (MAE, RMSE, QLIKE, R²), backtest de la règle a = min(1, 8 % / σ̂) et interprétation.
