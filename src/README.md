# Code de modélisation

[`evaluation_backtest.py`](evaluation_backtest.py) regroupe les fonctions communes aux scripts 05 et 06 et au notebook `selected_approach/02_evaluation_backtest_interpretation.ipynb` :

- découpage chronologique avec purge (apprentissage 2012–2019, test 2020–2025) et validation glissante sur 2015–2019 ;
- estimation du GARCH(1,1) et modèles d'apprentissage (HAR, Ridge, forêt aléatoire, XGBoost), avec leurs grilles de réglages ; la persistance et l'EWMA, qui tiennent en une ligne, sont calculées dans les scripts ;
- passage des variances et des volatilités en logarithme, correction de Duan au retour ;
- métriques (MAE, RMSE, QLIKE, R²), backtest de l'allocation avec frais, importances SHAP.

Ces fonctions sont vérifiées par `tests/test_backtest.py`. Le code de préparation des données est dans [`portefeuille/`](../portefeuille/).
