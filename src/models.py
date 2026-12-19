"""Model wrappers with a common fit_predict(X_tr, y_tr, w_tr, X_va, y_va, X_te) interface."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import SEED


class LGBModel:
    def __init__(self, params: dict | None = None, early_stopping: int = 200, seeds=(SEED,)):
        self.params = dict(
            objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
            n_estimators=5000, verbose=-1,
        )
        self.params.update(params or {})
        self.early_stopping = early_stopping
        self.seeds = seeds
        self.models = []

    def fit_predict(self, X_tr, y_tr, w_tr, X_va, y_va, X_te):
        import lightgbm as lgb

        p_va, p_te = np.zeros(len(X_va)), np.zeros(len(X_te))
        self.models = []
        for seed in self.seeds:
            model = lgb.LGBMClassifier(**self.params, random_state=seed)
            model.fit(
                X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], eval_metric="auc",
                callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)],
            )
            p_va += model.predict_proba(X_va)[:, 1] / len(self.seeds)
            p_te += model.predict_proba(X_te)[:, 1] / len(self.seeds)
            self.models.append(model)
        return p_va, p_te


class XGBModel:
    def __init__(self, params: dict | None = None, early_stopping: int = 200, seeds=(SEED,)):
        self.params = dict(
            objective="binary:logistic", eval_metric="auc", tree_method="hist",
            enable_categorical=True, max_cat_to_onehot=1, learning_rate=0.05, max_depth=6,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            n_estimators=5000, n_jobs=-1,
        )
        self.params.update(params or {})
        self.early_stopping = early_stopping
        self.seeds = seeds

    def fit_predict(self, X_tr, y_tr, w_tr, X_va, y_va, X_te):
        import xgboost as xgb

        p_va, p_te = np.zeros(len(X_va)), np.zeros(len(X_te))
        for seed in self.seeds:
            model = xgb.XGBClassifier(
                **self.params, random_state=seed, early_stopping_rounds=self.early_stopping
            )
            model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], verbose=False)
            p_va += model.predict_proba(X_va)[:, 1] / len(self.seeds)
            p_te += model.predict_proba(X_te)[:, 1] / len(self.seeds)
        return p_va, p_te


class CatModel:
    def __init__(self, params: dict | None = None, early_stopping: int = 200, seeds=(SEED,)):
        self.params = dict(
            loss_function="Logloss", eval_metric="AUC", learning_rate=0.08, depth=6,
            l2_leaf_reg=3.0, iterations=5000, thread_count=-1, verbose=0,
        )
        self.params.update(params or {})
        self.early_stopping = early_stopping
        self.seeds = seeds

    @staticmethod
    def _prep(X: pd.DataFrame):
        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        X = X.copy()
        for c in cats:
            X[c] = X[c].astype(str)
        return X, cats

    def fit_predict(self, X_tr, y_tr, w_tr, X_va, y_va, X_te):
        from catboost import CatBoostClassifier, Pool

        X_tr, cats = self._prep(X_tr)
        X_va, _ = self._prep(X_va)
        X_te, _ = self._prep(X_te)
        train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cats)
        valid_pool = Pool(X_va, y_va, cat_features=cats)
        test_pool = Pool(X_te, cat_features=cats)
        p_va, p_te = np.zeros(len(X_va)), np.zeros(len(X_te))
        for seed in self.seeds:
            model = CatBoostClassifier(
                **self.params, random_seed=seed, early_stopping_rounds=self.early_stopping
            )
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            p_va += model.predict_proba(valid_pool)[:, 1] / len(self.seeds)
            p_te += model.predict_proba(test_pool)[:, 1] / len(self.seeds)
        return p_va, p_te


class LogRegModel:
    """One-hot categoricals + spline-expanded numerics + logistic regression."""

    def __init__(self, C: float = 0.1, n_knots: int = 6):
        self.C = C
        self.n_knots = n_knots

    def _pipeline(self, X: pd.DataFrame):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        nums = [c for c in X.columns if c not in cats]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cats),
            ("num", make_pipeline(
                StandardScaler(),
                SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="linear"),
            ), nums),
        ])
        return make_pipeline(pre, LogisticRegression(alpha=1 / self.C, max_iter=2000))

    def fit_predict(self, X_tr, y_tr, w_tr, X_va, y_va, X_te):
        X_tr = X_tr.fillna(X_tr.median(numeric_only=True))
        med = X_tr.median(numeric_only=True)
        model = self._pipeline(X_tr)
        model.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)
        return (
            model.predict_proba(X_va.fillna(med))[:, 1],
            model.predict_proba(X_te.fillna(med))[:, 1],
        )
