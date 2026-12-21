"""Value-level target encoding (TE) with nested out-of-fold maps.

The synthetic generator writes numbers as text tokens, so the attrition rate jumps at exact values
(e.g. at every integer of the 1-10 scores). Every exact value of every column becomes a TE key, plus
the integer part of one-decimal scores and the leading 3-digit chunk of monthly_income.

Leak-free scheme for outer fold k:
- validation/test rows use maps fitted on all training folds;
- each training row uses a map fitted on the other training folds (inner out-of-fold).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from .utils import CAT_COLS, NUM_COLS

SCORE_COLS = [
    "manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
    "last_review_score", "perceived_ai_job_risk",
]
TOP8 = [
    "burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
    "overtime_hours_per_week", "salary_hike_pct", "years_since_promotion", "perceived_ai_job_risk",
]


def income_chunk3(income: pd.Series) -> pd.Series:
    """Leading 3-digit chunk of the income as a tokenizer would write it (6472 -> 647, 12345 -> 123)."""
    s = income.astype(int).astype(str)
    return s.str[:3].astype(int) * 10 + s.str.len()


def build_keys(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Integer codes per TE key: name -> (codes_train, codes_test, n_keys)."""
    both = pd.concat([train, test], ignore_index=True)
    raw = {c: both[c] for c in NUM_COLS + CAT_COLS if c != "uses_ai_tools_at_work"}
    raw.update({f"{c}_int": np.floor(both[c]) for c in SCORE_COLS})
    raw["monthly_income_chunk3"] = income_chunk3(both["monthly_income"])
    keys = {}
    n_tr = len(train)
    for name, values in raw.items():
        codes, uniques = pd.factorize(pd.Series(values).astype(str))
        keys[name] = (codes[:n_tr].astype(np.int64), codes[n_tr:].astype(np.int64), len(uniques))
    return keys


def fold_te(keys, y, folds, k, smoothing=20.0):
    """TE matrices (train rows of fold != k, validation rows of fold k, test rows) for outer fold k."""
    tr_mask, va_mask = folds != k, folds == k
    y_tr, inner = y[tr_mask], folds[tr_mask]
    prior = float(y_tr.mean())
    names = list(keys)
    te_tr = np.empty((tr_mask.sum(), len(names)), dtype=np.float32)
    te_va = np.empty((va_mask.sum(), len(names)), dtype=np.float32)
    te_te = np.empty((len(next(iter(keys.values()))[1]), len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        c_all, c_test, n = keys[name]
        c_tr, c_va = c_all[tr_mask], c_all[va_mask]
        s = np.bincount(c_tr, weights=y_tr, minlength=n)
        cnt = np.bincount(c_tr, minlength=n)
        full = (s + smoothing * prior) / (cnt + smoothing)
        te_va[:, j] = full[c_va]
        te_te[:, j] = full[c_test]
        for f in np.unique(inner):
            m = inner == f
            s_f = np.bincount(c_tr[m], weights=y_tr[m], minlength=n)
            cnt_f = np.bincount(c_tr[m], minlength=n)
            te_tr[m, j] = ((s - s_f + smoothing * prior) / (cnt - cnt_f + smoothing))[c_tr[m]]
    return names, prior, te_tr, te_va, te_te


def te_frame(names, prior, te, index=None) -> pd.DataFrame:
    """TE columns + naive-Bayes style log-odds sums (all keys and the 8 strongest scores)."""
    df = pd.DataFrame(te, columns=[f"te_{n}" for n in names], index=index)
    lo = logit(np.clip(te, 1e-4, 1 - 1e-4)) - logit(prior)
    df["te_nb_sum"] = lo.sum(axis=1)
    df["te_top8_sum"] = lo[:, [names.index(c) for c in TOP8]].sum(axis=1)
    return df


def run_value_te_cv(model, X, y, X_test, folds, keys, verbose=True):
    """Like utils.run_cv, but adds fold-wise value-TE columns to X before fitting `model`."""
    oof = np.zeros(len(X))
    pred_test = np.zeros(len(X_test))
    n_folds = folds.max() + 1
    for k in range(n_folds):
        t0 = time.time()
        tr, va = folds != k, folds == k
        names, prior, te_tr, te_va, te_te = fold_te(keys, y, folds, k)
        X_tr = pd.concat([X[tr].reset_index(drop=True), te_frame(names, prior, te_tr)], axis=1)
        X_va = pd.concat([X[va].reset_index(drop=True), te_frame(names, prior, te_va)], axis=1)
        X_te = pd.concat([X_test.reset_index(drop=True), te_frame(names, prior, te_te)], axis=1)
        p_va, p_te = model.fit_predict(X_tr, y[tr], np.ones(tr.sum()), X_va, y[va], X_te)
        oof[va] = p_va
        pred_test += p_te / n_folds
        if verbose:
            print(f"Fold {k}: AUC = {roc_auc_score(y[va], p_va):.5f} ({time.time() - t0:.0f}s)")
    cv = roc_auc_score(y, oof)
    if verbose:
        print(f"CV AUC: {cv:.5f}")
    return oof, pred_test, cv


class GLMStartLGB:
    """Logistic regression on the TE log-odds, then LightGBM boosting from its margin (init_score)."""

    def __init__(self, lgb_params: dict, C: float = 1.0, early_stopping: int = 300):
        self.lgb_params = lgb_params
        self.C = C
        self.early_stopping = early_stopping

    @staticmethod
    def _glm_inputs(X):
        te = X[[c for c in X.columns if c.startswith("te_") and not c.endswith("_sum")]].values
        return logit(np.clip(te, 1e-4, 1 - 1e-4))

    def fit_predict(self, X_tr, y_tr, w_tr, X_va, y_va, X_te):
        import lightgbm as lgb
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        glm = make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / self.C, max_iter=2000))
        glm.fit(self._glm_inputs(X_tr), y_tr)
        m_tr, m_va, m_te = (glm.decision_function(self._glm_inputs(X)) for X in (X_tr, X_va, X_te))
        model = lgb.LGBMClassifier(**self.lgb_params)
        model.fit(
            X_tr, y_tr, init_score=m_tr, eval_set=[(X_va, y_va)], eval_init_score=[m_va], eval_metric="auc",
            callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)],
        )
        p_va = 1 / (1 + np.exp(-(m_va + model.predict(X_va, raw_score=True))))
        p_te = 1 / (1 + np.exp(-(m_te + model.predict(X_te, raw_score=True))))
        return p_va, p_te
