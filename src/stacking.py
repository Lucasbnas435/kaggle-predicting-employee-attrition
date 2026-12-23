"""Level-2 stacking over our models and the public S6E12 OOF super-bank.

The bank (https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank, CC0/CC-BY members) stores
float32 logits in train.csv / test.csv row order, all on StratifiedKFold(5, shuffle=True, random_state=42),
the same split as models/folds.npy. Only data files are read (np.load with allow_pickle=False); the bank's
own Python code is not used.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from .utils import DATA, load_experiment

BANK = DATA / "oof_bank"


def load_bank(min_auc: float = 0.0) -> tuple[list[str], np.ndarray, np.ndarray, pd.DataFrame]:
    """Bank members flagged in_stack: (names, oof_logits [n_train, m], test_logits [n_test, m], members table)."""
    members = pd.read_csv(BANK / "members.csv")
    members = members[(members["in_stack"]) & (members["group"] == "shared") & (members["oof_auc"] >= min_auc)]
    names = members["name"].tolist()
    oof = np.column_stack([np.load(BANK / "oof" / f"{n}.npy", allow_pickle=False) for n in names]).astype(np.float32)
    test = np.column_stack([np.load(BANK / "test" / f"{n}.npy", allow_pickle=False) for n in names]).astype(np.float32)
    return names, oof, test, members.reset_index(drop=True)


def load_own(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Our saved experiments (probabilities) as logits."""
    oofs, tests = [], []
    for n in names:
        o, t = load_experiment(n)
        oofs.append(logit(np.clip(o, 1e-7, 1 - 1e-7)))
        tests.append(logit(np.clip(t, 1e-7, 1 - 1e-7)))
    return np.column_stack(oofs).astype(np.float32), np.column_stack(tests).astype(np.float32)


def _fit_lr(X, y, C):
    model = LogisticRegression(alpha=1 / C, solver="newton-cholesky", max_iter=200, tol=1e-8)
    model.fit(X, y)
    return model


def _standardize(train_part, *others):
    mu, sd = train_part.mean(axis=0), train_part.std(axis=0) + 1e-6
    return [(a - mu) / sd for a in (train_part, *others)]


class NonNegLR:
    """Logistic regression with non-negative member weights (free intercept), fitted with L-BFGS-B.

    Minimises 0.5 * ||w||^2 + C * sum(logloss), the same objective as sklearn's LogisticRegression, so C
    has the same meaning. Members are standardized logits, so a non-negative weight means "trust this
    member in its own direction"; negative weights are where a stack over hundreds of correlated members
    overfits. Weights that end at zero drop the member.
    """

    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y):
        from scipy.optimize import minimize

        X = np.ascontiguousarray(X, dtype=np.float32)
        y = y.astype(np.float64)
        n, m = X.shape
        scale = 1.0 / n  # keeps L-BFGS well conditioned; does not move the minimiser

        def f(theta):
            w, b = theta[:m], theta[m]
            z = X @ w.astype(np.float32) + b
            loss = np.logaddexp(0, z) - y * z
            r = (1 / (1 + np.exp(-z)) - y) * self.C
            g = np.empty(m + 1)
            g[:m] = (X.T @ r.astype(np.float32)) + w
            g[m] = r.sum()
            return scale * (0.5 * w @ w + self.C * loss.sum()), scale * g

        p = y.mean()
        theta0 = np.r_[np.full(m, 1.0 / m), np.log(p / (1 - p))]
        bounds = [(0, None)] * m + [(None, None)]
        res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=2000, ftol=1e-12, gtol=1e-8))
        self.coef_, self.intercept_ = res.x[:m], res.x[m]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float32) @ self.coef_.astype(np.float32) + self.intercept_


def nested_stack(O, y, T, folds, Cs=(0.001, 0.003, 0.01, 0.03), inner_seeds=None, nonneg=False, verbose=True):
    """Logistic stack scored out of fold; C is chosen on an inner holdout of each outer training split.

    inner_seeds: seeds of the inner 80/20 holdouts used to pick C; their AUCs are averaged (default: one
    holdout with seed = fold index, as in v1/v2). nonneg: use NonNegLR instead of the unconstrained LR.
    Returns dict(oof, test, auc, fold_aucs, C_per_fold, coefs). The final test prediction averages the
    five outer-fold stackers (each fitted on 80% of the OOF rows).
    """
    fit = (lambda X, y_, C: NonNegLR(C).fit(X, y_)) if nonneg else _fit_lr
    oof = np.zeros(len(y))
    test = np.zeros(len(T))
    fold_aucs, chosen, coefs = [], [], []
    n_folds = folds.max() + 1
    for k in range(n_folds):
        t0 = time.time()
        tr, va = folds != k, folds == k
        O_tr, y_tr = O[tr], y[tr]
        scores = {C: 0.0 for C in Cs}
        seeds = [k] if inner_seeds is None else [1000 * s + k for s in inner_seeds]
        for s in seeds:
            inner_tr, inner_va = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=s).split(O_tr, y_tr))
            a, b = _standardize(O_tr[inner_tr], O_tr[inner_va])
            for C in Cs:
                scores[C] += roc_auc_score(y_tr[inner_va], fit(a, y_tr[inner_tr], C).decision_function(b)) / len(seeds)
        C = max(scores, key=scores.get)
        a, b, c = _standardize(O_tr, O[va], T)
        model = fit(a, y_tr, C)
        oof[va] = model.decision_function(b)
        test += model.decision_function(c) / n_folds
        fold_aucs.append(roc_auc_score(y[va], oof[va]))
        chosen.append(C)
        coefs.append(np.ravel(model.coef_))
        if verbose:
            nz = f", {(coefs[-1] > 0).sum()} members > 0" if nonneg else ""
            print(f"Fold {k}: AUC = {fold_aucs[-1]:.5f} (C={C}{nz}, {time.time() - t0:.0f}s)")
    auc = roc_auc_score(y, oof)
    if verbose:
        print(f"Nested stack AUC: {auc:.5f}")
    return dict(oof=oof, test=test, auc=auc, fold_aucs=np.array(fold_aucs), C_per_fold=chosen, coefs=np.array(coefs))


def paired_gain(with_r: dict, without_r: dict) -> str:
    d = with_r["fold_aucs"] - without_r["fold_aucs"]
    return (f"{with_r['auc'] - without_r['auc']:+.5f} overall, per fold {d.mean():+.5f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.5f}, "
            f"{(d > 0).sum()}/{len(d)} folds better")


def nested_lgb_stack(O, y, T, folds, params: dict | None = None, verbose=True):
    """Shallow LightGBM on member logits, scored out of fold like nested_stack.

    Early stopping uses an inner holdout of each outer training split, never the outer fold.
    """
    import lightgbm as lgb

    p = dict(
        objective="binary", learning_rate=0.03, num_leaves=7, max_depth=3, min_child_samples=2000,
        feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, n_estimators=5000,
        verbose=-1, random_state=42,
    )
    p.update(params or {})
    oof = np.zeros(len(y))
    test = np.zeros(len(T))
    fold_aucs = []
    n_folds = folds.max() + 1
    for k in range(n_folds):
        t0 = time.time()
        tr_idx, va_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        inner_tr, inner_va = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=k).split(tr_idx, y[tr_idx]))
        a, b = tr_idx[inner_tr], tr_idx[inner_va]
        model = lgb.LGBMClassifier(**p)
        model.fit(O[a], y[a], eval_set=[(O[b], y[b])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va_idx] = model.predict(O[va_idx], raw_score=True)
        test += model.predict(T, raw_score=True) / n_folds
        fold_aucs.append(roc_auc_score(y[va_idx], oof[va_idx]))
        if verbose:
            print(f"Fold {k}: AUC = {fold_aucs[-1]:.5f} (iter {model.best_iteration_}, {time.time() - t0:.0f}s)")
    auc = roc_auc_score(y, oof)
    if verbose:
        print(f"Nested LightGBM stack AUC: {auc:.5f}")
    return dict(oof=oof, test=test, auc=auc, fold_aucs=np.array(fold_aucs), C_per_fold=None)


def combine(results: list[dict], weights=None) -> dict:
    """Average of standardized level-2 logits (each is out of fold, so the average is too)."""
    weights = np.ones(len(results)) / len(results) if weights is None else np.asarray(weights)

    def z(a, ref):
        return (a - ref.mean()) / ref.std()

    oof = sum(w * z(r["oof"], r["oof"]) for w, r in zip(weights, results))
    test = sum(w * z(r["test"], r["oof"]) for w, r in zip(weights, results))
    return dict(oof=oof, test=test, auc=None, fold_aucs=None)
