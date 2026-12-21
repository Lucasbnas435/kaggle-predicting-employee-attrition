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


def nested_stack(O, y, T, folds, Cs=(0.001, 0.003, 0.01, 0.03), verbose=True):
    """Logistic stack scored out of fold; C is chosen on an inner holdout of each outer training split.

    Returns dict(oof, test, auc, fold_aucs, C_per_fold). The final test prediction averages the
    five outer-fold stackers (each fitted on 80% of the OOF rows).
    """
    oof = np.zeros(len(y))
    test = np.zeros(len(T))
    fold_aucs, chosen = [], []
    n_folds = folds.max() + 1
    for k in range(n_folds):
        t0 = time.time()
        tr, va = folds != k, folds == k
        O_tr, y_tr = O[tr], y[tr]
        inner_tr, inner_va = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=k).split(O_tr, y_tr))
        a, b = _standardize(O_tr[inner_tr], O_tr[inner_va])
        scores = {C: roc_auc_score(y_tr[inner_va], _fit_lr(a, y_tr[inner_tr], C).decision_function(b)) for C in Cs}
        C = max(scores, key=scores.get)
        a, b, c = _standardize(O_tr, O[va], T)
        model = _fit_lr(a, y_tr, C)
        oof[va] = model.decision_function(b)
        test += model.decision_function(c) / n_folds
        fold_aucs.append(roc_auc_score(y[va], oof[va]))
        chosen.append(C)
        if verbose:
            print(f"Fold {k}: AUC = {fold_aucs[-1]:.5f} (C={C}, {time.time() - t0:.0f}s)")
    auc = roc_auc_score(y, oof)
    if verbose:
        print(f"Nested stack AUC: {auc:.5f}")
    return dict(oof=oof, test=test, auc=auc, fold_aucs=np.array(fold_aucs), C_per_fold=chosen)


def paired_gain(with_r: dict, without_r: dict) -> str:
    d = with_r["fold_aucs"] - without_r["fold_aucs"]
    return (f"{with_r['auc'] - without_r['auc']:+.5f} overall, per fold {d.mean():+.5f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.5f}, "
            f"{(d > 0).sum()}/{len(d)} folds better")
