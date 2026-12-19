"""Shared data loading, cross-validation and experiment I/O."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"

TARGET = "attrition"
SEED = 42
N_FOLDS = 5

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, test, original) with a 0/1 target and string categoricals.

    The original dataset gets negative ids so it never collides with competition ids.
    """
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    orig = pd.read_csv(DATA / "employee_attrition_hr_2026.csv")
    orig = orig.rename(columns={"employee_id": "id"})
    orig["id"] = -orig["id"]
    orig = orig[train.columns]

    for df in (train, orig):
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    for df in (train, test, orig):
        for col in CAT_COLS:
            df[col] = df[col].astype(str)
    return train, test, orig


NUM_COLS = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion",
    "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
    "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score",
    "performance_rating", "last_review_score", "perceived_ai_job_risk",
]


def get_folds(y: np.ndarray) -> np.ndarray:
    """Fold index per training row; identical to the 02_baseline split."""
    path = MODELS / "folds.npy"
    if path.exists():
        folds = np.load(path)
        if len(folds) == len(y):
            return folds
    folds = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[va_idx] = k
    MODELS.mkdir(exist_ok=True)
    np.save(path, folds)
    return folds


def _te_key(df: pd.DataFrame, cols) -> pd.Series:
    cols = [cols] if isinstance(cols, str) else list(cols)
    key = df[cols[0]].astype(str)
    for col in cols[1:]:
        key = key + "|" + df[col].astype(str)
    return key


def _te_name(cols) -> str:
    return "te_" + (cols if isinstance(cols, str) else "__".join(cols))


def add_fold_target_encoding(X_tr, y_tr, others, te_cols, seed=SEED):
    """In-fold target encoding (sklearn's cross-fitted TargetEncoder on the train part)."""
    if not te_cols:
        return X_tr, others
    keys_tr = pd.DataFrame({_te_name(c): _te_key(X_tr, c) for c in te_cols})
    enc = TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=seed))
    names = list(keys_tr.columns)
    X_tr = X_tr.copy()
    X_tr[names] = enc.fit_transform(keys_tr, y_tr)
    out = []
    for X in others:
        X = X.copy()
        keys = pd.DataFrame({_te_name(c): _te_key(X, c) for c in te_cols})
        X[names] = enc.transform(keys)
        out.append(X)
    return X_tr, out


def run_cv(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    folds: np.ndarray,
    X_extra: pd.DataFrame | None = None,
    y_extra: np.ndarray | None = None,
    w_extra: float = 1.0,
    te_cols: list | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """K-fold CV. Extra rows (original data) are added to every training fold only.

    `model` must expose fit_predict(X_tr, y_tr, w_tr, X_va, y_va, X_te) -> (p_va, p_te).
    Returns (oof, test_pred, cv_auc).
    """
    oof = np.zeros(len(X))
    pred_test = np.zeros(len(X_test))
    n_folds = folds.max() + 1
    for k in range(n_folds):
        t0 = time.time()
        tr, va = folds != k, folds == k
        X_tr, y_tr = X[tr], y[tr]
        w_tr = np.ones(len(X_tr))
        if X_extra is not None:
            X_tr = pd.concat([X_tr, X_extra], ignore_index=True)
            y_tr = np.concatenate([y_tr, y_extra])
            w_tr = np.concatenate([w_tr, np.full(len(X_extra), w_extra)])
        X_va, X_te = X[va], X_test
        X_tr, (X_va, X_te) = add_fold_target_encoding(X_tr, y_tr, [X_va, X_te], te_cols)
        p_va, p_te = model.fit_predict(X_tr, y_tr, w_tr, X_va, y[va], X_te)
        oof[va] = p_va
        pred_test += p_te / n_folds
        if verbose:
            print(f"Fold {k}: AUC = {roc_auc_score(y[va], p_va):.5f} ({time.time() - t0:.0f}s)")
    cv = roc_auc_score(y, oof)
    if verbose:
        print(f"CV AUC: {cv:.5f}")
    return oof, pred_test, cv


def save_experiment(name: str, oof: np.ndarray, pred_test: np.ndarray, cv: float, notes: str = "") -> None:
    """Save OOF/test predictions and append the score to models/results.jsonl."""
    MODELS.mkdir(exist_ok=True)
    np.save(MODELS / f"{name}_oof.npy", oof)
    np.save(MODELS / f"{name}_test.npy", pred_test)
    with open(MODELS / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": name, "cv_auc": round(cv, 6), "notes": notes}) + "\n")


def load_experiment(name: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(MODELS / f"{name}_oof.npy"), np.load(MODELS / f"{name}_test.npy")


def make_submission(name: str, pred_test: np.ndarray, cv: float) -> Path:
    sub = pd.read_csv(DATA / "sample_submission.csv")
    assert len(sub) == len(pred_test)
    sub[TARGET] = np.clip(pred_test, 0, 1)
    SUBS.mkdir(exist_ok=True)
    path = SUBS / f"{name}_cv{cv:.5f}.csv"
    sub.to_csv(path, index=False)
    return path
