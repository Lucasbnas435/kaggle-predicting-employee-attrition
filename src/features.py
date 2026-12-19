"""Feature engineering helpers. All functions are row-wise unless stated otherwise."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .utils import CAT_COLS, NUM_COLS, SEED, TARGET


def to_category(frames: list[pd.DataFrame], cols: list[str]) -> list[pd.DataFrame]:
    """Cast columns to pandas category with the same categories in every frame."""
    frames = [f.copy() for f in frames]
    for col in cols:
        cats = sorted(set().union(*[set(f[col].astype(str).unique()) for f in frames]))
        for f in frames:
            f[col] = pd.Categorical(f[col].astype(str), categories=cats)
    return frames


def add_score_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["burnout_minus_engagement"] = df["burnout_score"] - df["engagement_score"]
    df["burnout_x_engagement"] = df["burnout_score"] * df["engagement_score"]
    df["wellbeing_index"] = (
        df["engagement_score"] + df["manager_support_score"] + df["work_life_balance_score"] - df["burnout_score"]
    )
    df["score_mean"] = df[
        ["engagement_score", "manager_support_score", "work_life_balance_score"]
    ].mean(axis=1)
    df["overtime_x_burnout"] = df["overtime_hours_per_week"] * df["burnout_score"]
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["income_per_level"] = df["monthly_income"] / df["job_level"]
    df["promotion_gap_ratio"] = df["years_since_promotion"] / (df["years_at_company"] + 0.1)
    df["tenure_ratio"] = df["years_at_company"] / (df["total_working_years"] + 0.1)
    df["career_start_age"] = df["age"] - df["total_working_years"]
    df["companies_per_year"] = df["num_prior_companies"] / (df["total_working_years"] + 1)
    df["hike_x_performance"] = df["salary_hike_pct"] * df["performance_rating"]
    return df


def add_num_as_cat(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Duplicate numeric columns as categoricals (exact values often carry signal in synthetic data)."""
    df = df.copy()
    names = []
    for col in cols:
        name = f"{col}_cat"
        df[name] = df[col].astype(str)
        names.append(name)
    return df, names


def orig_target_encoding(
    comp_frames: list[pd.DataFrame],
    orig: pd.DataFrame,
    cols: list[str] | None = None,
    smoothing: float = 10.0,
) -> tuple[list[pd.DataFrame], pd.DataFrame, list[str]]:
    """Encode each column with the attrition rate of the same value in the original dataset.

    Competition frames use all original rows; original rows get out-of-fold values so a
    model trained on them does not see its own label. Unseen values are NaN.
    Returns (comp_frames, orig, new_column_names).
    """
    cols = cols or NUM_COLS + CAT_COLS
    prior = orig[TARGET].mean()
    comp_frames = [f.copy() for f in comp_frames]
    orig = orig.copy()
    names = []

    def table(src: pd.DataFrame, col: str) -> pd.DataFrame:
        g = src.groupby(col)[TARGET].agg(["sum", "count"])
        g["te"] = (g["sum"] + prior * smoothing) / (g["count"] + smoothing)
        return g

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(orig, orig[TARGET]))
    for col in cols:
        te_name, cnt_name = f"orig_te_{col}", f"orig_cnt_{col}"
        names += [te_name, cnt_name]
        g = table(orig, col)
        for f in comp_frames:
            key = f[col]
            f[te_name] = key.map(g["te"]).astype(float)
            f[cnt_name] = key.map(g["count"]).fillna(0).astype(float)
        te_vals = np.full(len(orig), np.nan)
        cnt_vals = np.zeros(len(orig))
        for tr_idx, va_idx in splits:
            g_fold = table(orig.iloc[tr_idx], col)
            key = orig[col].iloc[va_idx]
            te_vals[va_idx] = key.map(g_fold["te"]).astype(float).values
            cnt_vals[va_idx] = key.map(g_fold["count"]).fillna(0).values * 5 / 4
        orig[te_name] = te_vals
        orig[cnt_name] = cnt_vals
    return comp_frames, orig, names


def build_frames(train, test, orig, num_cat_source_cols):
    """Build train/test/original frames with every engineered feature (see 04_features)."""
    frames = []
    num_cat_cols = []
    for df in (train, test, orig):
        df = add_ratio_features(add_score_features(df))
        df, num_cat_cols = add_num_as_cat(df, num_cat_source_cols)
        frames.append(df)
    train_f, test_f, orig_f = to_category(frames, CAT_COLS + num_cat_cols)
    for df, flag in ((train_f, 0), (test_f, 0), (orig_f, 1)):
        df["is_original"] = flag
    return train_f, test_f, orig_f


def load_feature_set():
    """Feature set selected in 04_features: (features, te_cols, orig_weight, num_cat_source_cols)."""
    import json

    from .utils import MODELS

    fs = json.loads((MODELS / "feature_set.json").read_text())
    te_cols = [c if isinstance(c, str) else tuple(c) for c in fs["te_cols"]]
    return fs["features"], te_cols, fs["orig_weight"], fs["num_cat_source_cols"]
