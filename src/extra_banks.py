"""Load extra public OOF banks published after the super-bank snapshot (2026-12-17).

Each bank is downloaded into data/extra_banks/<owner>__<slug>/ with the Kaggle CLI. Members are discovered from
file names (an `oof` file and its `test` partner, or `oof/x` and `test/x`), read as data only (np.load with
allow_pickle=False, CSV, Parquet),
and checked the same way the super-bank checks its members:

1. lengths 699,689 / 299,867, finite, not constant; CSV tables aligned by `id`;
2. probabilities -> logits (clipped at 1e-7);
3. folds: where the bank ships fold labels they must be the shared split up to relabelling;
4. test on the same scale as the OOF (mean shift < 0.5 logit, sd ratio 0.7-1.4);
5. level-2 stacks / blends / meta-stacks are excluded by name, and so is anything scoring above the best
   known base model (a sign of a stack or a leak);
6. near-duplicates of an existing member (Pearson r of OOF logits > 0.99995) are dropped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from .utils import DATA

EXTRA = DATA / "extra_banks"
N_TRAIN, N_TEST = 699_689, 299_867
EXCLUDE = re.compile(
    r"stack|blend|nested|nonneg|9fam|moe|comb|submission|pfit|part4|_full|judge|all_in|^v\d+|ensemble|meta",
    re.IGNORECASE,
)
MAX_BASE_AUC = 0.8375


def _to_logit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.min() >= 0 and x.max() <= 1:
        x = logit(np.clip(x, 1e-7, 1 - 1e-7))
    return x.astype(np.float32)


def _partner(path: Path) -> Path | None:
    name = path.name
    for a, b in (("oof", "test"), ("OOF", "TEST")):
        if a in name:
            cand = path.with_name(name.replace(a, b, 1))
            if cand.exists():
                return cand
    if path.parent.name.lower() == "oof":  # oof/predictions.parquet <-> test/predictions.parquet
        cand = path.parent.parent / "test" / name
        if cand.exists():
            return cand
    return None


def _member_name(bank: str, path: Path) -> str:
    stem = re.sub(r"(^|_)oof(_|$)", r"\1", path.stem).strip("_")
    return f"{bank.split('__')[0]}_{stem}"


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _read_table_members(oof_path: Path, test_path: Path, train_ids, test_ids):
    """Yield (column, oof, test, fold_labels) from a CSV/Parquet pair (wide: one column per model; long: `pred`)."""
    o, t = _read_table(oof_path), _read_table(test_path)
    if "id" in o.columns:
        o = o.set_index("id").reindex(train_ids)
    if "id" in t.columns:
        t = t.set_index("id").reindex(test_ids)
    skip = {"id", "fold", "fold_id", "target", "attrition", "y", "label"}
    fold_col = next((c for c in ("fold", "fold_id") if c in o.columns), None)
    folds = o[fold_col].values if fold_col else None
    cols = [c for c in o.columns if c not in skip and c in t.columns and pd.api.types.is_numeric_dtype(o[c])]
    if not cols and "pred" in o.columns:
        cols = ["pred"]
    for c in cols:
        tc = t[c] if c in t.columns else t.iloc[:, -1]
        yield c, o[c].values, tc.values, folds


def discover(train_ids, test_ids):
    """All candidate members of every bank under data/extra_banks: list of dicts with oof/test logits."""
    found = []
    for bank_dir in sorted(p for p in EXTRA.iterdir() if p.is_dir()):
        bank = bank_dir.name
        for path in sorted(bank_dir.rglob("*")):
            in_oof_dir = path.parent.name.lower() == "oof"
            if path.suffix not in (".npy", ".csv", ".parquet") or not ("oof" in path.name.lower() or in_oof_dir):
                continue
            test_path = _partner(path)
            if test_path is None:
                continue
            if path.suffix == ".npy":
                o = np.load(path, allow_pickle=False)
                t = np.load(test_path, allow_pickle=False)
                if o.ndim != 1 or t.ndim != 1:
                    continue
                found.append(dict(name=_member_name(bank, path), bank=bank, oof=o, test=t, folds=None))
            else:
                for col, o, t, folds in _read_table_members(path, test_path, train_ids, test_ids):
                    base = _member_name(bank, path)
                    name = base if col == "pred" else f"{base}_{col}"
                    found.append(dict(name=name, bank=bank, oof=o, test=t, folds=folds))
    return found


def _folds_match(theirs, ours) -> bool:
    ct = pd.crosstab(pd.Series(theirs), pd.Series(ours))
    return bool(((ct > 0).sum(axis=1) == 1).all() and ((ct > 0).sum(axis=0) == 1).all())


def load_extra(y, folds, train_ids, test_ids, existing_oof: np.ndarray):
    """Validated, de-duplicated extra members: (names, oof_logits, test_logits, report DataFrame)."""
    Z = (existing_oof - existing_oof.mean(0)) / (existing_oof.std(0) + 1e-9)
    kept_names, kept_oof, kept_test, report = [], [], [], []
    for m in discover(train_ids, test_ids):
        row = dict(name=m["name"], bank=m["bank"], status="kept", auc=np.nan)
        o, t = np.asarray(m["oof"], dtype=np.float64), np.asarray(m["test"], dtype=np.float64)
        if EXCLUDE.search(m["name"]):
            row["status"] = "excluded: stack/blend by name"
        elif len(o) != N_TRAIN or len(t) != N_TEST:
            row["status"] = f"excluded: length {len(o)}/{len(t)}"
        elif not (np.isfinite(o).all() and np.isfinite(t).all()) or o.std() == 0:
            row["status"] = "excluded: non-finite or constant"
        else:
            o, t = _to_logit(o), _to_logit(t)
            row["auc"] = roc_auc_score(y, o)
            fold_aucs = [roc_auc_score(y[folds == k], o[folds == k]) for k in range(folds.max() + 1)]
            shift = abs(t.mean() - o.mean())
            ratio = t.std() / o.std()
            if m["folds"] is not None and not _folds_match(m["folds"], folds):
                row["status"] = "excluded: different folds"
            elif row["auc"] > MAX_BASE_AUC:
                row["status"] = "excluded: above best base model (stack or leak)"
            elif row["auc"] < 0.80 or min(fold_aucs) < 0.79:
                row["status"] = "excluded: weak or broken"
            elif shift > 0.5 or not 0.7 <= ratio <= 1.4:
                row["status"] = f"excluded: test scale (shift {shift:.2f}, sd ratio {ratio:.2f})"
            else:
                z = (o - o.mean()) / (o.std() + 1e-9)
                r_max = float((Z.T @ z).max() / len(z))
                if kept_oof:
                    K = np.column_stack(kept_oof)
                    zk = (K - K.mean(0)) / (K.std(0) + 1e-9)
                    r_max = max(r_max, float((zk.T @ z).max() / len(z)))
                row["max_r"] = r_max
                if r_max > 0.99995:
                    row["status"] = "excluded: duplicate of an existing member"
                else:
                    kept_names.append(m["name"])
                    kept_oof.append(o)
                    kept_test.append(t)
        report.append(row)
    report = pd.DataFrame(report)
    if not kept_oof:
        return [], np.zeros((N_TRAIN, 0), np.float32), np.zeros((N_TEST, 0), np.float32), report
    return kept_names, np.column_stack(kept_oof), np.column_stack(kept_test), report
