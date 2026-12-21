# Predicting Employee Attrition — Kaggle Playground Series S6E12

Solution for the [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/overview) competition.

- **Goal:** predict the probability of `attrition` (`Yes`/`No`) for each employee.
- **Metric:** ROC AUC.
- **Submission:** `id,attrition` with probabilities in [0, 1].
- **Final deadline:** 2026-12-31, 23:59 UTC.

Competition details in [`docs/overview.md`](docs/overview.md) and [`docs/data.md`](docs/data.md).

## Structure

```
data/           competition data + original dataset (not versioned)
docs/           competition and data descriptions
notebooks/      one notebook per step (see Experiments)
src/            shared code: data loading, CV loop, features, model wrappers
models/         OOF/test predictions, folds, selected feature set (not versioned)
submissions/    generated submission files (not versioned)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt   # lightgbm pinned to 4.6.0 (4.7.0 crashes on Windows)
python -m ipykernel install --user --name attrition
```

## Data

The Kaggle CLI is installed via `requirements.txt`. It reads the API token from `~/.kaggle/access_token`
(create one at https://www.kaggle.com/settings → API). Accept the competition rules on the website first.

```bash
# Competition data
kaggle competitions download -c playground-series-s6e12 -p data
python -m zipfile -e data/playground-series-s6e12.zip data

# Original dataset the competition data was generated from
kaggle datasets download uditjain13/employee-attrition-and-hr-analytics-2026 -p data --unzip
```

Expected files in `data/`: `train.csv`, `test.csv`, `sample_submission.csv`, `employee_attrition_hr_2026.csv`.

## Submitting

```bash
kaggle competitions submit -c playground-series-s6e12 -f submissions/<file>.csv -m "<description>"
kaggle competitions submissions -c playground-series-s6e12
```

## Experiments

All models use the same 5 stratified folds (`models/folds.npy`), so their OOF predictions can be blended.
Unless noted, training folds also include the original dataset rows with weight 3.

| Notebook | Model / experiment | CV AUC | Public LB |
|---|---|---|---|
| 02_baseline | LightGBM, raw features | 0.83511 | 0.83671 |
| 03_original_data | + original rows (best of weights 1/3/5, original-data TE) | 0.83525 | — |
| 04_features | feature blocks (scores, ratios, numeric-as-categorical, in-fold TE) | no gain | — |
| 05_lgbm_tuned | LightGBM, Optuna params, lr 0.03, 3 seeds | 0.83634 | 0.83757 |
| 06_xgb_tuned | XGBoost, Optuna params, lr 0.03, 2 seeds | 0.83627 | 0.83744 |
| 07_catboost | CatBoost, depth 6, lr 0.06 | 0.83580 | 0.83688 |
| 08_logreg | Spline logistic regression | 0.83214 | 0.83343 |
| 09_ensemble | Logistic-regression stacking of 02 + 05–08 (honest CV) | **0.83644** | 0.83753 |

Findings:
- The signal is mostly additive: Optuna picked depth-3 trees with strong regularization, and no engineered
  feature block improved CV (numeric-as-categorical copies overfit, −0.004).
- The original dataset adds little (+0.00014), unlike many Playground competitions.
- Models are highly correlated (rank correlation ≥ 0.985), so the ensemble gain over the best single model is small (+0.0001).

Run order: `01` → `02` → `03` → `04` (writes `models/feature_set.json`) → `05`–`08` (any order) → `09`.
