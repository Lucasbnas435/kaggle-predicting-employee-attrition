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
| 09_ensemble | Logistic-regression stacking of 02 + 05–08 (honest CV) | 0.83644 | 0.83753 |
| 10_value_te | LightGBM 3 leaves + nested value-level TE (no original rows) | 0.83651 | — |
| 10_value_te | XGBoost depth 2 + value-level TE | 0.83656 | — |
| 10_value_te | GLM-start LightGBM (residual boosting) + value-level TE | 0.83670 | 0.83826 |
| 11_bank_stack | Nested LR stack of our 8 models | 0.83685 | 0.83822 |
| 11_bank_stack | Nested LR stack of the public OOF super-bank (393 models) | **0.83785** | 0.83878 |
| 11_bank_stack | Bank + our 8 models | 0.83783 | — |
| 12_public_blend | Rank blend of the bank stack with the best public submission (w = 0.10 / 0.25) | — | 0.83953 / 0.83949 |

Findings:
- The signal is mostly additive: Optuna picked depth-3 trees with strong regularization, and no engineered
  feature block improved CV (numeric-as-categorical copies overfit, −0.004).
- The original dataset adds little (+0.00014), unlike many Playground competitions.
- Models are highly correlated (rank correlation ≥ 0.985), so the ensemble gain over the best single model is small (+0.0001).
- The generator writes numbers as text tokens: attrition jumps at exact values (a staircase at each integer of the
  1-10 scores). Nested target encoding of every exact value plus 3-4 leaf trees beats every earlier model.
- Our models add nothing to a stack of the 393 public bank members (−0.00002, a tie).

Run order: `01` → `02` → `03` → `04` (writes `models/feature_set.json`) → `05`–`08` and `10` (any order) → `09` → `11` → `12`.
Notebooks `11` and `12` need the public files below in `data/`.

## Public work used

- OOF super-bank: `kaggle datasets download dariushafshar/s6e12-oof-super-bank -p data/oof_bank --unzip`
  ([dataset](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank); 393 members from 32 public
  banks, licences and authors in its `members.csv`). Only its `.npy`/`.csv` data files are read.
- Best public submission for `12_public_blend`:
  `kaggle kernels output malyshevdanil/s6e12-risk-conditional-attrition-ensemble -p data/public_subs/malyshevdanil --file-pattern "^submission\.csv$"`.
- Ideas behind `10_value_te`: [goodpjw2008's S6E12 series](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83955),
  [Naji's pure LightGBM](https://www.kaggle.com/code/najiama/pure-lightgbm-cv-0-83660-lb-0-83813),
  [megayak's per-value TE + GLM-boosted trees](https://www.kaggle.com/code/megayak/s6e12-per-value-te-glm-boosted-shallow-trees).
