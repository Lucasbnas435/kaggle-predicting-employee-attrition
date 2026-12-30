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
| 13_stack_v2 | Nested LR stack: bank + 58 members from 6 refreshed banks + own (459) | **0.83797** | 0.83874 |
| 13_stack_v2 | Nested LightGBM stacker on the same members | 0.83751 | — |
| 14_blend_v2 | Rank blend of stack v2 with goodpjw2008's public file (w = 0.05 / 0.10) | — | **0.83956** / 0.83955 |
| 15_stack_v3 | Nested LR, wider C grid, C picked over 3 inner holdouts | 0.83799 | — |
| 15_stack_v3 | Nested non-negative LR (member weights >= 0) | 0.83769 | — |
| 16_blend_v3 | Rank blend of stack v2 with a two-file honest public partner (w = 0.05 / 0.10) | — | 0.83955 / 0.83954 |
| 17_stack_v4 | Nested LR stack over 489 members (banks refreshed 2026-12-26) | **0.83801** | 0.83880 |
| 18_blend_v4 | Rank blend of stack v4 with the two-file partner (w = 0.05 / 0.10) | — | 0.83955 / 0.83955 |
| 19_stack_v5 | Nested LR stack over 493 members (banks refreshed 2026-12-30) | **0.83807** | 0.83884 |
| 20_blend_v5 | Rank blend of stack v5 with the two-file partner (w = 0.05 / 0.10) | — | **0.83956** / **0.83956** |

Findings:
- The signal is mostly additive: Optuna picked depth-3 trees with strong regularization, and no engineered
  feature block improved CV (numeric-as-categorical copies overfit, −0.004).
- The original dataset adds little (+0.00014), unlike many Playground competitions.
- Models are highly correlated (rank correlation ≥ 0.985), so the ensemble gain over the best single model is small (+0.0001).
- The generator writes numbers as text tokens: attrition jumps at exact values (a staircase at each integer of the
  1-10 scores). Nested target encoding of every exact value plus 3-4 leaf trees beats every earlier model.
- Our models add nothing to a stack of the 393 public bank members (−0.00002, a tie).
- Refreshing the public banks (58 new valid members) lifts the nested stack by +0.00012 (5/5 folds); a LightGBM
  stacker is worse than logistic regression (−0.00034).
- Level 2 is saturated: a wider C grid with three inner holdouts ties v2 (+0.00002, 2/5 folds), and constraining
  member weights to be non-negative loses 0.00028 (0/5 folds); the unconstrained stack gives ~45% of the members
  negative weights, and those contrasts between near-identical members carry signal.
- The 2026-12-26 bank refresh (30 new members: manmandeai's MLP/GenTF runs, sarath02003's five models and
  vedant26s's fixed-order GPT-2, AUC 0.83703) lifts the stack to 0.83801 (+0.00004 over v2, 4/5 folds).
- The 2026-12-30 refresh (next2060's updated bank and anshumansingh001's two GAM-offset neural members, AUC
  0.83708 / 0.83717) lifts the stack again to 0.83807 (+0.00006 over v4, 4/5 folds; LB 0.83884).
- Spreading the public partner over two honest files (16) scores the same as one (14) on the public split
  (0.83955 vs 0.83956); it is kept as the less author-dependent choice for the private split.
- Not used on purpose: the newest top public files (NARWHAL, LB 0.84165) infer public-split labels from hundreds
  of public scores, which is not expected to carry over to the private leaderboard.
- Kaggle GPU notebooks were considered but not used: the GPU model families (RealMLP on tokens, generative
  transformers) are already in the banks, and our own members add nothing to the stack.

Run order: `01` → `02` → `03` → `04` (writes `models/feature_set.json`) → `05`–`08` and `10` (any order) → `09` → `11` → `12` → `13` → `14` → `15` → `16` → `17` → `18` → `19` → `20`.
Notebooks `11` and `12` need the public files below in `data/`.

## Public work used

- OOF super-bank: `kaggle datasets download dariushafshar/s6e12-oof-super-bank -p data/oof_bank --unzip`
  ([dataset](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank); 393 members from 32 public
  banks, licences and authors in its `members.csv`). Only its `.npy`/`.csv` data files are read.
- Extra banks for `13_stack_v2` (download commands in that notebook, one folder each under `data/extra_banks/`):
  next2060/s6e12-oof-judge, superduperspacezebra/s6e12-giraffe-pure-oof-bank, lucifer19/golden-signal-s6e12-members,
  goodpjw2008/s6e12-attrition-series-artifacts, amanatar/s6e12-5fold-canonical-oof-bank,
  noir1112/s6e12-attrition-oof-and-test-prediction-bank; for `17_stack_v4` also manmandeai/s6e12-employee-attrition-oof-and-test-predictions,
  sarath02003/s6e12-oof-test-5-diverse-models, vedant26s/s6e12-gpt2-fixed-order-oof (CC BY 4.0) and
  dhananjayk2609/s6e12-attrition-own-members; for `19_stack_v5` also anshumansingh001/s6e12-endgame-r383-r385
  (`r383` folder only). Validation report: `models/extra_banks_report.csv`.
- Public partner for `14_blend_v2`: output of goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83956
  (`data/public_subs_v2/goodpjw2008`); `16_blend_v3` averages it with the malyshevdanil file below.
- Best public submission for `12_public_blend`:
  `kaggle kernels output malyshevdanil/s6e12-risk-conditional-attrition-ensemble -p data/public_subs/malyshevdanil --file-pattern "^submission\.csv$"`.
- Ideas behind `10_value_te`: [goodpjw2008's S6E12 series](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83955),
  [Naji's pure LightGBM](https://www.kaggle.com/code/najiama/pure-lightgbm-cv-0-83660-lb-0-83813),
  [megayak's per-value TE + GLM-boosted trees](https://www.kaggle.com/code/megayak/s6e12-per-value-te-glm-boosted-shallow-trees).
