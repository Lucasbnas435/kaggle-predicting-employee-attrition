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
notebooks/      01_eda.ipynb, 02_baseline.ipynb, ...
models/         model artifacts and OOF/test predictions (not versioned)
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

| Notebook | Model | CV AUC | Public LB |
|---|---|---|---|
| 02_baseline | LightGBM 5-fold (raw features) | 0.83511 | — |
