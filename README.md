# Predicting Employee Attrition — Kaggle Playground Series S6E12

Solução para a competição [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12/overview).

- **Objetivo:** prever a probabilidade de `attrition` (`Yes`/`No`) de cada funcionário.
- **Métrica:** ROC AUC.
- **Submissão:** `id,attrition` com probabilidades em [0, 1].
- **Prazo final:** 31/12/2026, 23:59 UTC.

Detalhes da competição em [`docs/overview.md`](docs/overview.md) e [`docs/data.md`](docs/data.md).

## Estrutura

```
data/           train.csv, test.csv, sample_submission.csv (não versionados)
docs/           descrição da competição e dos dados
notebooks/      01_eda.ipynb, 02_baseline.ipynb, ...
models/         artefatos de modelos e predições OOF (não versionados)
submissions/    arquivos de submissão gerados (não versionados)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt   # lightgbm fixado em 4.6.0 (4.7.0 quebra no Windows)
python -m ipykernel install --user --name attrition
```

Dados: baixe em https://www.kaggle.com/competitions/playground-series-s6e12/data e coloque em `data/`,
ou use a CLI: `kaggle competitions download -c playground-series-s6e12 -p data` e descompacte.

## Experimentos

| Notebook | Modelo | CV AUC | LB público |
|---|---|---|---|
| 02_baseline | LightGBM 5-fold (features brutas) | 0.83511 | — |
