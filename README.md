# Explainable AI for Network Intrusion Detection

MLST project (2026/2027). Classify network flows, detect intrusions, and explain the model's decisions.

## Research question

Does the model generalize across time periods and network environments?

## Task

- **Binary:** normal vs. attack
- **Multiclass:** attack type

Both tasks are evaluated separately.

## Data

- CIC-IDS2017
- UNSW-NB15

Datasets are not stored in this repo (see `data/raw/` in `.gitignore`). Download them yourself and place them in `data/raw/`.

## Methods

- Baseline: Logistic Regression
- Random Forest, XGBoost, MLP
- Explanations: SHAP (global and per-prediction)

## Evaluation

- F1, PR-AUC, confusion matrix
- Distribution shift: train on one dataset or time period, test on another

## Project structure

```
data/         raw and processed data (not tracked)
notebooks/    exploratory analysis
src/          pipeline, training, evaluation
models/       trained models
reports/      figures, tables, error analysis
dashboard/    security dashboard with alerts and explanations
docs/         literature, assumptions, split protocol
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing results

Coming soon: the exact commands will be added once the pipeline is finished.

## Limitations

Data representativeness, bias, licenses, privacy, and deployment limits are documented in `docs/`. Results come from offline evaluation on public datasets, not from validation in a real network.

## Team

- Bakir Bašić
- Emir Krivdić
