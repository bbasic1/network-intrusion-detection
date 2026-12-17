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
- Probability calibration (Platt, isotonic, temperature scaling) and cost-sensitive decision thresholds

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
tests/        checks for the calibration, cost and dashboard logic
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing Results

1. **Set up the virtual environment and install dependencies:**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\activate
     pip install -r requirements.txt
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

2. **Download the raw datasets** into `data/raw/cicids2017/` and `data/raw/unsw-nb15/` following the exact steps in [`docs/data.md`](docs/data.md).

3. **Run the preprocessing, harmonization, and split pipeline in order:**
   ```bash
   python src/preprocess_cicids2017.py
   python src/preprocess_unsw_nb15.py
   python src/harmonize.py
   python src/splits.py
   ```

4. **Train and evaluate the models** (Logistic Regression, Random Forest, XGBoost, MLP):
   ```bash
   python src/train.py --all --sample-frac 0.1
   ```
   `--sample-frac` sets the share of training rows used (validation and test sets always stay full size).
   Results land in `reports/results/` (`summary.md`, metrics, confusion matrices, PR curves) and
   fitted models in `models/` (not tracked). See [`docs/modeling.md`](docs/modeling.md) for all options.

5. **Explain the tree models with SHAP** (global importance, per-connection explanations, UNSW with vs. without TTL):
   ```bash
   python src/explain.py
   ```
   Results land in `reports/shap/` (`summary.md`, beeswarm/bar plots, waterfall examples).
   See [`docs/explainability.md`](docs/explainability.md).

6. **Run the cross-dataset distribution-shift test** (train on CIC-IDS2017, test on UNSW-NB15 and the reverse):
   ```bash
   python src/shift_test.py
   python src/explain.py --splits cross_cic_to_unsw cross_unsw_to_cic
   ```
   Results land in `reports/shift/` (`summary.md`, metrics, feature-shift analysis).
   See [`docs/shift_test.md`](docs/shift_test.md).

7. **Advanced extension: probability calibration and cost-sensitive thresholds** (uses the saved models, nothing is retrained):
   ```bash
   python tests/test_calibration_costs.py
   python src/extension.py
   ```
   Results land in `reports/extension/` (`summary.md`, reliability diagrams, cost curves, also under distribution shift).
   See [`docs/calibration_costs.md`](docs/calibration_costs.md).

8. **Security dashboard** (alerts, SHAP explanations, shift and calibration results):
   ```bash
   python tests/test_dashboard.py
   streamlit run dashboard/app.py
   ```
   Opens at http://localhost:8501. The flow explorer needs the models and SHAP samples from steps 4, 5 and 7
   on the same machine; the other pages read the committed reports. See [`docs/dashboard.md`](docs/dashboard.md).

## Limitations

Data representativeness, bias, licenses, privacy, and deployment limits are documented in `docs/`. Results come from offline evaluation on public datasets, not from validation in a real network.

## Team

- Bakir Bašić
- Emir Krivdić
