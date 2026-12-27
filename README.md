# Explainable AI for Network Intrusion Detection

Course project for MLST (Machine Learning: Supervised Techniques), 2026/2027.

We train classifiers that label network flows as normal traffic or as an attack, explain their
decisions with SHAP, and check how well they hold up when the network changes. A small Streamlit
dashboard puts the alerts and their explanations in one place.

**Research question:** does a model that works well on one network still work on another time
period or another network?

Short answer: within one dataset the models look almost perfect, but they lean on features that
describe the lab network rather than the attack. On a different network they fall apart.

**Report:** [`docs/report.pdf`](docs/report.pdf)

## Demo

A three-minute walkthrough of the dashboard:

https://github.com/user-attachments/assets/5df6408a-d730-4859-89f8-cf7f06dd938e

## Results at a glance

All numbers are on held-out test sets. Full tables are in [`reports/`](reports/).

| Experiment | What changes | Best model | Result |
|---|---|---|---|
| CIC-IDS2017, random split | nothing (same days, same hosts) | XGBoost | F1-macro 0.999 |
| CIC-IDS2017, time split | test on later days with new attack types | Random Forest / XGBoost | F1-macro 0.965, recall drops to 0.89 |
| UNSW-NB15, official split | different lab network | XGBoost | F1-macro 0.824, false-positive rate 25% |
| CIC-IDS2017 multiclass | attack type, random split | Random Forest | F1-macro 0.958 |
| UNSW-NB15 multiclass | attack type, official split | Random Forest | F1-macro 0.559 |
| Train on CIC, test on UNSW | whole network | all models | F1-macro 0.98 → 0.39, catches 5% of attacks |
| Train on UNSW, test on CIC | whole network | all models | F1-macro 0.85 → 0.35, false-positive rate 72% |

What we learned from the explanations and the extension:

- **The models find shortcuts.** On CIC-IDS2017 they rely on the size of the server's response and
  on the initial TCP window, which partly identifies which machine sent the flow. On UNSW-NB15 the
  three TTL features carry about half of the importance. Removing TTL barely hurts the trees, because
  they switch to round-trip timing features, which are another trace of the network layout.
- **The features themselves shift.** Seven of the ten features shared by both datasets point in the
  opposite direction (attacks have larger values in one dataset and smaller in the other). A
  classifier can tell the two datasets apart with ROC-AUC 1.000.
- **Calibration only helps when nothing shifts.** Probabilities are already well calibrated on the
  random CIC split. Under the time split, the UNSW prior shift or the cross-dataset test, a
  calibrator fitted on validation data does not fix them.
- **Choosing the threshold by cost pays off.** If a missed attack costs as much as 10 false alarms,
  the cost-based threshold on calibrated probabilities beats the usual best-F1 threshold in 88% of
  the runs within one dataset (14 of 16, median cost 17% lower).

## Data

- **CIC-IDS2017**, the corrected version by Engelen et al. (`CICIDS2017_improved`), which fixes
  feature extraction and labelling errors in the original release.
- **UNSW-NB15**, the official training and testing files.

The datasets are not stored in this repository. Download links and exact steps are in
[`docs/data.md`](docs/data.md). Put the files in `data/raw/cicids2017/` and `data/raw/unsw-nb15/`.

Identifiers that leak the label (IP addresses, ports, timestamps, flow IDs) are removed before
training. The splits are described in [`docs/split_protocol.md`](docs/split_protocol.md):

| Split | Train | Test |
|---|---|---|
| `cic_random` | 70% of CIC-IDS2017 (stratified) | 15% of CIC-IDS2017 |
| `cic_time` | Monday to Wednesday | Thursday and Friday |
| `unsw_official` | official UNSW-NB15 training file | official testing file |
| `unsw_official-nottl` | same, without the TTL features | same |
| `cross_cic_to_unsw` / `cross_unsw_to_cic` | one dataset, 10 shared features | the other dataset |

## Methods

- **Models:** Logistic Regression (baseline), Random Forest, XGBoost, MLP.
- **Tasks:** binary (normal vs. attack) and multiclass (attack type), evaluated separately.
- **Metrics:** F1, PR-AUC, ROC-AUC, confusion matrices, false-positive rate.
- **Explanations:** SHAP for the tree models, globally and for single flows.
- **Shift test:** train on one dataset and test on the other, plus a feature-by-feature comparison.
- **Extension:** probability calibration (Platt, isotonic, prior correction, temperature scaling)
  and cost-sensitive alert thresholds.

## Getting started

We use Python 3.12. On Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the pipeline

Run the steps in order from the repository root. Each step writes a `summary.md` next to its
results.

```bash
# 1. preprocess, harmonise and split the data   -> data/processed/
python src/preprocess_cicids2017.py
python src/preprocess_unsw_nb15.py
python src/harmonize.py
python src/splits.py

# 2. train and evaluate all models              -> models/, reports/results/
python src/train.py --split cic_random --sample-frac 0.1
python src/train.py --split cic_time --sample-frac 0.1
python src/train.py --split unsw_official --sample-frac 1
python src/train.py --split unsw_official --drop-ttl --sample-frac 1
python src/error_analysis.py

# 3. SHAP explanations                          -> reports/shap/
python src/explain.py

# 4. cross-dataset shift test                   -> reports/shift/
python src/shift_test.py
python src/explain.py --splits cross_cic_to_unsw cross_unsw_to_cic

# 5. calibration and cost thresholds            -> reports/extension/
python src/extension.py
```

`--sample-frac` sets the share of training rows (validation and test sets always stay full size).
0.1 is enough for CIC-IDS2017 on a laptop. UNSW-NB15 is much smaller, so we trained it with
`--sample-frac 1`. See [`docs/modeling.md`](docs/modeling.md) for all options.

Trained models and SHAP samples are not committed because of their size. The reports and figures are.

### Using our trained models

To skip training, download `trained-models.zip` from
[Releases](https://github.com/bbasic1/network-intrusion-detection/releases) and unpack it in the
repository root. It holds the trained models, their calibrators, the SHAP samples and the test
predictions, which is everything the dashboard needs. The datasets are not included.

```powershell
Expand-Archive trained-models.zip -DestinationPath .
```

On macOS or Linux: `unzip trained-models.zip`.

## Dashboard

```bash
streamlit run dashboard/app.py
```

It opens at http://localhost:8501 and has five pages:

- **Overview:** headline results.
- **Flow explorer:** an alert queue with the calibrated attack probability and a SHAP explanation
  for each flow. A slider sets how many false alarms one missed attack is worth, and the alert
  threshold moves with it.
- **Models:** metrics and confusion matrices for every split and model.
- **Shift test:** the cross-dataset results and the feature comparison.
- **Calibration & cost:** reliability diagrams and cost curves.

The flow explorer needs the models and SHAP samples, either from steps 2, 3 and 5 or from
`trained-models.zip` (see [Using our trained models](#using-our-trained-models)).
The other pages only read the committed reports. More in [`docs/dashboard.md`](docs/dashboard.md).

## Tests

```bash
python tests/test_calibration_costs.py
python tests/test_dashboard.py
```

Both run without pytest and without saved models.

## Repository layout

```
data/        raw and processed data (not tracked)
notebooks/   exploratory analysis of both datasets
src/         preprocessing, training, evaluation, SHAP, shift test, calibration
models/      trained models (not tracked)
reports/     result tables and figures for every step
dashboard/   Streamlit app
docs/        data, splits, methods, findings and limitations
tests/       checks for the calibration, cost and dashboard logic
```

## Documentation

| File | Contents |
|---|---|
| [`docs/data.md`](docs/data.md) | where to get the data and why this version |
| [`docs/split_protocol.md`](docs/split_protocol.md) | how the train, validation and test sets are built |
| [`docs/assumptions.md`](docs/assumptions.md) | assumptions behind the preprocessing |
| [`docs/modeling.md`](docs/modeling.md) | models, training options, saved files |
| [`docs/explainability.md`](docs/explainability.md) | SHAP method and findings |
| [`docs/shift_test.md`](docs/shift_test.md) | cross-dataset test and findings |
| [`docs/calibration_costs.md`](docs/calibration_costs.md) | calibration, cost thresholds and findings |
| [`docs/dashboard.md`](docs/dashboard.md) | dashboard pages and what they need |
| [`docs/limitations.md`](docs/limitations.md) | data, bias, licences, privacy, deployment limits |
| [`docs/literature.md`](docs/literature.md) | sources |

## Limitations

All results come from offline tests on two public lab datasets, not from a real network. Both
datasets were recorded in testbeds with a handful of attacker and victim machines, which is why
the models can learn host and topology shortcuts. Any real deployment would need retraining and
recalibration on local, labelled traffic. Details are in [`docs/limitations.md`](docs/limitations.md).

## Team

- Bakir Bašić
- Emir Krivdić
