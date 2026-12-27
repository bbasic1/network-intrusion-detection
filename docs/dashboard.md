# Security dashboard

A Streamlit app that puts the results of steps 2–4 and the advanced extension in front of an
analyst: which flows raise an alert, why the model thinks so, and how much to trust the score.

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Run it from the repo root; it opens at http://localhost:8501. Nothing is trained in the app.

## Pages

| page | what it shows | reads |
|---|---|---|
| Overview | research question, headline numbers, one sentence per finding with a link to its page | `reports/results/summary.csv`, `reports/shift/results.csv`, `reports/extension/*.csv` |
| Flow explorer | alert queue, one flow's calibrated P(attack), a plain-language summary and the SHAP waterfall; cost ratio → threshold; reliability diagram | models, calibrators and SHAP samples (below) |
| Models | test-set comparison of the four models, confusion matrix, per-class scores, global SHAP importance | `reports/results/`, `reports/shap/` |
| Shift test | in-domain vs. cross-dataset F1, score shift vs. concept shift, which features move between the datasets | `reports/shift/` |
| Calibration & cost | ECE / Brier / log loss per calibrator, reliability diagram, cost of each threshold policy by cost ratio | `reports/extension/`, calibrators |

## What the flow explorer needs

These files are not committed (they are large or binary). Run the pipeline, or unpack
`trained-models.zip` from the GitHub Releases page in the repo root:

| file | written by |
|---|---|
| `models/<split>__<task>__<model>.joblib` | `src/train.py` |
| `models/<split>__<task>__<model>__calibration.joblib` | `src/extension.py` |
| `reports/shap/<split>/<task>/<model>/shap_sample.npz` and `.parquet` | `src/explain.py` |
| `reports/results/<split>/<task>/<model>/predictions.npz` (reliability diagram) | `src/train.py` |

Without them the explorer says which command to run; the other pages only need the committed
CSV/JSON files.

The queue is the SHAP sample of `explain.py` (about 1000 test flows per model, stratified by class
with at least 20 per class), so rare attacks are over-represented compared with real traffic. The
metrics above the queue are computed on the full test set (`reports/extension/costs.csv`).

## How an alert is decided

1. The model's score is calibrated with the calibrator `extension.py` picked on the validation
   split (lowest Brier score: Platt, isotonic or prior correction for binary models, temperature
   scaling for multiclass ones; none if the raw score was already best).
2. The analyst sets the cost ratio: one missed attack costs as much as *r* false alarms.
3. A flow is an alert when calibrated P(attack) ≥ 1 / (1 + r), the Bayes-optimal threshold for
   calibrated probabilities (see [calibration_costs.md](calibration_costs.md)). For multiclass
   models P(attack) = 1 − P(benign), and an alert is labelled with the most likely attack class.

## How a flow is explained

The waterfall starts at the SHAP base value (the model's average output), adds the eight features
with the largest |SHAP| for this flow, then the sum of all others, and ends at the model output.
XGBoost explanations are in log-odds, Random Forest explanations in probability, both *before*
calibration, so the last bar is the raw score's margin, not the calibrated probability shown above
it. For multiclass models the explanation is for the predicted class. The sentence above the chart
is built only from these numbers (decision, two strongest features toward the decision, the
strongest one against it).

## Code

```
dashboard/
  app.py            entry point: page config, theme, top navigation
  theme.py          colours, CSS, KPI strip and labels
  data.py           cached loaders for reports/ (CSV, JSON, figures)
  runtime.py        models, calibrators, SHAP samples, alert queue
  charts.py         Altair charts in the dashboard style
  explain_text.py   plain-language summary of one explanation
  views/            one file per page
.streamlit/config.toml   dark theme, fonts
tests/test_dashboard.py  queue, calibration, threshold and text logic
```

`python tests/test_dashboard.py` checks the logic without a browser or saved models.

## Limitations

- The explorer shows test flows from the public datasets, not live traffic; there is no
  packet capture or flow export behind it.
- SHAP is computed for the tree models only (Random Forest, XGBoost).
- Flow ids are positions in the test split; IPs, ports and timestamps were removed before training
  (see [split_protocol.md](split_protocol.md)), so the explorer cannot show them.
