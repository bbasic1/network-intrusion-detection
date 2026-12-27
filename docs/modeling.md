# Modelling and evaluation

Step 2 of the project: train four model families on the fixed splits from `src/splits.py`
and evaluate them on the binary task (benign vs. attack) and the multiclass task (attack type)
separately.

## Code

| File | Purpose |
|---|---|
| `src/models.py` | Preprocessing and classifier for each model family, returned as one scikit-learn `Pipeline` |
| `src/evaluate.py` | Metrics (F1, PR-AUC, ROC-AUC, FPR, confusion matrix) and plots |
| `src/train.py` | Command-line entry point: loads a split, trains, evaluates, saves everything |
| `src/report.py` | Collects all runs into `reports/results/summary.md` and comparison plots |
| `src/error_analysis.py` | Share of flagged flows per attack type for the binary models, in `reports/results/errors_by_type.csv` |

## Running

```bash
# standard grid: cic_random (binary + multiclass), unsw_official (binary + multiclass), cic_time (binary)
python src/train.py --all --sample-frac 0.1

# one split, one task, some models
python src/train.py --split cic_random --task multiclass --models rf xgb --sample-frac 0.2

# UNSW-NB15 without the TTL features flagged in the EDA (results saved as "unsw_official-nottl")
python src/train.py --split unsw_official --drop-ttl

# rebuild the summary table and plots only
python src/report.py
```

| Option | Default | Meaning |
|---|---|---|
| `--split` | | `cic_random`, `unsw_official`, `cic_time`, `cross_cic_to_unsw`, `cross_unsw_to_cic` |
| `--task` | `both` | `binary`, `multiclass` or `both` (time and cross-dataset splits are binary only) |
| `--all` | | run the standard grid above |
| `--models` | all four | any of `logreg rf xgb mlp` |
| `--sample-frac` | `0.1` | share of **training** rows used, stratified by the target; `1` uses all |
| `--min-per-class` | `200` | when sampling, each class keeps at least this many training rows (or all it has) |
| `--n-jobs` | CPU cores − 1 | parallel workers for Random Forest and XGBoost |
| `--class-weight` | `balanced` | `balanced` weights every class equally in the loss; `none` turns it off |
| `--drop-ttl` | off | drop `sttl`, `dttl`, `ct_state_ttl` |
| `--no-save-models` | off | skip writing `models/*.joblib` |

Validation and test sets are never sampled, so numbers stay comparable across sample sizes.
Rerunning the same split/task/model replaces its row in `summary.csv`.

## Models

All models use seed 42 and the same class balancing (sample weights inversely proportional to
class frequency), so differences come from the model family, not from the treatment of imbalance.

| Model | Preprocessing | Main settings |
|---|---|---|
| Logistic Regression (baseline) | median impute, `arcsinh` (signed log for heavy-tailed byte/packet/rate features), standardise; one-hot for categoricals | L2, C = 1, lbfgs |
| Random Forest | median impute; ordinal codes for categoricals | 200 trees, `min_samples_leaf=2`, `max_features="sqrt"` |
| XGBoost | as Random Forest | up to 500 rounds, depth 8, learning rate 0.1, subsample 0.8, early stopping (30 rounds) on the validation set |
| MLP | as Logistic Regression | 128-64 ReLU, Adam, batch 512, early stopping on 10 % of the training rows |

Preprocessing is fitted on the training rows only. Categorical columns (UNSW `proto`, `service`,
`state`) are detected from their dtype; one-hot encoding groups levels below 0.1 % frequency
into one "infrequent" column. Features are cast to `float32`.

## Evaluation

- **Binary:** the decision threshold on P(attack) is chosen to maximise F1 on the validation set and then
  applied to the test set. The metrics at the default threshold 0.5 are saved as well (`test_at_0.5`).
  Reported: F1 for the attack class, macro and weighted F1, precision, recall, false-positive rate,
  PR-AUC (average precision) and ROC-AUC.
- **Multiclass:** prediction = most probable class. Reported: macro and weighted F1, macro and
  weighted PR-AUC (one-vs-rest average precision), balanced accuracy, accuracy, and a per-class report.
- Macro F1 and PR-AUC are the headline metrics, because accuracy is dominated by the benign class.

## Outputs

```
reports/results/summary.csv, summary.md          one row per split/task/model
reports/results/binary_comparison.png             F1-macro and PR-AUC per split and model
reports/results/multiclass_comparison.png
reports/results/<split>/binary/pr_curves.png      all models on one precision-recall plot
reports/results/<split>/<task>/<model>/
    metrics.json                                  validation and test metrics, timings, threshold
    confusion_matrix.csv / .png                   test set; plot is row-normalised (recall per class)
    classification_report.csv                     multiclass only: per-class precision/recall/F1/PR-AUC
    predictions.npz                               test labels, predictions, probabilities (not committed)
models/<split>__<task>__<model>.joblib            not committed
```

Each `.joblib` file holds a dict with the fitted `pipeline`, `class_names`, the binary `threshold`,
the input `features` (column order), and the split, task and model names. Load it with:

```python
import joblib
bundle = joblib.load("models/cic_random__binary__xgb.joblib")
proba = bundle["pipeline"].predict_proba(X[bundle["features"]])
feature_names = bundle["pipeline"][0].get_feature_names_out()  # names after preprocessing (for SHAP)
```

## Runtime notes

Training sizes for `cic_random` at `--sample-frac 0.1` are about 120,000 rows. In a benchmark on 3 cores with
120,000 rows, 78 features and 14 classes, Logistic Regression took about 20 s, the MLP about 10 s, Random Forest
about 40 s and XGBoost up to about 3.5 minutes (multiclass is the slowest; early stopping usually ends it sooner).
Expect roughly 20 to 40 minutes for the full grid at 0.1 on a laptop. Peak memory comes from loading the processed parquet file (CIC-IDS2017 about
1.7 million rows), so 8 GB of RAM is the practical minimum. Increase `--sample-frac` for final results
if time allows, and report the fraction used.
