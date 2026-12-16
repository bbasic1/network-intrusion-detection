# Cross-dataset distribution-shift test

Do the models learn *what an attack looks like*, or *what this dataset looks like*?
`src/shift_test.py` trains on one dataset and tests on the other.

## Setup

- **Features:** the 10 harmonised flow features from `src/harmonize.py`
  (`duration_s`, `fwd_pkts`, `bwd_pkts`, `fwd_bytes`, `bwd_bytes`, `fwd_pkt_len_mean`,
  `bwd_pkt_len_mean`, `bytes_per_s`, `packets_per_s`, `fwd_bwd_byte_ratio`), defined identically
  on both datasets (bytes include headers on both sides).
- **Task:** binary (benign vs attack); the attack families of the two datasets do not match.
- **Directions:** `cross_cic_to_unsw` (train CIC-IDS2017, test all of UNSW-NB15) and
  `cross_unsw_to_cic` (the reverse), split by `src/splits.py`.
- **Models:** the same four as in [modeling.md](modeling.md), same hyperparameters, balanced class weights.
- **Training size:** at most `--max-train` rows (default 200,000, stratified).

## Evaluation settings

| setting | test data | threshold |
|---|---|---|
| in-domain | 15% of the source dataset, held out before training | from source validation |
| trained on target | held-out rows of the target, model trained on the target (the other direction's in-domain run) | from its own validation |
| cross | the whole target dataset | from source validation (realistic: no target labels) |
| cross, re-tuned | the whole target dataset | best F1 on the target itself (optimistic upper bound) |

Comparing *cross* with *trained on target* shows the cost of the shift on the same test distribution.
Comparing *cross* with *cross, re-tuned* separates two failure modes:

1. **score shift** - the model still ranks attacks above benign flows, but the scores move,
   so the old threshold is wrong (ROC-AUC stays high, re-tuning helps);
2. **concept shift** - the ranking itself breaks (ROC-AUC near or below 0.5, re-tuning cannot help).

Note that the attack rate differs between the datasets, so F1 values are not directly comparable to the
in-domain ones; `summary.md` therefore also reports the F1 of the trivial "everything is an attack" rule.

## Diagnostics

- `feature_shift.csv` / `feature_distributions.png`: per-feature medians by dataset and class,
  Kolmogorov-Smirnov distance between the datasets (all rows, benign only, attacks only), and
  whether attacks lie *above or below* benign traffic in each dataset. A feature whose direction
  flips (e.g. attacks have more packets than benign flows in one dataset and fewer in the other)
  turns a learned rule upside down.
- `domain_classifier.json`: a Random Forest trained to tell CIC rows from UNSW rows on the same
  features. ROC-AUC close to 1 means the datasets occupy different regions of feature space.
- SHAP on the cross models (`python src/explain.py --splits cross_cic_to_unsw cross_unsw_to_cic`)
  shows which features a model relies on when it fails on the other dataset.

## Results

`reports/shift/summary.md` (generated) holds all numbers and a short automatic summary per direction.
The interpretation for the report is in the section below.

### Findings

_To be filled in from the final run._
