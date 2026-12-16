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

Run of 16 Dec 2026: all four models, at most 200,000 training rows per direction, thresholds from source
validation data. Numbers are from `reports/shift/summary.md`.

**1. Near-perfect in-domain results do not transfer.** On the 10 common features the models are almost as
good as with the full feature sets (CIC-IDS2017 held-out F1-macro 0.94-0.997, UNSW-NB15 0.72-0.90).
Tested on the other dataset, F1-macro falls to 0.36-0.46 (CIC -> UNSW) and 0.26-0.44 (UNSW -> CIC):

| direction | mean F1-macro in-domain | mean F1-macro cross | trained on target | mean ROC-AUC cross |
|---|---|---|---|---|
| CIC-IDS2017 -> UNSW-NB15 | 0.981 | 0.390 | 0.846 | 0.615 |
| UNSW-NB15 -> CIC-IDS2017 | 0.846 | 0.347 | 0.981 | 0.560 |

**2. The two directions fail in opposite ways.**

- *CIC -> UNSW: almost nothing is flagged.* With the CIC threshold the models catch 5% of UNSW's attacks
  (Random Forest 0.1%, XGBoost 0.7%) at a 4% false-positive rate. The models learned CIC's attack signature,
  above all very large server responses (`bwd_pkt_len_mean`: median 1,966 bytes for CIC attacks vs 130 for
  benign), and UNSW attacks have *smaller* responses than UNSW benign traffic (45 vs 89 bytes).
- *UNSW -> CIC: almost everything is flagged.* The models catch 77% of CIC's attacks but also raise an alarm on
  72% of benign flows (Random Forest 86%). Benign CIC traffic has few packets and low byte counts, which is what
  attacks look like in UNSW.

**3. Re-tuning the threshold does not rescue the models.** Even with a threshold chosen on the target labels,
attack-class F1 only averages 0.650 (CIC -> UNSW) and 0.391 (UNSW -> CIC), not far above the trivial
"flag everything" rule (0.615 and 0.290 at attack rates of 44% and 17%). The mean target ROC-AUC is 0.61 and
0.56. Trained on UNSW, the Random Forest ranks CIC flows *worse than random* (ROC-AUC 0.391) and XGBoost no better
than random (0.499). This is mostly concept shift, not just a shifted score scale: the ranking itself does not
carry over. The exception is the MLP trained on UNSW (ROC-AUC 0.774, re-tuned F1 0.581), which keeps part of it.

**4. The reason is visible in the features.**
- For 7 of the 10 features the attack/benign relationship points the opposite way in the two datasets
  (`fwd_bwd_byte_ratio`, `fwd_pkts`, `fwd_bytes`, `bwd_pkt_len_mean`, `bwd_pkts`, `bytes_per_s`, `bwd_bytes`).
  In CIC-IDS2017 attacks send *more* packets and bytes than benign flows (`fwd_pkts` 8 vs 2); in UNSW-NB15
  they send *fewer* (10 vs 12).
- The distributions barely overlap: Kolmogorov-Smirnov distance up to 0.55 over all rows, and up to 0.89
  between the two datasets' attacks (`bwd_pkt_len_mean`).
- A Random Forest tells CIC flows from UNSW flows with ROC-AUC 1.000 (accuracy 99.5%) on these features. Every
  flow carries a clear "which lab am I from" fingerprint.
- SHAP on the cross models (`reports/shap/cross_*`) agrees. The CIC-trained models rely mostly on
  `bwd_pkt_len_mean` and `bwd_bytes` (about 50% of the importance together), and the UNSW-trained ones on
  `packets_per_s` and `fwd_bytes`. Their false negatives on the target are driven by exactly these features.

**5. Smoother models transfer slightly better.** The MLP has the highest cross ROC-AUC in both directions
(0.672 and 0.774), and Logistic Regression has the best cross F1-macro from CIC (0.465). The tree models, which fit
the source data best in-domain, transfer worst. Still, no model is usable on the other dataset.

**Conclusion.** The models learn what attacks look like *in a particular testbed* (its traffic generators,
attack tools and network layout), not a dataset-independent notion of malicious traffic. Scores reported on a
random split of one dataset (F1 > 0.99 on CIC-IDS2017) say little about performance on a different network.
Deploying such a detector elsewhere would need retraining or adaptation on local traffic. Possible next steps
for the advanced extension are training on both datasets together, per-dataset normalisation of the features,
or few-shot fine-tuning with a small labelled target sample.
