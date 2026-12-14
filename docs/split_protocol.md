# Train / Validation / Test Split Protocol

All splits are generated deterministically (`SEED = 42`) by `src/splits.py` and stored as NumPy index arrays under `data/processed/splits/<split_name>/`.

## Split Definitions

| Split Name | Dataset | Train / Val / Test Rule | Target (`y`) | What It Tests |
| :--- | :--- | :--- | :--- | :--- |
| `cic_random` | CIC-IDS-2017 | 70% train / 15% val / 15% test, stratified by `y_multi` | `y_multi` (or `y_binary`) | Best-case within-dataset accuracy |
| `unsw_official` | UNSW-NB15 | Official train split minus 15% stratified val; official test split | `y_multi` (or `y_binary`) | Standard benchmark comparison |
| `cic_time` | CIC-IDS-2017 | Mon–Wed train (stratified 15% of Mon–Wed rows as val), Thu–Fri test | `y_binary` only | Generalization to unseen days and new attack types |
| `cross_cic_to_unsw` | Common features | All CIC rows (85% train / 15% val stratified), all UNSW rows as test | `y_binary` only | Cross-dataset generalization (CIC → UNSW) |
| `cross_unsw_to_cic` | Common features | All UNSW rows (85% train / 15% val stratified), all CIC rows as test | `y_binary` only | Cross-dataset generalization (UNSW → CIC) |

## Leakage Controls & Validation Checks
* **Pre-split Deduplication:** Pure-feature duplicates are removed before index assignment so no identical feature vector spans train and test.
* **UNSW Official Overlap Removed:** Official test rows that duplicate official train rows are dropped in preprocessing.
* **`cic_time` Validation:** A last-15%-of-rows validation set would come almost entirely from Wednesday afternoon, after the DoS attacks, and would contain almost no attacks. A stratified 15% of Mon–Wed is used instead, so val has both classes.
* **Index Disjointness:** `load_split()` asserts `train ∩ val = ∅`, `train ∩ test = ∅`, and `val ∩ test = ∅`, and checks that train, val and test each contain both binary classes.
* **Metadata Exclusion:** `load_split()` strips all identifiers, IPs, ports (`Src Port`, `Dst Port`), timestamps, `day`, `official_split`, `dataset`, and label columns from `X`.
* **TTL Ablation Constant:** `src/splits.py` exports `TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]` so UNSW-NB15 models can be evaluated both with and without cyber-range routing TTL features.

## Usage Example
```python
from src.splits import load_split, TTL_FEATURES

# Full split
X_train, y_train, X_val, y_val, X_test, y_test = load_split("cic_random")

# Subsampled training split (10% of train, full val and test)
X_tr, y_tr, X_va, y_va, X_te, y_te = load_split("cic_random", sample_frac=0.1)

# UNSW-NB15 without TTL testbed-topology features
X_tr_u, y_tr_u, X_va_u, y_va_u, X_te_u, y_te_u = load_split("unsw_official")
X_tr_no_ttl = X_tr_u.drop(columns=TTL_FEATURES)