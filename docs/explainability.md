# Explainability (SHAP)

`src/explain.py` explains the Random Forest and XGBoost models saved by `src/train.py`
(and by `src/shift_test.py`) with SHAP (SHapley Additive exPlanations; Lundberg & Lee, 2017;
TreeSHAP: Lundberg et al., 2020).

## What SHAP gives us

For one prediction, SHAP splits the model output into a contribution per feature:

    model output = base value + SHAP(feature 1) + ... + SHAP(feature n)

The base value is the average output over the training data. A positive SHAP value pushes
the prediction towards the explained class (e.g. *Attack*), a negative one away from it.
Averaging |SHAP| over many rows gives a global importance ranking that, unlike impurity-based
importance, is consistent across models and not biased towards high-cardinality features.

## Method

| | Random Forest | XGBoost |
|---|---|---|
| Algorithm | exact TreeSHAP, path-dependent (`shap.TreeExplainer`) | exact TreeSHAP built into XGBoost (`pred_contribs=True`) |
| Units | probability (base + sum = P(class)) | log-odds / margin (sigmoid or softmax of base + sum = P(class)) |
| Binary task | explains the *Attack* probability | explains the *Attack* margin |
| Multiclass | one set of SHAP values per class | one set per class |

Because the units differ, compare the two models by **share of total importance and rank**,
not by raw SHAP values. The additivity property was checked: base + sum of SHAP values
reproduces the model output to within 1e-6.

SHAP values are computed on a **stratified sample of each test set** (`--n-samples`, default
1000, with at least `--min-per-class` = 20 rows per true class so rare attacks are represented),
plus a few hand-picked rows: the most confident true positive / true negative and the worst
false positive / false negative (binary), or the most confident correct row per class and the most
frequent confusion (multiclass). Exact TreeSHAP on a Random Forest is the slow step; it runs in
parallel processes (`--n-jobs`).

Features are explained as the model sees them after preprocessing. For trees that is the raw
value (median-imputed) and, for UNSW's categorical columns (`proto`, `service`, `state`), an
ordinal code; waterfall plots show the original category.

## Outputs

`reports/shap/<split>/<task>/<model>/`:

- `importance.csv` - mean |SHAP| per feature, its share of the total and rank (multiclass: also per class)
- `bar.png` - top 20 features; TTL features in red
- `beeswarm.png` (binary) - every sampled row as a dot: position = SHAP value, colour = feature value
- `importance_by_class.png` (multiclass) - feature x class heatmap of mean |SHAP|
- `examples/*.png`, `examples.csv` - waterfall plots of single connections
- `meta.json` - sample size, units, base values, run time
- `shap_sample.npz` / `.parquet` - SHAP values and raw rows of the sample, for the dashboard (not tracked)

`reports/shap/summary.md` collects the top-10 features of every model and the TTL comparison
(`reports/shap/ttl_comparison/`).

## TTL ablation

EDA showed that UNSW-NB15's `sttl`, `dttl` and `ct_state_ttl` nearly separate the classes on their
own, because TTL reflects the testbed's routing rather than attack behaviour
(see [limitations.md](limitations.md)). `src/train.py --drop-ttl` trains the same models without them.
`explain.py` compares the two runs: how much of the importance the TTL features carry, which features
take over without them, and whether those replacements are plausible behaviour (packet counts,
connection state, duration) or another dataset artefact.

## Use in the dashboard

```python
from src.explain import ModelExplainer

ex = ModelExplainer.from_name("unsw_official", "binary", "xgb")
p = ex.predict_proba(X_raw)                     # raw feature table, as in data/processed
table = ex.top_contributions(X_raw.iloc[[i]])   # feature, value, shap, direction
fig = ex.waterfall(X_raw.iloc[[i]])             # matplotlib figure -> st.pyplot(fig)
```

For multiclass models `output=` selects the class to explain (default: the predicted class).

## Caveats

- SHAP explains the **model**, not the network: a high SHAP value for `sttl` means the model relies on
  it, not that TTL causes attacks.
- Path-dependent TreeSHAP follows the training data's feature dependence; strongly correlated
  features (e.g. packet and byte counts) can share or swap credit.
- Only tree models are explained. Logistic Regression can be read from its coefficients; the MLP would
  need KernelSHAP/DeepSHAP, which is far slower and approximate.
