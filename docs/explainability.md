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

## Findings

Run of 16 Dec 2026: 1,000 stratified test rows per model, plus example rows. Numbers are from
`reports/shap/summary.md`. Shares are parts of the total mean |SHAP|.

### CIC-IDS2017

- **Binary: the size of the server's response decides.** Both tree models rank backward (server -> client)
  packet-length statistics highest: `Bwd Packet Length Mean`/`Std`, `Packet Length Std`/`Variance` and
  `Bwd Segment Size Avg`, about 40% of the importance together. Several of these are near-duplicates
  (`Bwd Segment Size Avg` is essentially `Bwd Packet Length Mean`), so they share the credit. This fits the
  dominant attack families (DoS/DDoS, web attacks), which provoke unusual responses. It is also exactly the
  signature that fails to transfer to UNSW-NB15 (see [shift_test.md](shift_test.md)).
- **A host-fingerprint shortcut.** XGBoost's second feature is `Bwd Init Win Bytes` (11%), and in `cic_time`
  `FWD Init Win Bytes` and `Fwd Seg Size Min` also rank in the top 5. The initial TCP window and minimum
  segment size are set by the hosts' operating systems, so they partly identify *which machine* sent the flow
  (attacker vs victim VMs) rather than what it does. The worst false positives are driven by these features
  (`Fwd Seg Size Min`, `SYN Flag Count`, `Bwd Init Win Bytes`).
- **Time split.** `cic_time` uses the same features as `cic_random`. Its lower recall (0.89) is most likely due to the Thursday/Friday
  attack families, whose responses do not look like the Wednesday DoS traffic the model learned from.
- **Multiclass: plausible per-family signals.** The heatmap shows different features per class, most of them
  behavioural. *FTP-/SSH-Patator* (brute force): `Bwd RST Flags`, `PSH Flag Count`, `Down/Up Ratio` (many short
  failed logins). *DoS Slowloris/Slowhttptest*: `Bwd IAT Mean`, `Total TCP Flow Time` (deliberately slow
  connections). *DDoS/DoS Hulk/GoldenEye*: `Bwd Packet Length Max/Mean`. *Infiltration - Portscan*: `RST Flag Count`,
  `Flow IAT Mean`. The most frequent confusion is *BENIGN predicted as Attempted*, driven by forward packet
  length. This is expected: "Attempted" flows are attacks that never delivered a payload, so they look benign.

### UNSW-NB15

- **TTL dominates.** `sttl` is the top feature of both binary models (18% RF, 37% XGBoost). The three TTL
  features together carry 44% (RF) and 53% (XGBoost) of the importance. The confident true negatives are mostly
  `sttl`/`ct_state_ttl` (XGBoost: `sttl` alone -6.5 log-odds), and TTL also drives the worst false positives.
  Beyond TTL the models use connection-count features (`ct_srv_dst`, `ct_dst_src_ltm`), `ackdat` (RF) and `dbytes`
  (XGBoost). The worst missed attacks are pulled towards *Benign* by `ct_srv_src` and `ct_srv_dst`.
- **Without TTL the models find another topology shortcut.** F1-macro changes little (RF 0.804 -> 0.815,
  XGBoost 0.824 -> 0.803). The TCP handshake timings take over: `ackdat` moves from #5 to #1 (RF) and from #20 to #2
  (XGBoost), `tcprtt` from #10 to #2 (RF) and from #15 to #6 (XGBoost), and XGBoost's top feature becomes `dload`.
  `tcprtt`, `synack` and `ackdat` together then carry 34% (RF) and 23% (XGBoost) of the importance.
  Round-trip time, like TTL, measures the *network distance* between attacker and victim subnets in the
  testbed. The worst false positives without TTL are driven by `ackdat` (XGBoost: +1.4 log-odds). Dropping TTL alone
  therefore does not give a "behaviour-only" model. A further ablation would drop the RTT features as well.
- **Multiclass relies less on TTL** (16-19% of importance). Attack families are separated mainly by payload
  size and service: `sbytes`/`smean` (*Generic*, *Worms*, *Backdoor*, *Reconnaissance*), `service` (*Generic*,
  *Shellcode*, *Worms*). These are more plausible behavioural signals. The multiclass F1
  still drops slightly without TTL (RF 0.559 -> 0.543, XGBoost 0.541 -> 0.533), because the confident *Normal*
  predictions rest on `sttl`/`ct_state_ttl`.
  The most frequent confusion is *Normal predicted as Fuzzers*, which matches the binary models' high
  false-positive rate (25-30% for the tree models).

### Overall

SHAP makes the shortcuts visible. On both datasets the strongest features partly encode the testbed (host
TCP settings in CIC-IDS2017; TTL and RTT, i.e. network layout, in UNSW-NB15), next to genuinely behavioural
signals (response sizes, flag patterns, timing). This explains why in-domain scores are so high and why
the models do not transfer to the other dataset.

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
