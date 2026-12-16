
# Dataset & Pipeline Limitations

## 1. Synthetic Lab Traffic vs. Production Networks
Both CIC-IDS-2017 and UNSW-NB15 were generated in isolated cyber-range testbeds using automated traffic generators (B-Profile scripts and IXIA PerfectStorm) rather than captured from live enterprise or ISP backbones. Background traffic lacks the full diversity of encrypted modern protocols (HTTP/3, QUIC, modern TLS 1.3 CDNs), noisy misconfigurations, and benign anomalies present in real operational networks.

## 2. Testbed-Topology Artifacts (`sttl`, `dttl`, `ct_state_ttl`)
In UNSW-NB15, Time-To-Live (`sttl`, `dttl`) and `ct_state_ttl` achieve `81.6%–83.9%` single-feature accuracy on their own (e.g., `sttl == 31` occurs in `55,713` normal flows and `0` attack flows). Because TTL reflects router hop counts between attacker VMs and victim subnets in the UNSW testbed rather than intrinsic attack behavior, models trained with TTL features risk learning lab network wiring instead of generalizable intrusion patterns.
SHAP confirms this: TTL carries 44-53% of the binary models' importance, and once it is removed the models switch to TCP round-trip times (`tcprtt`, `synack`, `ackdat`), another proxy for network distance, with little change in F1 (at most 0.02) (see [explainability.md](explainability.md)). In CIC-IDS2017 the initial TCP window (`Bwd/FWD Init Win Bytes`) and `Fwd Seg Size Min` play a similar role as host-OS fingerprints.

## 3. Severe Class Imbalance & Rare Attack Families
Both datasets are heavily skewed toward majority classes (`BENIGN` = `75.4%` in CIC-IDS-2017; `Normal`, `Generic`, and `Exploits` dominate UNSW-NB15), while rare attacks (`Heartbleed`: 11 rows, `Web Attack - SQL Injection`: 13 rows, `Infiltration`: 36 rows, `Worms`: 174 rows) have too few examples for reliable standalone multiclass generalization without merging or heavy class weighting.

## 4. Distributional Shift Across Datasets & Time
Exploratory analysis shows strong covariate shift between the two datasets: in CIC-IDS-2017, attacks have higher median packet counts (`6.0` vs. `2.0` forward packets) than benign flows, whereas in UNSW-NB15, attacks have fewer packets and `0.0 s` median duration (`0.0 s` vs. `0.0539 s` normal). Similarly, `cic_time` tests Thursday–Friday attack families (Web Attacks, Infiltration, Botnet, PortScan, DDoS) that are completely absent from Monday–Wednesday training days, making binary anomaly generalization substantially harder than `cic_random`.
The cross-dataset test quantifies this: on the 10 common features, models trained on one dataset fall from F1-macro 0.85-0.98 in-domain to 0.35-0.39 on the other dataset (target ROC-AUC 0.56-0.61). For 7 of the 10 features the attack/benign relationship is reversed between the datasets, and a classifier separates CIC from UNSW flows with ROC-AUC 1.000 (see [shift_test.md](shift_test.md)).

## 5. Dataset Age (2015 & 2017) & IP/Port Exclusion
Captured in 2015 and 2017, neither dataset reflects contemporary attack vectors (cloud-native exploits, ransomware lateral movement, modern C2 frameworks). Additionally, dropping IP addresses and destination ports prevents IP/port shortcut leakage but blinds flow-only models to payload content and service-specific semantics.

## 6. Privacy & Licensing Constraints
Both datasets are released strictly for academic and research use under their respective university terms (UNB / KU Leuven DistriNet and UNSW Canberra). Raw CSVs and processed Parquet files are excluded from Git tracking via `.gitignore` and must be downloaded directly from the official institutional repositories.
