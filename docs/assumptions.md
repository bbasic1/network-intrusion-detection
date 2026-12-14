# Preprocessing & Harmonization Assumptions

## 1. Handling of `inf` and `NaN` Rows
* **CIC-IDS-2017:** 5 rows (`0.00024%` of raw rows, all labeled `BENIGN`) contained `inf` values in `Flow Bytes/s` and `Flow Packets/s` due to zero `Flow Duration`. All `inf`/`-inf` values were converted to `NaN` and dropped rather than imputed.
* **UNSW-NB15:** 0 `inf` and 0 `NaN` rows were found after stripping whitespace.
* **Categorical Sentinel Values:** In UNSW-NB15, `service == "-"` (141,321 raw rows) indicates flows without an identified application-layer protocol and is preserved as a valid categorical level. In CIC-IDS-2017, `ICMP Code == -1` and `ICMP Type == -1` denote non-ICMP flows and are retained as valid numeric sentinels.

## 2. Deduplication & Conflicting-Label Rows
* **Pre-split Deduplication:** Exact behavioral duplicates (excluding flow identifiers, IP addresses, ports, timestamps, and metadata columns) were removed before splitting so identical flows cannot appear across both training and test splits (`384,745` duplicates removed in CIC-IDS-2017; `102,452` within-split duplicates removed in UNSW-NB15).
* **UNSW-NB15 Train/Test Overlap:** The official UNSW-NB15 training and testing files share identical flows. After within-split deduplication, every test row whose feature vector also appears in the official training set is dropped (`preprocess_unsw_nb15.py` prints the count), so `unsw_official` never tests on flows seen in training.
* **Conflicting Binary Labels:** Rows with identical behavioral features but opposite `y_binary` labels (`0` vs. `1`) were dropped (`28` rows in CIC-IDS-2017; `470` rows in UNSW-NB15) to avoid contradictory supervision.

## 3. Dropped Columns & Leakage Prevention
* **CIC-IDS-2017:** Dropped `id`, `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Timestamp`, `Attempted Category`, and raw `Label`. `Dst Port` is preserved in `cicids2017_clean.parquet` as metadata for dashboard/error analysis, and is automatically excluded from model features `X` by `load_split()`.
* **UNSW-NB15:** Dropped `id`, raw `label`, and raw `attack_cat` (and `srcip`, `sport`, `dstip`, `dsport`, `stime`, `ltime` if present).
* **Constant & Duplicate Columns:** Checked programmatically in both preprocessing scripts (`0` constant or duplicate columns present in either cleaned dataset).

## 4. Multiclass Label Merging & `- Attempted` Attacks (`CICIDS2017_improved`)
* **Web Attacks:** Merged confirmed web attacks (`Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - SQL Injection`) into `WebAttack` (`104` raw rows).
* **Tiny Real Attack Classes:** Merged `Heartbleed` (`11` raw rows) and `Infiltration` (`36`) into `Other` so stratified `70/15/15` splitting remains well-defined. `Other` contains only real attacks.
* **Treatment of `- Attempted` Labels:** Engelen et al. (2021) relabeled unsuccessful attack attempts with a `- Attempted` suffix. Many of these flows carry no actual attack payload, so they are kept apart from real attacks: all `... - Attempted` labels (web, DoS, Botnet, Patator, Infiltration) are merged into a single `Attempted` class in `y_multi`. In `y_binary` they count as attacks (`1`) by default (`ATTEMPTED_IS_ATTACK = True` in `preprocess_cicids2017.py`); setting it to `False` relabels them as benign (`0`) in both targets.
* **Resulting `y_multi` classes (14):** `BENIGN`, `DoS Hulk`, `DDoS`, `Portscan`, `Infiltration - Portscan`, `DoS GoldenEye`, `FTP-Patator`, `DoS Slowloris`, `SSH-Patator`, `DoS Slowhttptest`, `Botnet`, `WebAttack`, `Other`, `Attempted`.
* **UNSW-NB15 Normalization:** Normalized whitespace and unified `"Backdoors"` into `"Backdoor"` (`10` multiclass labels total).

## 5. Cross-Dataset Feature Mapping & Units (`common_features.parquet`)
* `duration_s`: CIC `Flow Duration` is recorded in microseconds ($\mu\text{s}$) and divided by $10^6$ to match UNSW `dur` in seconds ($\text{s}$).
* `fwd_pkts` / `bwd_pkts`: Mapped from CIC `Total Fwd Packet` / `Total Bwd packets` and UNSW `spkts` / `dpkts`.
* `fwd_bytes` / `bwd_bytes`: In Argus/UNSW-NB15, `sbytes` and `dbytes` count total IP-level bytes including packet headers, whereas CICFlowMeter's `Total Length of Fwd Packet` and `Total Length of Bwd Packet` count payload bytes only. We add `Fwd Header Length` and `Bwd Header Length` on the CIC side so both datasets measure total IP-level bytes consistently.
* `fwd_pkt_len_mean` / `bwd_pkt_len_mean`: Computed on both sides as `fwd_bytes / fwd_pkts` and `bwd_bytes / bwd_pkts` (packet count clipped at 1). CIC's own `Packet Length Mean` columns count payload only while UNSW `smean` / `dmean` include headers, so the native columns are not comparable.
* `bytes_per_s`, `packets_per_s`, `fwd_bwd_byte_ratio`: Computed identically from the harmonized base columns (`duration_s` clipped at $10^{-6}\text{ s}$, and `+ 1.0` denominator smoothing on `fwd_bwd_byte_ratio`) rather than using each tool's native rate/ratio columns.