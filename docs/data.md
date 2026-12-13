\# Datasets \& Acquisition Guide



\## Datasets Used



\### 1. CICIDS2017\_improved

\* \*\*Download URL:\*\* https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/

\* \*\*Main Project Webpage (Paper, GitHub \& Tools):\*\* https://intrusion-detection.distrinet-research.be/WTMC2021/

\* \*\*Why This Version Was Chosen:\*\* We also considered using the original (non-improved) CIC-IDS-2017 release, initially thinking it might be noticeably smaller and easier to train on a laptop. However, we decided against laptop-only training, the original dataset is not significantly smaller than the improved release, and `CICIDS2017\_improved` fixes major CICFlowMeter feature-extraction and flow-labeling errors out of the box.



\### 2. UNSW-NB15

\* \*\*Download URL (Full Repository):\*\* https://unsw-my.sharepoint.com/personal/z5025758\_ad\_unsw\_edu\_au/\_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fz5025758%5Fad%5Funsw%5Fedu%5Fau%2FDocuments%2FUNSW%2DNB15%20dataset\&ga=1

\* \*\*Main Project Webpage:\*\* https://research.unsw.edu.au/projects/unsw-nb15-dataset

\* \*\*Why This Version Was Chosen:\*\* We use the official pre-partitioned training and testing CSV files (`UNSW\_NB15\_training-set.csv` and `UNSW\_NB15\_testing-set.csv`) so our results are directly comparable to standard benchmark literature.



\---



\## Exact Download Steps



\### CICIDS2017\_improved

1\. Open https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/

2\. Download `CICIDS2017\_improved.zip`.

3\. Extract the daily CSV files inside the zip into `data/raw/cicids2017/`.



\### UNSW-NB15

1\. Open https://unsw-my.sharepoint.com/personal/z5025758\_ad\_unsw\_edu\_au/\_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fz5025758%5Fad%5Funsw%5Fedu%5Fau%2FDocuments%2FUNSW%2DNB15%20dataset\&ga=1

2\. Open the \*\*"CSV Files"\*\* folder.

3\. Open the \*\*"Training and Testing Sets"\*\* subfolder.

4\. Download `UNSW\_NB15\_training-set.csv` and `UNSW\_NB15\_testing-set.csv`.

5\. Place both files into `data/raw/unsw-nb15/`.



\---



\## Dataset Cards



\### 1. CICIDS2017\_improved

\* \*\*Version Used:\*\* Corrected release by Engelen et al. (2021) (`CICIDS2017\_improved.zip`, 5 daily CSVs: Monday–Friday).

\* \*\*Source \& Paper:\*\* Original capture by the Canadian Institute for Cybersecurity (UNB) (Sharafaldin et al., 2018); corrected feature extraction and labeling by DistriNet Research Group, KU Leuven (Engelen et al., 2021 — https://intrusion-detection.distrinet-research.be/WTMC2021/).

\* \*\*License \& Terms of Use:\*\* Provided freely for academic and research purposes; publications using the dataset must cite both Sharafaldin et al. (2018) and Engelen et al. (2021).

\* \*\*How \& When Generated:\*\* Simulated across a 5-day isolated testbed network (July 3–7, 2017) combining benign user background profiles (B-Profile system) with multi-stage attacks launched from external machines, then re-parsed by DistriNet using a corrected CICFlowMeter pipeline.

\* \*\*Size Before \& After Cleaning:\*\*

&#x20; \* \*\*Raw:\*\* 2,099,976 rows × 91 columns (1,647.72 MB in memory)

&#x20; \* \*\*Cleaned (`data/processed/cicids2017\_clean.parquet`):\*\* 1,715,198 rows × 87 columns (after stripping header whitespace, dropping 5 `BENIGN` rows with `inf` in `Flow Bytes/s` and `Flow Packets/s`, dropping 8 identifier/leakage columns, removing 384,745 pure behavioral duplicates, and dropping 28 rows with conflicting binary labels)

\* \*\*Class Counts:\*\*

&#x20; \* \*\*Binary (`y\_binary`) — Raw:\*\* `0` (Benign): 1,582,566 | `1` (Attack): 517,410

&#x20; \* \*\*Multiclass (`y\_multi` after merging tiny/web classes):\*\* Consolidated 27 raw labels into 13 modeling classes (merging `Web Attack - Brute Force`, `XSS`, and `SQL Injection` into `WebAttack`; attempted web attacks into `WebAttack - Attempted`; and `< 100`-row classes `Heartbleed`, `Infiltration`, `Infiltration - Attempted`, `DoS GoldenEye - Attempted`, `FTP-Patator - Attempted`, and `SSH-Patator - Attempted` into `Other`).

\* \*\*Known Label \& Data Problems:\*\*

&#x20; \* Leading whitespace on raw column names.

&#x20; \* 5 `BENIGN` rows with `Flow Duration == 0` causing `inf` values in `Flow Bytes/s` and `Flow Packets/s`.

&#x20; \* Broken double-space character in raw Web Attack labels (`Web Attack  Brute Force`, `Web Attack  XSS`, `Web Attack  Sql Injection`).

&#x20; \* Severe class imbalance (Monday is 100% benign; rare classes like `Heartbleed` have 11 raw rows and `Web Attack - SQL Injection` have 13 raw rows).

&#x20; \* Includes `- Attempted` labels introduced by Engelen et al. (2021) for unsuccessful attack flows (retained with `y\_binary = 1`).



\---



\### 2. UNSW-NB15

\* \*\*Version Used:\*\* Official pre-partitioned training and testing CSV sets (`UNSW\_NB15\_training-set.csv` and `UNSW\_NB15\_testing-set.csv`).

\* \*\*Source \& Paper:\*\* Cyber Range Lab of the Australian Centre for Cyber Security (ACCS), UNSW Canberra (Moustafa \& Slay, 2015 — https://research.unsw.edu.au/projects/unsw-nb15-dataset).

\* \*\*License \& Terms of Use:\*\* Free for academic and research use; commercial use requires permission from UNSW Canberra, and publications must cite Moustafa \& Slay (2015).

\* \*\*How \& When Generated:\*\* Generated in 2015 using the IXIA PerfectStorm traffic generator to blend modern normal network traffic with 9 synthetic attack families (`Fuzzers`, `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`), with 49 flow features extracted via Argus and Bro-IDS.

\* \*\*Size Before \& After Cleaning:\*\*

&#x20; \* \*\*Raw (Combined Train + Test):\*\* 257,673 rows × 45 columns (175,341 official train + 82,332 official test; 92.23 MB in memory)

&#x20; \* \*\*Cleaned (`data/processed/unsw\_nb15\_clean.parquet`):\*\* 154,751 rows × 46 columns (after stripping whitespace, normalizing `Backdoors` → `Backdoor`, dropping `id` and raw target columns, deduplicating 102,452 exact duplicates within official splits, and dropping 470 rows with conflicting binary labels)

\* \*\*Class Counts (Raw):\*\*

&#x20; \* \*\*Binary (`y\_binary`):\*\* `0` (Normal): 93,000 | `1` (Attack): 164,673

&#x20; \* \*\*Multiclass (`y\_multi`):\*\* `Normal`: 93,000 | `Generic`: 58,871 | `Exploits`: 44,525 | `Fuzzers`: 24,246 | `DoS`: 16,353 | `Reconnaissance`: 13,987 | `Analysis`: 2,677 | `Backdoor`: 2,329 | `Shellcode`: 1,511 | `Worms`: 174

\* \*\*Known Label \& Data Problems:\*\*

&#x20; \* `service` contains `"-"` in 141,321 raw rows (54.85%), denoting flows without an identified application-layer protocol (preserved as a valid categorical level).

&#x20; \* `Backdoor` vs. `Backdoors` naming inconsistency across raw files.

&#x20; \* 102,452 within-split duplicate rows (masked by unique `id` values) and 470 rows with identical features but opposite binary labels.

&#x20; \* \*\*Testbed-topology artifacts:\*\* `sttl`, `dttl`, and `ct\_state\_ttl` achieve 81.6%–83.9% single-feature accuracy due to cyber-range subnet routing hop differences rather than intrinsic attack behavior (flagged for ablation).

