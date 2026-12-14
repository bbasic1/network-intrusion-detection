from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "cicids2017"
OUT_PATH = ROOT / "data" / "processed" / "cicids2017_clean.parquet"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

ATTEMPTED_IS_ATTACK = True

# 1. Load daily files in chronological order and tag with day metadata
dfs = []
for day in DAYS:
    day_files = sorted(
        p for p in RAW_DIR.glob("*.csv") if p.name.lower().startswith(day.lower())
    )
    for f in day_files:
        tmp = pd.read_csv(f, encoding="latin1", low_memory=False)
        tmp.columns = tmp.columns.str.strip()
        tmp["day"] = day
        dfs.append(tmp)

if not dfs:
    raise FileNotFoundError(
        f"No matching CSV files found in {RAW_DIR}. Found: {[p.name for p in RAW_DIR.glob('*')]}"
    )

df = pd.concat(dfs, ignore_index=True)

if "Timestamp" in df.columns:
    df["_ts"] = pd.to_datetime(df["Timestamp"], errors="coerce", format="mixed")
    df["_day_order"] = df["day"].map({d: i for i, d in enumerate(DAYS)})
    df = df.sort_values(["_day_order", "_ts"], kind="stable").drop(
        columns=["_ts", "_day_order"]
    )
    df = df.reset_index(drop=True)

# 2. Clean target labels & build y_binary and y_multi
df["Label"] = (
    df["Label"]
    .astype(str)
    .str.strip()
    .replace(
        {
            "Web Attack  Brute Force": "Web Attack - Brute Force",
            "Web Attack  XSS": "Web Attack - XSS",
            "Web Attack  Sql Injection": "Web Attack - SQL Injection",
        }
    )
)

is_attempted = df["Label"].str.endswith("- Attempted")
is_attack = ~df["Label"].eq("BENIGN")
if not ATTEMPTED_IS_ATTACK:
    is_attack &= ~is_attempted
df["y_binary"] = is_attack.astype("int32")

multi_map = {
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Heartbleed": "Other",
    "Infiltration": "Other",
}
df["y_multi"] = df["Label"].replace(multi_map)
df.loc[is_attempted, "y_multi"] = "Attempted"
if not ATTEMPTED_IS_ATTACK:
    df.loc[is_attempted, "y_multi"] = "BENIGN"

# 3. Replace inf with NaN and drop rows with NaN/inf
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
df = df.dropna().reset_index(drop=True)

# 4. Drop leakage/identifier columns (keep Dst Port as metadata, not a model feature)
drop_cols = [
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Timestamp",
    "Attempted Category",
    "Label",
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# 5. Drop constant and exact duplicate columns (fast column-wise check, avoids 2M-row transpose)
const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
df = df.drop(columns=const_cols)

dup_cols = []
cols = list(df.columns)
for i in range(len(cols)):
    if cols[i] in dup_cols:
        continue
    for j in range(i + 1, len(cols)):
        if (
            cols[j] not in dup_cols
            and df[cols[i]].dtype == df[cols[j]].dtype
            and df[cols[i]].equals(df[cols[j]])
        ):
            dup_cols.append(cols[j])
df = df.drop(columns=dup_cols)

# 6. Deduplicate on pure behavioral features + binary label (excluding metadata)
meta_cols = {"Dst Port", "day", "y_binary", "y_multi"}
feature_cols = [c for c in df.columns if c not in meta_cols]
df = df.drop_duplicates(
    subset=feature_cols + ["y_binary"], keep="first"
).reset_index(drop=True)

# 6b. Drop conflicting-label duplicates (same behavioral features, opposite y_binary)
conflict_mask = df.duplicated(subset=feature_cols, keep=False)
if conflict_mask.any():
    print(f"Dropping {int(conflict_mask.sum()):,} rows with conflicting binary labels")
    df = df[~conflict_mask].reset_index(drop=True)

# 7. Add dataset metadata and downcast numeric columns to float32 / int32
df["dataset"] = "cic"
for col in df.select_dtypes(include=["float64"]).columns:
    df[col] = df[col].astype("float32")
for col in df.select_dtypes(include=["int64"]).columns:
    df[col] = df[col].astype("int32")

df.to_parquet(OUT_PATH, index=False)
print(f"Saved {OUT_PATH}: {df.shape[0]:,} rows, {df.shape[1]} cols")
print(df["y_multi"].value_counts().to_string())