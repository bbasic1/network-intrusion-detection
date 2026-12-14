from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "unsw-nb15"
OUT_PATH = ROOT / "data" / "processed" / "unsw_nb15_clean.parquet"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1. Load official training and testing sets separately so official_split is preserved
train_df = pd.read_csv(RAW_DIR / "UNSW_NB15_training-set.csv", low_memory=False)
train_df["official_split"] = "train"

test_df = pd.read_csv(RAW_DIR / "UNSW_NB15_testing-set.csv", low_memory=False)
test_df["official_split"] = "test"

df = pd.concat([train_df, test_df], ignore_index=True)
df.columns = df.columns.str.strip()

# 2. Clean attack_cat and build y_binary and y_multi
df["attack_cat"] = (
    df["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor"})
)
df["y_binary"] = df["label"].astype("int32")
df["y_multi"] = df["attack_cat"]

# 3. Replace inf with NaN and drop rows with NaN/inf
num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
df = df.dropna().reset_index(drop=True)

# 4. Drop leakage/identifier columns
drop_cols = [
    "id",
    "srcip",
    "sport",
    "dstip",
    "dsport",
    "stime",
    "ltime",
    "label",
    "attack_cat",
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# 5. Drop constant and exact duplicate columns (fast column-wise check, avoids transpose)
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

# 6. Deduplicate within each official split on behavioral features + binary label
meta_cols = {"official_split", "y_binary", "y_multi"}
feature_cols = [c for c in df.columns if c not in meta_cols]
df = df.drop_duplicates(
    subset=feature_cols + ["official_split", "y_binary"], keep="first"
).reset_index(drop=True)

# 6b. Drop conflicting-label duplicates (same features within a split, opposite y_binary)
conflict_mask = df.duplicated(subset=feature_cols + ["official_split"], keep=False)
if conflict_mask.any():
    print(f"Dropping {int(conflict_mask.sum()):,} rows with conflicting binary labels")
    df = df[~conflict_mask].reset_index(drop=True)

# 6c. Drop official test rows that also appear in the official train set
train_keys = pd.MultiIndex.from_frame(
    df.loc[df["official_split"].eq("train"), feature_cols]
)
is_test = df["official_split"].eq("test")
test_keys = pd.MultiIndex.from_frame(df.loc[is_test, feature_cols])
overlap = np.zeros(len(df), dtype=bool)
overlap[np.where(is_test)[0]] = test_keys.isin(train_keys)
print(f"Dropping {int(overlap.sum()):,} test rows that also appear in the official train set")
df = df[~overlap].reset_index(drop=True)

# 7. Add dataset metadata and downcast numeric columns to float32 / int32
df["dataset"] = "unsw"
for col in df.select_dtypes(include=["float64"]).columns:
    df[col] = df[col].astype("float32")
for col in df.select_dtypes(include=["int64"]).columns:
    df[col] = df[col].astype("int32")

df.to_parquet(OUT_PATH, index=False)
print(f"Saved {OUT_PATH}: {df.shape[0]:,} rows, {df.shape[1]} cols")
print(df.groupby(["official_split", "y_multi"]).size().unstack(0, fill_value=0).to_string())