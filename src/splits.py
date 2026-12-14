from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
SPLITS_DIR = PROC_DIR / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]

LEAKAGE_OR_META_COLS = {
    "id",
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Timestamp",
    "Attempted Category",
    "Label",
    "srcip",
    "sport",
    "dstip",
    "dsport",
    "stime",
    "ltime",
    "label",
    "attack_cat",
    "dataset",
    "day",
    "official_split",
    "y_binary",
    "y_multi",
}


def _save_indices(
    name: str, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    out_dir = SPLITS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train.npy", np.asarray(train_idx, dtype=np.int64))
    np.save(out_dir / "val.npy", np.asarray(val_idx, dtype=np.int64))
    np.save(out_dir / "test.npy", np.asarray(test_idx, dtype=np.int64))


def generate_all_splits() -> None:
    cic = pd.read_parquet(PROC_DIR / "cicids2017_clean.parquet")
    unsw = pd.read_parquet(PROC_DIR / "unsw_nb15_clean.parquet")
    common = pd.read_parquet(PROC_DIR / "common_features.parquet")

    # 1. cic_random: 70% train / 15% val / 15% test stratified by y_multi
    cic_idx = np.arange(len(cic))
    tr_idx, temp_idx = train_test_split(
        cic_idx, test_size=0.30, random_state=SEED, stratify=cic["y_multi"]
    )
    va_idx, te_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=cic.iloc[temp_idx]["y_multi"],
    )
    _save_indices("cic_random", tr_idx, va_idx, te_idx)

    # 2. unsw_official: official train minus 15% val (stratified by y_multi), official test
    unsw_train_all = np.where(unsw["official_split"].eq("train"))[0]
    unsw_test = np.where(unsw["official_split"].eq("test"))[0]
    u_tr, u_va = train_test_split(
        unsw_train_all,
        test_size=0.15,
        random_state=SEED,
        stratify=unsw.iloc[unsw_train_all]["y_multi"],
    )
    _save_indices("unsw_official", u_tr, u_va, unsw_test)

    # 3. cic_time: Mon-Wed train (last 15% of Mon-Wed rows as val), Thu-Fri test (binary only)
    mon_wed = np.where(cic["day"].isin(["Monday", "Tuesday", "Wednesday"]))[0]
    thu_fri = np.where(cic["day"].isin(["Thursday", "Friday"]))[0]
    cut = int(len(mon_wed) * 0.85)
    t_tr, t_va = mon_wed[:cut], mon_wed[cut:]
    _save_indices("cic_time", t_tr, t_va, thu_fri)

    # 4. cross_cic_to_unsw: all CIC (85% train / 15% val stratified by y_binary), all UNSW test
    c_cic = np.where(common["dataset"].eq("cic"))[0]
    c_unsw = np.where(common["dataset"].eq("unsw"))[0]
    c2u_tr, c2u_va = train_test_split(
        c_cic,
        test_size=0.15,
        random_state=SEED,
        stratify=common.iloc[c_cic]["y_binary"],
    )
    _save_indices("cross_cic_to_unsw", c2u_tr, c2u_va, c_unsw)

    # 5. cross_unsw_to_cic: all UNSW (85% train / 15% val stratified by y_binary), all CIC test
    u2c_tr, u2c_va = train_test_split(
        c_unsw,
        test_size=0.15,
        random_state=SEED,
        stratify=common.iloc[c_unsw]["y_binary"],
    )
    _save_indices("cross_unsw_to_cic", u2c_tr, u2c_va, c_cic)

    summary = {}
    for split_name in [
        "cic_random",
        "unsw_official",
        "cic_time",
        "cross_cic_to_unsw",
        "cross_unsw_to_cic",
    ]:
        X_tr, y_tr, X_va, y_va, X_te, y_te = load_split(split_name)
        is_binary = y_tr.dtype != object
        summary[split_name] = {
            "train_rows": int(len(y_tr)),
            "val_rows": int(len(y_va)),
            "test_rows": int(len(y_te)),
            "train_attack_rate": round(
                float((y_tr == 1).mean())
                if is_binary
                else float((y_tr != "BENIGN").mean()),
                4,
            ),
            "test_attack_rate": round(
                float((y_te == 1).mean())
                if is_binary
                else float((y_te != "BENIGN").mean()),
                4,
            ),
        }

    (SPLITS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved all splits to", SPLITS_DIR)
    print(json.dumps(summary, indent=2))


def load_split(name: str, sample_frac: float | None = None, target: str | None = None):
    """
    Returns X_train, y_train, X_val, y_val, X_test, y_test for a given split name.
    sample_frac subsamples ONLY the training set (stratified); val and test stay full size.
    """
    valid_splits = {
        "cic_random",
        "unsw_official",
        "cic_time",
        "cross_cic_to_unsw",
        "cross_unsw_to_cic",
    }
    if name not in valid_splits:
        raise ValueError(
            f"Unknown split '{name}'. Expected one of {sorted(valid_splits)}"
        )

    if name in {"cic_random", "cic_time"}:
        df = pd.read_parquet(PROC_DIR / "cicids2017_clean.parquet")
        default_target = "y_multi" if name == "cic_random" else "y_binary"
    elif name == "unsw_official":
        df = pd.read_parquet(PROC_DIR / "unsw_nb15_clean.parquet")
        default_target = "y_multi"
    else:
        df = pd.read_parquet(PROC_DIR / "common_features.parquet")
        default_target = "y_binary"

    y_col = target or default_target
    if (
        name in {"cic_time", "cross_cic_to_unsw", "cross_unsw_to_cic"}
        and y_col != "y_binary"
    ):
        raise ValueError(
            f"Split '{name}' only supports binary classification ('y_binary')."
        )

    split_path = SPLITS_DIR / name
    train_idx = np.load(split_path / "train.npy")
    val_idx = np.load(split_path / "val.npy")
    test_idx = np.load(split_path / "test.npy")

    # Sanity check 1: disjoint splits
    assert (
        len(np.intersect1d(train_idx, test_idx)) == 0
    ), f"Leakage: train & test overlap in {name}"
    assert (
        len(np.intersect1d(train_idx, val_idx)) == 0
    ), f"Leakage: train & val overlap in {name}"
    assert (
        len(np.intersect1d(val_idx, test_idx)) == 0
    ), f"Leakage: val & test overlap in {name}"

    if sample_frac is not None:
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError("sample_frac must be in (0.0, 1.0].")
        if sample_frac < 1.0:
            train_idx, _ = train_test_split(
                train_idx,
                train_size=sample_frac,
                random_state=SEED,
                stratify=df.iloc[train_idx][y_col],
            )

    feature_cols = [c for c in df.columns if c not in LEAKAGE_OR_META_COLS]

    # Sanity check 2: zero identifier, IP, port, timestamp, or label columns in X
    assert LEAKAGE_OR_META_COLS.isdisjoint(
        feature_cols
    ), f"Forbidden columns in X for {name}"

    # Sanity check 3: both binary classes present in train and test
    assert (
        df.iloc[train_idx]["y_binary"].nunique() == 2
    ), f"Train split missing a binary class in {name}"
    assert (
        df.iloc[test_idx]["y_binary"].nunique() == 2
    ), f"Test split missing a binary class in {name}"

    X_train = df.iloc[train_idx][feature_cols].reset_index(drop=True)
    y_train = df.iloc[train_idx][y_col].reset_index(drop=True)
    X_val = df.iloc[val_idx][feature_cols].reset_index(drop=True)
    y_val = df.iloc[val_idx][y_col].reset_index(drop=True)
    X_test = df.iloc[test_idx][feature_cols].reset_index(drop=True)
    y_test = df.iloc[test_idx][y_col].reset_index(drop=True)

    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    generate_all_splits()