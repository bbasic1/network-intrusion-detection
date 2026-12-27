"""Which attack types do the binary models miss?

Joins the saved test predictions of src/train.py with the attack type of every test row
and writes reports/results/errors_by_type.csv.

    python src/error_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "reports" / "results"
RUNS = {  # results folder -> (dataset, split indices)
    "cic_random": ("cicids2017_clean", "cic_random"),
    "cic_time": ("cicids2017_clean", "cic_time"),
    "unsw_official": ("unsw_nb15_clean", "unsw_official"),
    "unsw_official-nottl": ("unsw_nb15_clean", "unsw_official"),
}
MODELS = ["logreg", "rf", "xgb", "mlp"]


def errors_by_type(run: str, model: str) -> pd.DataFrame:
    dataset, split = RUNS[run]
    df = pd.read_parquet(PROC_DIR / f"{dataset}.parquet", columns=["y_multi", "y_binary"])
    test = df.iloc[np.load(PROC_DIR / "splits" / split / "test.npy")].reset_index(drop=True)
    pred = np.load(RESULTS_DIR / run / "binary" / model / "predictions.npz")
    if not np.array_equal(pred["y_true"], test["y_binary"].to_numpy()):
        raise ValueError(f"{run}/{model}: predictions do not match the current split, rerun src/train.py")
    out = (
        test.assign(flagged=pred["y_pred"])
        .groupby(["y_multi", "y_binary"])["flagged"]
        .agg(n_test="size", flagged="sum")
        .reset_index()
        .rename(columns={"y_multi": "type", "y_binary": "is_attack"})
    )
    out["flagged_share"] = (out["flagged"] / out["n_test"]).round(4)
    out.insert(0, "model", model)
    out.insert(0, "split", run)
    return out


def main() -> None:
    table = pd.concat([errors_by_type(r, m) for r in RUNS for m in MODELS], ignore_index=True)
    path = RESULTS_DIR / "errors_by_type.csv"
    table.to_csv(path, index=False)
    print(f"Saved {len(table)} rows to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
