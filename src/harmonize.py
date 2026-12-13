from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CIC_PATH = ROOT / "data" / "processed" / "cicids2017_clean.parquet"
UNSW_PATH = ROOT / "data" / "processed" / "unsw_nb15_clean.parquet"
OUT_PATH = ROOT / "data" / "processed" / "common_features.parquet"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

cic = pd.read_parquet(CIC_PATH)
unsw = pd.read_parquet(UNSW_PATH)


def build_common_table(
    duration_s: pd.Series,
    fwd_pkts: pd.Series,
    bwd_pkts: pd.Series,
    fwd_bytes: pd.Series,
    bwd_bytes: pd.Series,
    fwd_pkt_len_mean: pd.Series,
    bwd_pkt_len_mean: pd.Series,
    dataset: str,
    y_binary: pd.Series,
) -> pd.DataFrame:
    # Clip duration at 1 microsecond (1e-6 s) so zero-duration flows never produce inf rates
    dur_safe = duration_s.astype("float64").clip(lower=1e-6)
    total_pkts = fwd_pkts.astype("float64") + bwd_pkts.astype("float64")
    total_bytes = fwd_bytes.astype("float64") + bwd_bytes.astype("float64")

    return pd.DataFrame(
        {
            "duration_s": duration_s.astype("float32"),
            "fwd_pkts": fwd_pkts.astype("float32"),
            "bwd_pkts": bwd_pkts.astype("float32"),
            "fwd_bytes": fwd_bytes.astype("float32"),
            "bwd_bytes": bwd_bytes.astype("float32"),
            "fwd_pkt_len_mean": fwd_pkt_len_mean.astype("float32"),
            "bwd_pkt_len_mean": bwd_pkt_len_mean.astype("float32"),
            # Derived features computed identically on both sides from the base columns above
            "bytes_per_s": (total_bytes / dur_safe).astype("float32"),
            "packets_per_s": (total_pkts / dur_safe).astype("float32"),
            "fwd_bwd_byte_ratio": (
                fwd_bytes.astype("float64") / (bwd_bytes.astype("float64") + 1.0)
            ).astype("float32"),
            "dataset": dataset,
            "y_binary": y_binary.astype("int32"),
        }
    )


# 1. CIC-IDS-2017:
# - Flow Duration is in microseconds -> divide by 1e6 for seconds
# - Add Fwd/Bwd Header Length to payload bytes so total bytes match UNSW's IP-level sbytes/dbytes
cic_common = build_common_table(
    duration_s=cic["Flow Duration"] / 1e6,
    fwd_pkts=cic["Total Fwd Packet"],
    bwd_pkts=cic["Total Bwd packets"],
    fwd_bytes=cic["Total Length of Fwd Packet"] + cic["Fwd Header Length"],
    bwd_bytes=cic["Total Length of Bwd Packet"] + cic["Bwd Header Length"],
    fwd_pkt_len_mean=cic["Fwd Packet Length Mean"],
    bwd_pkt_len_mean=cic["Bwd Packet Length Mean"],
    dataset="cic",
    y_binary=cic["y_binary"],
)

# 2. UNSW-NB15:
# - dur is already in seconds
# - sbytes/dbytes already include packet headers
unsw_common = build_common_table(
    duration_s=unsw["dur"],
    fwd_pkts=unsw["spkts"],
    bwd_pkts=unsw["dpkts"],
    fwd_bytes=unsw["sbytes"],
    bwd_bytes=unsw["dbytes"],
    fwd_pkt_len_mean=unsw["smean"],
    bwd_pkt_len_mean=unsw["dmean"],
    dataset="unsw",
    y_binary=unsw["y_binary"],
)

common = pd.concat([cic_common, unsw_common], ignore_index=True)
num_cols = common.select_dtypes(include=["float32", "float64"]).columns
common[num_cols] = (
    common[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
)

common.to_parquet(OUT_PATH, index=False)
print(f"Saved {OUT_PATH}: {common.shape[0]:,} rows, {common.shape[1]} cols")
print(common.groupby(["dataset", "y_binary"]).size().unstack(fill_value=0))