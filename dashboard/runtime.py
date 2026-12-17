"""Live part of the dashboard: saved models, calibrators and the SHAP samples.

Needs files that are not committed (they are on the machine that ran the pipeline):

    models/<split>__<task>__<model>.joblib               src/train.py
    models/<split>__<task>__<model>__calibration.joblib  src/extension.py
    reports/shap/<split>/<task>/<model>/shap_sample.npz  src/explain.py
    reports/shap/<split>/<task>/<model>/shap_sample.parquet
    reports/results/<split>/<task>/<model>/predictions.npz  src/train.py (reliability plot)

The flow explorer works on the SHAP sample: about 1000 test flows per model, stratified by
class, whose SHAP values explain.py already computed. Nothing is recomputed here.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.data import MODELS, RESULTS, SHAP

BENIGN_NAMES = {"BENIGN", "Benign", "Normal"}
EXPLAINED_MODELS = ["xgb", "rf"]


def model_file(split: str, task: str, model: str):
    return MODELS / f"{split}__{task}__{model}.joblib"


def calibration_file(split: str, task: str, model: str):
    return MODELS / f"{split}__{task}__{model}__calibration.joblib"


def sample_dir(split: str, task: str, model: str):
    return SHAP / split / task / model


def explorer_runs() -> list[tuple[str, str, str]]:
    """(split, task, model) for which the explorer has everything it needs."""
    runs = []
    if not SHAP.exists():
        return runs
    for npz in sorted(SHAP.glob("*/*/*/shap_sample.npz")):
        model, task, split = npz.parent.name, npz.parent.parent.name, npz.parent.parent.parent.name
        if (npz.with_suffix(".parquet")).exists() and model_file(split, task, model).exists():
            runs.append((split, task, model))
    return runs


# -- loading -------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model ...")
def load_bundle(split: str, task: str, model: str) -> dict:
    return joblib.load(model_file(split, task, model))


@st.cache_resource(show_spinner=False)
def load_calibration(split: str, task: str, model: str) -> dict | None:
    f = calibration_file(split, task, model)
    return joblib.load(f) if f.exists() else None


@dataclass
class Sample:
    """SHAP sample of one model: n flows, f features, o outputs."""

    values: np.ndarray        # (n, f, o) SHAP values
    base: np.ndarray          # (o,) base values
    raw: pd.DataFrame         # (n, f) feature values as in data/processed
    feature_names: list[str]
    output_names: list[str]
    class_names: list[str]
    test_row: np.ndarray      # position in the split's test set
    y_true: np.ndarray        # encoded, -1 = class the model never saw
    proba: np.ndarray         # (n, K) raw model probabilities
    units: str                # "log-odds" (XGBoost) or "probability" (Random Forest)
    binary: bool


@st.cache_data(show_spinner="Loading SHAP sample ...")
def load_sample(split: str, task: str, model: str) -> Sample:
    d = sample_dir(split, task, model)
    z = np.load(d / "shap_sample.npz", allow_pickle=False)
    raw = pd.read_parquet(d / "shap_sample.parquet").drop(columns=["_test_row"], errors="ignore")
    bundle = load_bundle(split, task, model)
    feature_names = [str(x) for x in z["feature_names"]]
    if all(c in raw.columns for c in feature_names):
        raw = raw[feature_names]
    return Sample(
        values=z["values"], base=z["base"], raw=raw.reset_index(drop=True),
        feature_names=feature_names, output_names=[str(x) for x in z["output_names"]],
        class_names=list(bundle["class_names"]), test_row=z["test_row"], y_true=z["y_true"],
        proba=z["proba"].astype(np.float64), units="probability" if model == "rf" else "log-odds",
        binary=task == "binary",
    )


@st.cache_data(show_spinner=False)
def load_predictions(split: str, task: str, model: str) -> dict | None:
    """Raw test-set probabilities saved by src/train.py (for the reliability diagram)."""
    f = RESULTS / split / task / model / "predictions.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return {"y_true": z["y_true"], "proba": z["proba"].astype(np.float64)}


# -- scores ----------------------------------------------------------------------


def benign_index(class_names: list[str]) -> int:
    for i, c in enumerate(class_names):
        if c in BENIGN_NAMES:
            return i
    return 0


def calibrated(proba: np.ndarray, calib: dict | None, binary: bool) -> np.ndarray:
    """Calibrated class probabilities (n, K). Falls back to the raw ones without a calibrator."""
    if calib is None or calib.get("calibrator") is None:
        return proba
    if binary:
        p = np.clip(calib["calibrator"].transform(proba[:, 1]), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])
    return calib["calibrator"].transform(proba)


def p_attack(P: np.ndarray, class_names: list[str], binary: bool) -> np.ndarray:
    """P(attack): the attack column (binary) or 1 - P(benign) (multiclass)."""
    if binary:
        return P[:, 1]
    return 1.0 - P[:, benign_index(class_names)]


def bayes_threshold(ratio: float) -> float:
    """Alert when calibrated P(attack) >= c_fp / (c_fp + c_fn), with c_fp = 1 and c_fn = ratio."""
    return 1.0 / (1.0 + float(ratio))


def build_queue(s: Sample, calib: dict | None, threshold: float) -> pd.DataFrame:
    """One row per sampled flow, sorted by calibrated P(attack), alerts first."""
    P = calibrated(s.proba, calib, s.binary)
    pa = p_attack(P, s.class_names, s.binary)
    alert = pa >= threshold
    if s.binary:
        pred = np.where(alert, "Attack", "Benign")
    else:
        b = benign_index(s.class_names)
        attack_cols = [k for k in range(len(s.class_names)) if k != b]
        top_attack = np.array(attack_cols)[P[:, attack_cols].argmax(axis=1)]
        pred = np.where(alert, np.array(s.class_names, dtype=object)[top_attack], s.class_names[b])
    truth = np.array([s.class_names[k] if k >= 0 else "unseen class" for k in s.y_true], dtype=object)
    is_attack_true = np.array([t not in BENIGN_NAMES for t in truth])
    df = pd.DataFrame({
        "i": np.arange(len(pa)),
        "flow": [f"#{r}" for r in s.test_row],
        "predicted": pred,
        "p_attack": pa,
        "p_raw": p_attack(s.proba, s.class_names, s.binary),
        "truth": truth,
        "alert": alert,
        "outcome": np.select(
            [alert & is_attack_true, alert & ~is_attack_true, ~alert & is_attack_true],
            ["caught", "false alarm", "missed"], "ok",
        ),
    })
    return df.sort_values(["alert", "p_attack"], ascending=[False, False]).reset_index(drop=True)


def explained_output(s: Sample, i: int, P: np.ndarray) -> int:
    """Which SHAP output explains row i: the attack output (binary) or the predicted class."""
    if s.binary:
        return 0
    return int(P[i].argmax())


def contributions(s: Sample, i: int, j: int, k: int = 8) -> pd.DataFrame:
    """Top-k features by |SHAP| for row i / output j, plus one row for the rest."""
    v = s.values[i, :, j].astype(np.float64)
    order = np.argsort(-np.abs(v))
    top = order[:k]
    rows = [{"feature": s.feature_names[f], "value": s.raw.iloc[i, f] if f < s.raw.shape[1] else np.nan,
             "shap": float(v[f])} for f in top]
    rest = order[k:]
    if len(rest):
        rows.append({"feature": f"{len(rest)} other features", "value": np.nan, "shap": float(v[rest].sum())})
    return pd.DataFrame(rows)


def reliability(split: str, task: str, model: str, calib: dict | None, n_bins: int = 10):
    """Reliability bins (raw and calibrated) on the full test set, or None without predictions."""
    from src.calibration import reliability_bins, top_label

    pred = load_predictions(split, task, model)
    if pred is None:
        return None
    y, P = pred["y_true"], pred["proba"]
    binary = task == "binary"
    Pc = calibrated(P, calib, binary)
    out = []
    for name, Q in (("raw", P), ("calibrated", Pc)):
        if binary:
            yy, pp = y, Q[:, 1]
        else:
            keep = y >= 0
            pp, yy = top_label(y[keep], Q[keep])  # confidence, 1 if the prediction is right
        b = reliability_bins(yy, pp, n_bins=n_bins, strategy="quantile")
        out.append(b.assign(scores=name))
    return pd.concat(out, ignore_index=True).dropna(subset=["mean_pred"])
