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
