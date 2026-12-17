"""Read the tables the pipeline wrote to reports/ (no models needed).

Every loader is cached by Streamlit and returns None (or an empty frame) when the file is
missing, so a page can say which script to run instead of crashing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "results"
SHAP = REPORTS / "shap"
SHIFT = REPORTS / "shift"
EXTENSION = REPORTS / "extension"
MODELS = ROOT / "models"

SPLIT_LABELS = {
    "cic_random": "CIC-IDS2017 · random split",
    "cic_time": "CIC-IDS2017 · time split (Mon–Wed → Thu–Fri)",
    "unsw_official": "UNSW-NB15 · official split",
    "unsw_official-nottl": "UNSW-NB15 · official split, no TTL",
    "cross_cic_to_unsw": "Cross · CIC-IDS2017 → UNSW-NB15",
    "cross_unsw_to_cic": "Cross · UNSW-NB15 → CIC-IDS2017",
}
SPLIT_ORDER = list(SPLIT_LABELS)
MODEL_LABELS = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP"}
MODEL_ORDER = list(MODEL_LABELS)
SHIFT_SETTINGS = {
    "in_domain": "in-domain",
    "target_trained": "trained on target",
    "cross": "cross",
    "cross_retuned": "cross, re-tuned",
}
DIRECTION_SPLIT = {"cic_to_unsw": "cross_cic_to_unsw", "unsw_to_cic": "cross_unsw_to_cic"}


def split_label(split: str) -> str:
    return SPLIT_LABELS.get(split, split)


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def sort_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Order rows by split, then model, the way the report tables do."""
    if df is None or df.empty:
        return df
    key = {}
    if "split" in df:
        key["split"] = lambda s: s.map({k: i for i, k in enumerate(SPLIT_ORDER)}).fillna(99)
    if "model" in df:
        key["model"] = lambda s: s.map({k: i for i, k in enumerate(MODEL_ORDER)}).fillna(99)
    cols = list(key)
    return df.sort_values(cols, key=lambda s: key[s.name](s)).reset_index(drop=True) if cols else df


# -- step 2: models -----------------------------------------------------------


@st.cache_data(show_spinner=False)
def results_summary() -> pd.DataFrame | None:
    return sort_runs(_csv(RESULTS / "summary.csv"))


@st.cache_data(show_spinner=False)
def metrics(split: str, task: str, model: str) -> dict | None:
    return _json(RESULTS / split / task / model / "metrics.json")


@st.cache_data(show_spinner=False)
def confusion(split: str, task: str, model: str) -> pd.DataFrame | None:
    f = RESULTS / split / task / model / "confusion_matrix.csv"
    return pd.read_csv(f, index_col=0) if f.exists() else None


@st.cache_data(show_spinner=False)
def class_report(split: str, task: str, model: str) -> pd.DataFrame | None:
    f = RESULTS / split / task / model / "classification_report.csv"
    return pd.read_csv(f, index_col=0) if f.exists() else None


# -- step 3: SHAP and distribution shift -----------------------------------------


@st.cache_data(show_spinner=False)
def shap_importance(split: str, task: str, model: str) -> pd.DataFrame | None:
    return _csv(SHAP / split / task / model / "importance.csv")


@st.cache_data(show_spinner=False)
def shap_meta(split: str, task: str, model: str) -> dict | None:
    return _json(SHAP / split / task / model / "meta.json")


@st.cache_data(show_spinner=False)
def shift_results() -> pd.DataFrame | None:
    return _csv(SHIFT / "results.csv")


@st.cache_data(show_spinner=False)
def feature_shift() -> pd.DataFrame | None:
    return _csv(SHIFT / "feature_shift.csv")


@st.cache_data(show_spinner=False)
def domain_classifier() -> dict | None:
    return _json(SHIFT / "domain_classifier.json")


# -- advanced extension --------------------------------------------------------


@st.cache_data(show_spinner=False)
def calibration_table() -> pd.DataFrame | None:
    return sort_runs(_csv(EXTENSION / "calibration.csv"))


@st.cache_data(show_spinner=False)
def costs_table() -> pd.DataFrame | None:
    return sort_runs(_csv(EXTENSION / "costs.csv"))


def image(*parts: str) -> Path | None:
    """A figure under reports/, or None if it was not generated."""
    p = REPORTS.joinpath(*parts)
    return p if p.exists() else None


def splits_with_results(task: str | None = None) -> list[str]:
    df = results_summary()
    if df is None:
        return []
    if task:
        df = df[df["task"] == task]
    return [s for s in SPLIT_ORDER if s in set(df["split"])]
