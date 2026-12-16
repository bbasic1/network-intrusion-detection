"""SHAP explanations for the tree models (Random Forest, XGBoost).

Global explanations (which features matter overall) and local explanations
(why one connection got its prediction), computed with exact TreeSHAP:

- Random Forest: ``shap.TreeExplainer`` (path-dependent). SHAP values are in
  probability units: base value + sum of SHAP values = predicted probability.
- XGBoost: XGBoost's built-in TreeSHAP (``pred_contribs=True``), the same algorithm
  without the extra shap/xgboost version coupling. Values are in log-odds (margin)
  units: base value + sum = raw margin, sigmoid/softmax of it = probability.

Usage (run from the repo root, after src/train.py has saved models/*.joblib):

    # every RF/XGBoost model in models/, 1000 test rows each
    python src/explain.py

    # only some runs
    python src/explain.py --splits unsw_official unsw_official-nottl --tasks binary --models rf

    # rebuild reports/shap/summary.md and the TTL comparison from saved CSVs
    python src/explain.py --summary-only

In code (e.g. the Streamlit dashboard):

    from src.explain import ModelExplainer
    ex = ModelExplainer.from_name("unsw_official", "binary", "xgb")
    ex.top_contributions(X_raw.iloc[[0]])   # table: feature, value, shap
    fig = ex.waterfall(X_raw.iloc[[0]])     # matplotlib figure

Outputs per model, in reports/shap/<split>/<task>/<model>/:
    importance.csv          mean |SHAP| per feature (multiclass: also per class), share of total
    bar.png                 top features by mean |SHAP|
    beeswarm.png            binary: SHAP value per row and feature, coloured by feature value
    importance_by_class.png multiclass: heatmap feature x class
    examples/*.png          waterfall plots of typical / wrong predictions
    examples.csv            which test rows those are
    meta.json               settings, units, base values, run time
    shap_sample.npz/.parquet  SHAP values + raw rows of the sample (for the dashboard; not committed)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import TEXT  # noqa: E402
from src.models import MODEL_LABELS  # noqa: E402
from src.splits import load_split  # noqa: E402

MODELS_DIR = ROOT / "models"
SHAP_DIR = ROOT / "reports" / "shap"
RESULTS_SUMMARY = ROOT / "reports" / "results" / "summary.csv"

TREE_MODELS = ["rf", "xgb"]
TTL_COLOR = "#d03b3b"


# ---------------------------------------------------------------------------
# Loading models and data
# ---------------------------------------------------------------------------


def model_path(split: str, task: str, model: str) -> Path:
    return MODELS_DIR / f"{split}__{task}__{model}.joblib"


def load_bundle(split: str, task: str, model: str) -> dict:
    """Load what src/train.py saved: dict(pipeline, class_names, threshold, features, ...)."""
    path = model_path(split, task, model)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train it first, e.g. "
            f"python src/train.py --split {split.removesuffix('-nottl')} --task {task} --models {model}"
            + (" --drop-ttl" if split.endswith("-nottl") else "")
        )
    return joblib.load(path)


def load_test_set(bundle: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Test rows of the split the model was trained on, and their encoded labels (0..K-1)."""
    base_split = bundle["split"].removesuffix("-nottl")
    target = "y_binary" if bundle["task"] == "binary" else "y_multi"
    *_, X_test, y_test = load_split(base_split, target=target)
    X_test = X_test[bundle["features"]]
    if bundle["task"] == "binary":
        y = y_test.to_numpy().astype(np.int64)
    else:
        lookup = {name: i for i, name in enumerate(bundle["class_names"])}
        y = y_test.astype(str).map(lookup).fillna(-1).to_numpy().astype(np.int64)
    return X_test, y


def available_models() -> list[tuple[str, str, str]]:
    """(split, task, model) for every saved RF/XGBoost model in models/."""
    runs = []
    for f in sorted(MODELS_DIR.glob("*.joblib")):
        parts = f.stem.split("__")
        if len(parts) == 3 and parts[2] in TREE_MODELS:
            runs.append(tuple(parts))
    return runs


def _read_importance(split: str, task: str, model: str) -> pd.DataFrame | None:
    f = SHAP_DIR / split / task / model / "importance.csv"
    return pd.read_csv(f) if f.exists() else None


# ---------------------------------------------------------------------------
# Explainer
# ---------------------------------------------------------------------------


@dataclass
class ShapResult:
    """SHAP values for n rows.

    values: (n, n_features, n_outputs). Binary models have one output (the attack
            class); multiclass models one per class.
    base:   (n_outputs,) expected model output (the starting point of every explanation).
    data:   (n, n_features) feature values as the model saw them (after preprocessing).
    """

    values: np.ndarray
    base: np.ndarray
    data: np.ndarray
    feature_names: list[str]
    output_names: list[str]
    units: str


class ModelExplainer:
    """Exact TreeSHAP for a saved RF or XGBoost pipeline (prep -> clf)."""

    def __init__(self, bundle: dict, n_jobs: int = 1):
        if bundle["model"] not in TREE_MODELS:
            raise ValueError(
                f"SHAP explanations are implemented for {TREE_MODELS}, not '{bundle['model']}'."
            )
        self.bundle = bundle
        self.split = bundle["split"]
        self.task = bundle["task"]
        self.model = bundle["model"]
        self.pipeline = bundle["pipeline"]
        self.prep = self.pipeline.named_steps["prep"]
        self.clf = self.pipeline.named_steps["clf"]
        self.class_names = list(bundle["class_names"])
        self.threshold = bundle.get("threshold")
        self.features = list(bundle["features"])
        # Tree preprocessing is one column in -> one column out, so these are raw column names
        self.feature_names = [str(c) for c in self.prep.get_feature_names_out()]
        self.binary = self.task == "binary"
        self.output_names = ["Attack"] if self.binary else self.class_names
        self.units = "probability" if self.model == "rf" else "log-odds"
        self.n_jobs = n_jobs  # RF only: SHAP for big batches in parallel processes
        self._tree_explainer = None

    @classmethod
    def from_name(cls, split: str, task: str, model: str, n_jobs: int = 1) -> "ModelExplainer":
        return cls(load_bundle(split, task, model), n_jobs=n_jobs)

    # -- predictions -------------------------------------------------------

    def predict_proba(self, X_raw: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X_raw[self.features])

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Class index per row (binary: uses the validation-tuned threshold)."""
        p = self.predict_proba(X_raw)
        if self.binary:
            thr = 0.5 if self.threshold is None else self.threshold
            return (p[:, 1] >= thr).astype(np.int64)
        return p.argmax(axis=1)

    # -- SHAP --------------------------------------------------------------

    def transform(self, X_raw: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.prep.transform(X_raw[self.features]), dtype=np.float32)

    def shap_values(self, X_raw: pd.DataFrame) -> ShapResult:
        Xt = self.transform(X_raw)
        if self.model == "xgb":
            values, base = self._xgb_contribs(Xt)
        else:
            values, base = self._rf_shap(Xt)
        return ShapResult(
            values=values.astype(np.float32),
            base=np.asarray(base, dtype=np.float64).reshape(-1),
            data=Xt,
            feature_names=self.feature_names,
            output_names=self.output_names,
            units=self.units,
        )

    def _rf_shap(self, Xt: np.ndarray):
        import shap

        if self._tree_explainer is None:
            self._tree_explainer = shap.TreeExplainer(self.clf)
        ex = self._tree_explainer
        if self.n_jobs > 1 and len(Xt) >= 100:
            # shap's TreeSHAP holds the GIL, so threads do not help; use processes
            from joblib import Parallel, delayed

            chunks = np.array_split(Xt, self.n_jobs)
            parts = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(ex.shap_values)(c, check_additivity=False) for c in chunks
            )
            sv = np.concatenate(parts, axis=0) if not isinstance(parts[0], list) else [
                np.concatenate([p[k] for p in parts], axis=0) for k in range(len(parts[0]))
            ]
        else:
            sv = ex.shap_values(Xt, check_additivity=False)
        if isinstance(sv, list):  # older shap: one array per class
            sv = np.stack(sv, axis=-1)
        if sv.ndim == 2:
            sv = sv[:, :, None]
        base = np.atleast_1d(np.asarray(ex.expected_value, dtype=np.float64))
        if self.binary:
            sv = sv[:, :, [-1]]
            base = base[[-1]]
        return sv, base

    def _xgb_contribs(self, Xt: np.ndarray):
        import xgboost as xgb

        booster = self.clf.get_booster()
        best = getattr(self.clf, "best_iteration", None)
        it_range = (0, int(best) + 1) if best is not None else (0, 0)
        contrib = booster.predict(xgb.DMatrix(Xt), pred_contribs=True, iteration_range=it_range)
        if contrib.ndim == 2:  # binary: (n, f + 1)
            values, base = contrib[:, :-1, None], contrib[0, -1:]
        else:  # multiclass: (n, K, f + 1)
            values, base = np.transpose(contrib[:, :, :-1], (0, 2, 1)), contrib[0, :, -1]
        return values, base

    # -- one connection ----------------------------------------------------

    def _output_index(self, X_row: pd.DataFrame, output: int | str | None) -> int:
        if self.binary:
            return 0
        if output is None:
            return int(self.predict(X_row)[0])
        if isinstance(output, str):
            return self.class_names.index(output)
        return int(output)

    def top_contributions(
        self, X_row: pd.DataFrame, output: int | str | None = None, k: int | None = 10
    ) -> pd.DataFrame:
        """Why did this row get its prediction? One row in, a ranked table out.

        output: multiclass class (index or name) to explain; default = predicted class.
        Columns: feature, value (raw), shap, direction.
        """
        X_row = X_row.iloc[:1]
        res = self.shap_values(X_row)
        j = self._output_index(X_row, output)
        raw = self._raw_values(X_row)
        df = pd.DataFrame({"feature": self.feature_names, "value": raw[0], "shap": res.values[0, :, j]})
        target = self.output_names[j]
        df["direction"] = np.where(df["shap"] >= 0, f"towards {target}", f"away from {target}")
        df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        return df.head(k) if k else df

    def explanation(self, X_raw: pd.DataFrame, output: int | str | None = None):
        """shap.Explanation for the rows of X_raw (one output), for shap's own plots."""
        import shap

        res = self.shap_values(X_raw)
        j = self._output_index(X_raw.iloc[:1], output)
        return shap.Explanation(
            values=res.values[:, :, j],
            base_values=np.full(len(X_raw), res.base[j]),
            data=self._raw_values(X_raw),
            feature_names=self.feature_names,
        )

    def waterfall(self, X_row: pd.DataFrame, output: int | str | None = None, max_display: int = 12, title: str | None = None):
        """Waterfall plot for one row. Returns the matplotlib Figure."""
        import shap

        X_row = X_row.iloc[:1]
        j = self._output_index(X_row, output)
        exp = self.explanation(X_row, output=j)[0]
        plt.figure()
        shap.plots.waterfall(exp, max_display=max_display, show=False)
        fig = plt.gcf()
        p = self.predict_proba(X_row)[0]
        cls = 1 if self.binary else j
        label = title or (
            f"{MODEL_LABELS[self.model]} | {self.split} | {self.task}: "
            f"P({self.class_names[cls]}) = {p[cls]:.3f}  [SHAP in {self.units}]"
        )
        fig.suptitle(label, x=0.01, ha="left", fontsize=9, color=TEXT)
        fig.set_size_inches(8, 0.42 * min(max_display, len(self.feature_names)) + 1.6)
        fig.tight_layout()
        return fig

    def _raw_values(self, X_raw: pd.DataFrame) -> np.ndarray:
        if all(c in X_raw.columns for c in self.feature_names):
            return X_raw[self.feature_names].to_numpy(dtype=object)
        return self.transform(X_raw).astype(object)
