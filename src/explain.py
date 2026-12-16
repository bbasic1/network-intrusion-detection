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

import argparse
import os
import sys
import time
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

from src.evaluate import GRID, MODEL_COLORS, TEXT, TEXT_2, save_json  # noqa: E402
from src.models import MODEL_LABELS  # noqa: E402
from src.splits import TTL_FEATURES, load_split  # noqa: E402

MODELS_DIR = ROOT / "models"
SHAP_DIR = ROOT / "reports" / "shap"
RESULTS_SUMMARY = ROOT / "reports" / "results" / "summary.csv"
SHIFT_RESULTS = ROOT / "reports" / "shift" / "results.csv"
SHIFT_DIRECTIONS = {"cross_cic_to_unsw": "cic_to_unsw", "cross_unsw_to_cic": "unsw_to_cic"}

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


# ---------------------------------------------------------------------------
# Global explanations for one model
# ---------------------------------------------------------------------------


def _style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def importance_table(res: ShapResult) -> pd.DataFrame:
    """mean |SHAP| per feature (and per class for multiclass), sorted, with share of total."""
    mean_abs = np.abs(res.values).mean(axis=0)  # (f, K)
    df = pd.DataFrame({"feature": res.feature_names})
    if mean_abs.shape[1] > 1:
        for k, name in enumerate(res.output_names):
            df[f"class:{name}"] = mean_abs[:, k]
    df.insert(1, "mean_abs_shap", mean_abs.sum(axis=1))
    df.insert(2, "share", df["mean_abs_shap"] / df["mean_abs_shap"].sum())
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def plot_bar(imp: pd.DataFrame, title: str, units: str, out_path: Path, top: int = 20) -> None:
    sub = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(sub) + 1.2))
    colors = [TTL_COLOR if f in TTL_FEATURES else "#257de0" for f in sub["feature"]]
    ax.barh(sub["feature"], sub["mean_abs_shap"], color=colors)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT)
    ax.set_xlabel(f"mean |SHAP| ({units})", color=TEXT_2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_beeswarm(res: ShapResult, title: str, out_path: Path, max_display: int = 20) -> None:
    import shap

    exp = shap.Explanation(
        values=res.values[:, :, 0],
        base_values=np.full(len(res.values), res.base[0]),
        data=res.data,
        feature_names=res.feature_names,
    )
    plt.figure()
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 0.32 * max_display + 1.8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_class_heatmap(imp: pd.DataFrame, class_names: list[str], title: str, units: str, out_path: Path, top: int = 20) -> None:
    sub = imp.head(top)
    mat = sub[[f"class:{c}" for c in class_names]].to_numpy()
    fig, ax = plt.subplots(figsize=(0.45 * len(class_names) + 4, 0.3 * len(sub) + 2))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(sub)), sub["feature"], fontsize=7, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"mean |SHAP| ({units})", color=TEXT_2, fontsize=8)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def pick_examples(ex: ModelExplainer, y_true: np.ndarray, proba: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Test rows worth showing: confident hits and the worst mistakes."""
    picks = []

    def add(kind, mask, score, output=None, largest=True):
        idx = np.flatnonzero(mask)
        if len(idx):
            i = idx[np.argmax(score[idx])] if largest else idx[np.argmin(score[idx])]
            picks.append({"kind": kind, "test_row": int(i), "output": output})

    if ex.binary:
        p = proba[:, 1]
        add("true_positive", (y_true == 1) & (y_pred == 1), p)
        add("true_negative", (y_true == 0) & (y_pred == 0), p, largest=False)
        add("false_positive", (y_true == 0) & (y_pred == 1), p)
        add("false_negative", (y_true == 1) & (y_pred == 0), p, largest=False)
    else:
        for k, name in enumerate(ex.class_names):
            add(f"correct_{name}", (y_true == k) & (y_pred == k), proba[:, k], output=k)
        wrong = (y_true >= 0) & (y_true != y_pred)
        if wrong.any():
            pairs = pd.Series(list(zip(y_true[wrong], y_pred[wrong]))).value_counts()
            t, pr = pairs.index[0]
            add(f"confused_{ex.class_names[t]}_as_{ex.class_names[pr]}",
                (y_true == t) & (y_pred == pr), proba[:, pr], output=int(pr))
    return picks


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def sample_rows(y: np.ndarray, n: int, min_per_class: int, seed: int = 42) -> np.ndarray:
    """Stratified sample of row positions: about n rows, at least min_per_class per class."""
    rng = np.random.default_rng(seed)
    frac = min(1.0, n / max(len(y), 1))
    keep = []
    for k in np.unique(y):
        pos = np.flatnonzero(y == k)
        m = min(len(pos), max(int(round(frac * len(pos))), min_per_class))
        keep.append(rng.choice(pos, size=m, replace=False))
    return np.sort(np.concatenate(keep))


def explain_model(
    split: str, task: str, model: str, n_samples: int, min_per_class: int,
    n_jobs: int = 1, save_sample: bool = True,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    ex = ModelExplainer.from_name(split, task, model, n_jobs=n_jobs)
    X_test, y_test = load_test_set(ex.bundle)
    out = SHAP_DIR / split / task / model
    (out / "examples").mkdir(parents=True, exist_ok=True)
    name = f"{MODEL_LABELS[model]} | {split} | {task}"
    print(f"\n=== SHAP {name}: {len(X_test):,} test rows ===", flush=True)

    # predictions on the whole test set, to find interesting examples
    proba = ex.predict_proba(X_test)
    y_pred = ex.predict(X_test)
    examples = pick_examples(ex, y_test, proba, y_pred)

    idx = sample_rows(y_test, n_samples, min_per_class)
    idx = np.union1d(idx, [e["test_row"] for e in examples]).astype(np.int64)
    X_s = X_test.iloc[idx].reset_index(drop=True)

    t = time.perf_counter()
    res = ex.shap_values(X_s)
    shap_s = time.perf_counter() - t
    print(f"SHAP for {len(idx):,} rows in {shap_s:.1f}s", flush=True)

    imp = importance_table(res)
    imp.to_csv(out / "importance.csv", index=False)
    plot_bar(imp, f"{name}: global importance", ex.units, out / "bar.png")
    if ex.binary:
        plot_beeswarm(res, f"{name}: SHAP for 'Attack' ({ex.units})", out / "beeswarm.png")
    else:
        plot_class_heatmap(imp, ex.class_names, f"{name}: importance per class", ex.units,
                           out / "importance_by_class.png")

    # local explanations for the picked examples
    pos_in_sample = {int(r): i for i, r in enumerate(idx)}
    ex_rows = []
    for e in examples:
        i = pos_in_sample[e["test_row"]]
        row = X_s.iloc[[i]]
        j = 0 if ex.binary else e["output"]
        true_name = ex.class_names[y_test[e["test_row"]]] if y_test[e["test_row"]] >= 0 else "?"
        pred_name = ex.class_names[y_pred[e["test_row"]]]
        fig = ex.waterfall(
            row, output=j,
            title=f"{name} | {e['kind']}: true {true_name}, predicted {pred_name} "
                  f"(explaining '{ex.output_names[j]}', SHAP in {ex.units})",
        )
        fig.savefig(out / "examples" / f"{_safe(e['kind'])}.png", dpi=150)
        plt.close(fig)
        top = np.argsort(-np.abs(res.values[i, :, j]))[:3]
        ex_rows.append({
            **e, "true": true_name, "predicted": pred_name,
            "p_predicted": float(proba[e["test_row"], y_pred[e["test_row"]]]),
            "top_features": "; ".join(f"{res.feature_names[f]} ({res.values[i, f, j]:+.3f})" for f in top),
        })
    pd.DataFrame(ex_rows).to_csv(out / "examples.csv", index=False)

    if save_sample:
        np.savez_compressed(
            out / "shap_sample.npz", values=res.values, base=res.base, data=res.data,
            feature_names=np.array(res.feature_names), output_names=np.array(res.output_names),
            test_row=idx, y_true=y_test[idx], y_pred=y_pred[idx], proba=proba[idx].astype(np.float32),
        )
        X_s.assign(_test_row=idx).to_parquet(out / "shap_sample.parquet", index=False)

    save_json({
        "split": split, "task": task, "model": model,
        "units": ex.units, "base_values": dict(zip(res.output_names, res.base.round(6).tolist())),
        "n_test": len(X_test), "n_explained": int(len(idx)), "min_per_class": min_per_class,
        "shap_seconds": round(shap_s, 1), "total_seconds": round(time.perf_counter() - t0, 1),
        "top10": imp["feature"].head(10).tolist(),
    }, out / "meta.json")
    print(f"top 5: {', '.join(imp['feature'].head(5))}", flush=True)
    return imp


# ---------------------------------------------------------------------------
# TTL ablation: what does the model use instead of TTL?
# ---------------------------------------------------------------------------



def ttl_comparison(task: str, model: str, top: int = 15) -> dict | None:
    """Compare SHAP importance of unsw_official with and without the TTL features."""
    a = _read_importance("unsw_official", task, model)
    b = _read_importance("unsw_official-nottl", task, model)
    if a is None or b is None:
        return None

    out = SHAP_DIR / "ttl_comparison"
    out.mkdir(parents=True, exist_ok=True)
    m = a[["feature", "rank", "share"]].merge(
        b[["feature", "rank", "share"]], on="feature", how="outer", suffixes=("_ttl", "_nottl")
    )
    m["rank_gain"] = m["rank_ttl"] - m["rank_nottl"]  # positive = more important without TTL
    m = m.sort_values("rank_nottl", na_position="last").reset_index(drop=True)
    m.to_csv(out / f"{task}_{model}.csv", index=False)

    ttl_share = float(a.loc[a["feature"].isin(TTL_FEATURES), "share"].sum())
    ttl_ranks = a.loc[a["feature"].isin(TTL_FEATURES), ["feature", "rank"]]
    risers = m[(m["rank_nottl"] <= top) & m["rank_ttl"].notna()].nlargest(5, "rank_gain")

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * top + 1.6))
    for ax, df, label in [(axes[0], a, "with TTL"), (axes[1], b, "without TTL")]:
        sub = df.head(top).iloc[::-1]
        colors = [TTL_COLOR if f in TTL_FEATURES else MODEL_COLORS[model] for f in sub["feature"]]
        ax.barh(sub["feature"], 100 * sub["share"], color=colors)
        ax.tick_params(axis="y", labelsize=8, colors=TEXT)
        ax.set_xlabel("share of total mean |SHAP| (%)", color=TEXT_2)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        _style(ax)
    fig.suptitle(
        f"{MODEL_LABELS[model]} | UNSW-NB15 | {task}: TTL features (red) carry {ttl_share:.0%} of the importance",
        x=0.01, ha="left", fontsize=11, color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / f"{task}_{model}.png", dpi=150)
    plt.close(fig)

    return {
        "task": task, "model": model, "ttl_share": ttl_share,
        "ttl_ranks": ", ".join(f"{r.feature} #{int(r.rank)}" for r in ttl_ranks.itertuples()),
        "top5_nottl": ", ".join(b["feature"].head(5)),
        "risers": ", ".join(f"{r.feature} (#{int(r.rank_ttl)} -> #{int(r.rank_nottl)})" for r in risers.itertuples()),
        "png": f"ttl_comparison/{task}_{model}.png",
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _f1(split: str, task: str, model: str) -> str:
    """Test F1-macro of a run: reports/results for normal splits, reports/shift for cross splits."""
    if split in SHIFT_DIRECTIONS:
        if not SHIFT_RESULTS.exists():
            return ""
        df = pd.read_csv(SHIFT_RESULTS)
        row = df[(df["direction"] == SHIFT_DIRECTIONS[split]) & (df["model"] == model)
                 & (df["setting"] == "cross")]
        return f"{row['f1_macro'].iloc[0]:.4f} on target" if len(row) else ""
    if not RESULTS_SUMMARY.exists():
        return ""
    df = pd.read_csv(RESULTS_SUMMARY)
    row = df[(df["split"] == split) & (df["task"] == task) & (df["model"] == model)]
    return f"{row['f1_macro'].iloc[0]:.4f}" if len(row) else ""


def build_summary(top: int = 10) -> None:
    runs = sorted(
        {tuple(p.relative_to(SHAP_DIR).parts[:3]) for p in SHAP_DIR.glob("*/*/*/importance.csv")}
    )
    if not runs:
        print("No SHAP results yet.")
        return

    lines = [
        "# SHAP explanations",
        "",
        "Generated by `src/explain.py`. Exact TreeSHAP on a stratified sample of each test set "
        "(plus the example rows). Importance = mean |SHAP| over the sample; *share* = that "
        "feature's part of the total. Random Forest SHAP values are in probability units, "
        "XGBoost in log-odds, so compare **shares and ranks** between the two, not raw values.",
        "",
    ]

    by_split_task: dict[tuple[str, str], list[str]] = {}
    for split, task, model in runs:
        by_split_task.setdefault((split, task), []).append(model)

    for (split, task), models in by_split_task.items():
        lines += [f"## {split} | {task}", ""]
        tables = {}
        for m in models:
            imp = _read_importance(split, task, m).head(top)
            tables[m] = [f"{r.feature} ({r.share:.0%})" for r in imp.itertuples()]
        header = "| rank | " + " | ".join(f"{MODEL_LABELS[m]} (F1-macro {_f1(split, task, m)})" for m in models) + " |"
        lines += [header, "|---|" + "---|" * len(models)]
        for i in range(top):
            cells = [tables[m][i] if i < len(tables[m]) else "" for m in models]
            lines.append(f"| {i + 1} | " + " | ".join(cells) + " |")
        lines.append("")
        for m in models:
            img = "beeswarm.png" if task == "binary" else "importance_by_class.png"
            lines.append(f"![{m} {split} {task}]({split}/{task}/{m}/{img})")
            exf = SHAP_DIR / split / task / m / "examples.csv"
            if exf.exists():
                exs = pd.read_csv(exf)
                lines += ["", f"{MODEL_LABELS[m]} examples (waterfalls in `{split}/{task}/{m}/examples/`):", ""]
                for r in exs.itertuples():
                    lines.append(f"- **{r.kind}** (true {r.true}, predicted {r.predicted}, p={r.p_predicted:.3f}): {r.top_features}")
            lines.append("")

    comps = [c for t in ["binary", "multiclass"] for m in TREE_MODELS if (c := ttl_comparison(t, m))]
    if comps:
        lines += [
            "## UNSW-NB15 with vs. without TTL features",
            "",
            "Does removing `sttl`/`dttl`/`ct_state_ttl` make the model rely on behaviour, "
            "or does it find another shortcut? *Risers* are features that move up most in the ranking without TTL.",
            "",
            "| task | model | F1-macro with TTL | F1-macro without | TTL share of importance | TTL ranks | top 5 without TTL | biggest risers |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in comps:
            lines.append(
                f"| {c['task']} | {MODEL_LABELS[c['model']]} | {_f1('unsw_official', c['task'], c['model'])} "
                f"| {_f1('unsw_official-nottl', c['task'], c['model'])} | {c['ttl_share']:.0%} | {c['ttl_ranks']} "
                f"| {c['top5_nottl']} | {c['risers']} |"
            )
        lines.append("")
        lines += [f"![TTL {c['task']} {c['model']}]({c['png']})" for c in comps]
        lines.append("")

    (SHAP_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary: {SHAP_DIR / 'summary.md'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_n_jobs() -> int:
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", help="only these splits (e.g. unsw_official unsw_official-nottl)")
    p.add_argument("--tasks", nargs="+", choices=["binary", "multiclass"])
    p.add_argument("--models", nargs="+", choices=TREE_MODELS, default=TREE_MODELS)
    p.add_argument("--n-samples", type=int, default=1000,
                   help="test rows to explain per model (default 1000; RF is the slow one)")
    p.add_argument("--min-per-class", type=int, default=20,
                   help="at least this many sampled rows per true class")
    p.add_argument("--n-jobs", type=int, default=default_n_jobs(),
                   help="parallel processes for Random Forest SHAP (default: up to 4; each holds a copy of the model)")
    p.add_argument("--no-sample-files", action="store_true",
                   help="do not write shap_sample.npz/.parquet (used by the dashboard)")
    p.add_argument("--summary-only", action="store_true",
                   help="only rebuild summary.md and the TTL comparison from saved CSVs")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.summary_only:
        runs = [
            r for r in available_models()
            if (not args.splits or r[0] in args.splits)
            and (not args.tasks or r[1] in args.tasks)
            and r[2] in args.models
        ]
        if not runs:
            print("No matching RF/XGBoost models in models/. Run src/train.py first.")
            return
        print(f"Explaining {len(runs)} models: " + ", ".join("__".join(r) for r in runs))
        for split, task, model in runs:
            explain_model(split, task, model, args.n_samples, args.min_per_class,
                          n_jobs=args.n_jobs, save_sample=not args.no_sample_files)
    build_summary()


if __name__ == "__main__":
    main()
