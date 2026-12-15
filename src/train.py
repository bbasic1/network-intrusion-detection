"""Train and evaluate LogReg, Random Forest, XGBoost and MLP on the fixed splits.

Examples (run from the repo root):

    # one split / task, all four models, 10% of the training rows
    python src/train.py --split cic_random --task binary --sample-frac 0.1

    # the standard experiment grid (5 split/task combinations x 4 models)
    python src/train.py --all --sample-frac 0.1

    # only some models
    python src/train.py --split unsw_official --task multiclass --models rf xgb

    # UNSW without the suspicious TTL features (ablation)
    python src/train.py --split unsw_official --task binary --drop-ttl

Outputs:
    models/<split>__<task>__<model>.joblib          fitted pipeline + metadata (not committed)
    reports/results/<split>/<task>/<model>/          metrics.json, confusion matrix (csv/png),
                                                     classification_report.csv, predictions.npz
    reports/results/<split>/<task>/pr_curves.png     binary tasks: all models on one plot
    reports/results/summary.csv / summary.md         one row per run (see src/report.py)

Only the training rows are sampled (stratified). Validation and test sets stay full size,
so results are comparable across sample sizes.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import (  # noqa: E402
    best_f1_threshold,
    binary_metrics,
    multiclass_metrics,
    plot_confusion,
    save_json,
)
from src.models import MODEL_LABELS, MODEL_NAMES, SEED, fit_model  # noqa: E402
from src.splits import TTL_FEATURES, load_split  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "results"

BINARY_ONLY_SPLITS = {"cic_time", "cross_cic_to_unsw", "cross_unsw_to_cic"}
ALL_SPLITS = ["cic_random", "unsw_official", "cic_time", "cross_cic_to_unsw", "cross_unsw_to_cic"]

# The standard grid for step 2. The cross-dataset splits belong to the shift test.
DEFAULT_GRID = [
    ("cic_random", "binary"),
    ("cic_random", "multiclass"),
    ("unsw_official", "binary"),
    ("unsw_official", "multiclass"),
    ("cic_time", "binary"),
]

BENIGN_NAMES = {"BENIGN", "Normal"}


def default_n_jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def stratified_sample(
    y: pd.Series, frac: float, min_per_class: int, seed: int = SEED
) -> np.ndarray:
    """Positions of a stratified sample of ``y``.

    Each class keeps ``frac`` of its rows, but at least ``min_per_class`` rows
    (or all of them, if it has fewer), so tiny attack classes do not vanish.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for _, pos in pd.Series(np.arange(len(y)), index=y.values).groupby(level=0):
        pos = pos.to_numpy()
        n = min(len(pos), max(int(round(frac * len(pos))), min_per_class))
        keep.append(rng.choice(pos, size=n, replace=False))
    return np.sort(np.concatenate(keep))


def encode_labels(y_train, y_val, y_test, task: str):
    """Map labels to 0..K-1. Returns encoded arrays and the class names."""
    if task == "binary":
        classes = [0, 1]
        names = ["Benign", "Attack"]
    else:
        seen = set(pd.unique(y_train))
        missing = (set(pd.unique(y_val)) | set(pd.unique(y_test))) - seen
        if missing:
            raise ValueError(
                f"Classes {sorted(missing)} occur in val/test but not in train. "
                "Increase --sample-frac or --min-per-class."
            )
        # benign class first, then alphabetical
        classes = sorted(seen, key=lambda c: (c not in BENIGN_NAMES, str(c)))
        names = [str(c) for c in classes]
    lookup = {c: i for i, c in enumerate(classes)}
    enc = [np.asarray(pd.Series(y).map(lookup), dtype=np.int64) for y in (y_train, y_val, y_test)]
    return (*enc, names)


def load_data(split: str, task: str, sample_frac: float, min_per_class: int, drop_ttl: bool):
    target = "y_binary" if task == "binary" else "y_multi"
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_split(split, sample_frac=None, target=target)

    if sample_frac < 1.0:
        idx = stratified_sample(y_tr, sample_frac, min_per_class)
        X_tr = X_tr.iloc[idx].reset_index(drop=True)
        y_tr = y_tr.iloc[idx].reset_index(drop=True)

    if drop_ttl:
        cols = [c for c in TTL_FEATURES if c in X_tr.columns]
        X_tr, X_va, X_te = (X.drop(columns=cols) for X in (X_tr, X_va, X_te))

    # keep memory low: float64 -> float32, int64 -> int32
    for X in (X_tr, X_va, X_te):
        for c in X.select_dtypes(include=["float64"]).columns:
            X[c] = X[c].astype(np.float32)
        for c in X.select_dtypes(include=["int64"]).columns:
            X[c] = X[c].astype(np.int32)

    return X_tr, y_tr, X_va, y_va, X_te, y_te


def run_experiment(
    split: str,
    task: str,
    models: list[str],
    sample_frac: float,
    min_per_class: int,
    n_jobs: int,
    class_weight: str,
    drop_ttl: bool,
    save_models: bool,
) -> list[dict]:
    if task == "multiclass" and split in BINARY_ONLY_SPLITS:
        raise ValueError(f"Split '{split}' supports only the binary task.")

    run_name = split + ("-nottl" if drop_ttl else "")
    print(f"\n=== {run_name} | {task} | train sample {sample_frac:g} ===", flush=True)

    t0 = time.perf_counter()
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_data(
        split, task, sample_frac, min_per_class, drop_ttl
    )
    ytr, yva, yte, class_names = encode_labels(y_tr, y_va, y_te, task)
    print(
        f"loaded in {time.perf_counter() - t0:.1f}s: train {len(X_tr):,} | val {len(X_va):,} "
        f"| test {len(X_te):,} rows, {X_tr.shape[1]} features, {len(class_names)} classes",
        flush=True,
    )

    out_root = RESULTS_DIR / run_name / task
    rows = []
    for model_name in models:
        out_dir = out_root / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"-> {MODEL_LABELS[model_name]} ...", end=" ", flush=True)

        t = time.perf_counter()
        pipe = fit_model(
            model_name, X_tr, ytr, X_va, yva,
            n_classes=len(class_names), n_jobs=n_jobs, class_weight=class_weight,
        )
        train_s = time.perf_counter() - t

        t = time.perf_counter()
        p_val = pipe.predict_proba(X_va).astype(np.float32)
        p_test = pipe.predict_proba(X_te).astype(np.float32)
        predict_s = time.perf_counter() - t

        info = {
            "split": run_name,
            "task": task,
            "model": model_name,
            "sample_frac": sample_frac,
            "class_weight": class_weight,
            "n_train": len(X_tr),
            "n_val": len(X_va),
            "n_test": len(X_te),
            "n_features": X_tr.shape[1],
            "train_seconds": round(train_s, 1),
            "predict_seconds": round(predict_s, 1),
        }
        if model_name == "xgb" and getattr(pipe[-1], "best_iteration", None) is not None:
            info["xgb_best_iteration"] = int(pipe[-1].best_iteration)

        if task == "binary":
            thr = best_f1_threshold(yva, p_val[:, 1])
            val = binary_metrics(yva, p_val[:, 1], thr)
            test = binary_metrics(yte, p_test[:, 1], thr)
            test_05 = binary_metrics(yte, p_test[:, 1], 0.5)
            y_pred = (p_test[:, 1] >= thr).astype(int)
            metrics = {**info, "val": val, "test": test, "test_at_0.5": test_05}
            summary_metrics = {
                "threshold": thr,
                "f1_attack": test["f1_attack"],
                "f1_macro": test["f1_macro"],
                "f1_weighted": test["f1_weighted"],
                "pr_auc": test["pr_auc"],
                "roc_auc": test["roc_auc"],
                "precision_attack": test["precision_attack"],
                "recall_attack": test["recall_attack"],
                "false_positive_rate": test["false_positive_rate"],
                "f1_attack_at_0.5": test_05["f1_attack"],
                "val_f1_macro": val["f1_macro"],
            }
            pd.DataFrame(
                [[test["tn"], test["fp"]], [test["fn"], test["tp"]]],
                index=["true_" + n for n in class_names],
                columns=["pred_" + n for n in class_names],
            ).to_csv(out_dir / "confusion_matrix.csv")
            cm = np.array([[test["tn"], test["fp"]], [test["fn"], test["tp"]]])
            thr_txt = f", threshold {thr:.3f}"
        else:
            thr = None
            val, _ = multiclass_metrics(yva, p_val, class_names)
            test, report = multiclass_metrics(yte, p_test, class_names)
            y_pred = p_test.argmax(axis=1)
            metrics = {**info, "val": val, "test": test}
            summary_metrics = {
                "f1_macro": test["f1_macro"],
                "f1_weighted": test["f1_weighted"],
                "pr_auc": test["pr_auc_macro"],
                "balanced_accuracy": test["balanced_accuracy"],
                "accuracy": test["accuracy"],
                "val_f1_macro": val["f1_macro"],
            }
            report.to_csv(out_dir / "classification_report.csv")
            from sklearn.metrics import confusion_matrix

            cm = confusion_matrix(yte, y_pred, labels=np.arange(len(class_names)))
            pd.DataFrame(
                cm,
                index=["true_" + n for n in class_names],
                columns=["pred_" + n for n in class_names],
            ).to_csv(out_dir / "confusion_matrix.csv")
            thr_txt = ""

        metrics["class_names"] = class_names
        save_json(metrics, out_dir / "metrics.json")
        np.savez_compressed(
            out_dir / "predictions.npz", y_true=yte, y_pred=y_pred, proba=p_test,
            class_names=np.array(class_names),
        )
        plot_confusion(
            cm, class_names,
            f"{MODEL_LABELS[model_name]} | {run_name} | {task} (test{thr_txt})",
            out_dir / "confusion_matrix.png",
        )

        if save_models:
            MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(
                {
                    "pipeline": pipe,
                    "class_names": class_names,
                    "threshold": thr,
                    "features": list(X_tr.columns),
                    "split": run_name,
                    "task": task,
                    "model": model_name,
                    "sample_frac": sample_frac,
                },
                MODELS_DIR / f"{run_name}__{task}__{model_name}.joblib",
                compress=3,
            )

        headline = (
            f"F1-macro {summary_metrics['f1_macro']:.4f} | PR-AUC {summary_metrics['pr_auc']:.4f}"
        )
        print(f"done in {train_s:.0f}s | test {headline}", flush=True)
        rows.append({**info, **summary_metrics})

    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=ALL_SPLITS, help="split to train on")
    p.add_argument("--task", choices=["binary", "multiclass", "both"], default="both",
                   help="default: both (binary only for time/cross splits)")
    p.add_argument("--all", action="store_true", help="run the standard grid of split/task pairs")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    p.add_argument("--sample-frac", type=float, default=0.1,
                   help="fraction of TRAINING rows to use (default 0.1; 1 = all)")
    p.add_argument("--min-per-class", type=int, default=200,
                   help="keep at least this many training rows per class when sampling")
    p.add_argument("--n-jobs", type=int, default=default_n_jobs(),
                   help="CPU cores for RF/XGBoost (default: all but one)")
    p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    p.add_argument("--drop-ttl", action="store_true",
                   help="drop sttl/dttl/ct_state_ttl (UNSW ablation)")
    p.add_argument("--no-save-models", action="store_true", help="do not write models/*.joblib")
    args = p.parse_args(argv)

    if not args.all and not args.split:
        p.error("give --split or --all")
    if not 0 < args.sample_frac <= 1:
        p.error("--sample-frac must be in (0, 1]")
    return args


def main(argv=None):
    args = parse_args(argv)

    if args.all:
        grid = DEFAULT_GRID
    else:
        tasks = ["binary", "multiclass"] if args.task == "both" else [args.task]
        if args.split in BINARY_ONLY_SPLITS:
            tasks = ["binary"]
        grid = [(args.split, t) for t in tasks]

    rows = []
    for split, task in grid:
        rows += run_experiment(
            split, task, args.models, args.sample_frac, args.min_per_class,
            args.n_jobs, args.class_weight, args.drop_ttl, not args.no_save_models,
        )

    from src.report import build_report, update_summary

    update_summary(rows)
    build_report()
    print(f"\nResults: {RESULTS_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
