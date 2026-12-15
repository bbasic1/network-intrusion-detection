"""Metrics and plots for binary and multiclass evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.models import MODEL_LABELS

# Fixed colour per model (validated categorical slots 1-4, light mode)
MODEL_COLORS = {
    "logreg": "#257de0",
    "rf": "#f47230",
    "xgb": "#00b894",
    "mlp": "#f2a600",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def best_f1_threshold(y_true: np.ndarray, p_attack: np.ndarray) -> float:
    """Threshold on P(attack) that maximises F1 on the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y_true, p_attack)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    # precision_recall_curve returns len(thr) + 1 points; the last has no threshold
    best = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[best]) if len(thr) else 0.5


def binary_metrics(y_true: np.ndarray, p_attack: np.ndarray, threshold: float) -> dict:
    y_pred = (p_attack >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_attack": precision_score(y_true, y_pred, zero_division=0),
        "recall_attack": recall_score(y_true, y_pred, zero_division=0),
        "f1_attack": f1_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "pr_auc": average_precision_score(y_true, p_attack),
        "roc_auc": roc_auc_score(y_true, p_attack),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def multiclass_metrics(
    y_true: np.ndarray, proba: np.ndarray, class_names: list[str]
) -> tuple[dict, pd.DataFrame]:
    n = len(class_names)
    y_pred = proba.argmax(axis=1)
    labels = np.arange(n)
    present = np.unique(y_true)

    # PR-AUC one-vs-rest, averaged over classes that occur in y_true
    Y = label_binarize(y_true, classes=labels)
    if n == 2:
        Y = np.column_stack([1 - Y[:, 0], Y[:, 0]])
    ap = {
        class_names[k]: float(average_precision_score(Y[:, k], proba[:, k]))
        for k in present
    }
    support = np.bincount(y_true, minlength=n)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0),
        "pr_auc_macro": float(np.mean(list(ap.values()))),
        "pr_auc_weighted": float(
            np.average([ap[class_names[k]] for k in present], weights=support[present])
        ),
    }

    report = pd.DataFrame(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
    ).T
    report["pr_auc"] = pd.Series(ap)
    return metrics, report


def plot_confusion(
    cm: np.ndarray, class_names: list[str], title: str, out_path: Path
) -> None:
    """Row-normalised confusion matrix (recall per true class), counts in the cells."""
    n = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    size = max(4.5, 0.55 * n + 2.5)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    if n > 2:
        ax.set_xticks(range(n), class_names, rotation=45, ha="right", fontsize=8, color=TEXT)
    else:
        ax.set_xticks(range(n), class_names, fontsize=8, color=TEXT)
    ax.set_yticks(range(n), class_names, fontsize=8, color=TEXT)
    ax.set_xlabel("Predicted", color=TEXT_2)
    ax.set_ylabel("True", color=TEXT_2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)

    font = 8 if n <= 6 else 6
    for i in range(n):
        for j in range(n):
            if cm[i, j] == 0:
                continue
            txt = f"{cm[i, j]:,}\n{norm[i, j]:.0%}" if n <= 6 else f"{norm[i, j]:.0%}"
            ax.text(
                j, i, txt, ha="center", va="center", fontsize=font,
                color="white" if norm[i, j] > 0.6 else TEXT,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Share of true class", color=TEXT_2, fontsize=8)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    out_path: Path,
    prevalence: float | None = None,
) -> None:
    """Precision-recall curves, one per model. curves: model -> (y_true, p_attack)."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for model, (y_true, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y_true, p)
        ap = average_precision_score(y_true, p)
        ax.plot(
            rec, prec, lw=2, color=MODEL_COLORS.get(model, TEXT_2),
            label=f"{MODEL_LABELS.get(model, model)} (AP {ap:.3f})",
        )
    if prevalence is not None:
        ax.axhline(prevalence, color=TEXT_2, lw=1, ls="--", label=f"Chance ({prevalence:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (attack)", color=TEXT_2)
    ax.set_ylabel("Precision (attack)", color=TEXT_2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_json(obj: dict, path: Path) -> None:
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=_default))
