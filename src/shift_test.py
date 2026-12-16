"""Cross-dataset distribution-shift test: train on one dataset, test on the other.

Both datasets are reduced to the 10 harmonised flow features of
data/processed/common_features.parquet (src/harmonize.py), binary task only:

    cic_to_unsw   train on CIC-IDS2017, test on all of UNSW-NB15   (split cross_cic_to_unsw)
    unsw_to_cic   train on UNSW-NB15,   test on all of CIC-IDS2017 (split cross_unsw_to_cic)

For every model and direction we report three numbers on the same features:

    in-domain   test on a held-out 15% of the *source* dataset (rows never used for training)
    cross       test on the *target* dataset, threshold tuned on source validation data
                (the honest setting: no target labels are available)
    cross, re-tuned threshold
                same predictions, threshold that maximises F1 on the target itself.
                An optimistic upper bound: shows how much of the drop is only a
                shifted score scale and how much is a ranking that no longer works.

"target-trained" in the tables is the other direction's in-domain score, i.e. what a
model trained on the target dataset itself reaches on these features.

Usage (run from the repo root):

    python src/shift_test.py                       # all 4 models, both directions
    python src/shift_test.py --models rf xgb --max-train 100000
    python src/shift_test.py --diagnostics-only    # only the feature-shift analysis

Outputs in reports/shift/:
    results.csv / summary.md      metrics per direction, model and setting + short write-up
    shift_drop.png                in-domain vs cross-dataset scores
Models are saved as models/cross_<...>__binary__<model>.joblib (same format as
src/train.py), so `python src/explain.py --splits cross_cic_to_unsw cross_unsw_to_cic`
explains them.
"""

from __future__ import annotations

import argparse
import sys
import time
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

from src.evaluate import GRID, TEXT, TEXT_2, best_f1_threshold, binary_metrics  # noqa: E402
from src.models import MODEL_LABELS, MODEL_NAMES, SEED, fit_model  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.train import default_n_jobs, stratified_sample  # noqa: E402

MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "reports" / "shift"
COMMON_PATH = ROOT / "data" / "processed" / "common_features.parquet"

DIRECTIONS = {
    "cic_to_unsw": {"split": "cross_cic_to_unsw", "source": "CIC-IDS2017", "target": "UNSW-NB15"},
    "unsw_to_cic": {"split": "cross_unsw_to_cic", "source": "UNSW-NB15", "target": "CIC-IDS2017"},
}
SETTINGS = {
    "in_domain": "in-domain (source test)",
    "target_trained": "trained on target",
    "cross": "cross-dataset",
    "cross_retuned": "cross, re-tuned threshold",
}
SETTING_COLORS = {
    "in_domain": "#257de0",
    "target_trained": "#9bbfe9",
    "cross": "#d03b3b",
    "cross_retuned": "#f2a600",
}
METRICS = ["f1_macro", "f1_attack", "pr_auc", "roc_auc", "precision_attack",
           "recall_attack", "false_positive_rate"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _to_float32(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: np.float32 for c in X.select_dtypes(include=["number"]).columns})


def load_direction(split: str, max_train: int, max_in_domain: int, holdout: float = 0.15):
    """Source train / source val / source in-domain test / target test.

    The in-domain test is carved out of the split's training rows before sampling,
    so it is never trained on. Training rows are then capped at ``max_train``
    (stratified). Validation and target sets are not sampled.
    """
    X_tr, y_tr, X_va, y_va, X_tgt, y_tgt = load_split(split, target="y_binary")
    y_tr = y_tr.to_numpy().astype(np.int64)

    rng = np.random.default_rng(SEED)
    hold = np.zeros(len(y_tr), dtype=bool)
    for k in (0, 1):
        pos = np.flatnonzero(y_tr == k)
        hold[rng.choice(pos, size=int(round(holdout * len(pos))), replace=False)] = True
    X_in, y_in = X_tr[hold].reset_index(drop=True), y_tr[hold]
    X_tr, y_tr = X_tr[~hold].reset_index(drop=True), y_tr[~hold]

    if len(y_tr) > max_train:
        idx = stratified_sample(pd.Series(y_tr), max_train / len(y_tr), min_per_class=1)
        X_tr, y_tr = X_tr.iloc[idx].reset_index(drop=True), y_tr[idx]
    if len(y_in) > max_in_domain:
        idx = stratified_sample(pd.Series(y_in), max_in_domain / len(y_in), min_per_class=1)
        X_in, y_in = X_in.iloc[idx].reset_index(drop=True), y_in[idx]

    return (
        _to_float32(X_tr), y_tr,
        _to_float32(X_va), y_va.to_numpy().astype(np.int64),
        _to_float32(X_in), y_in,
        _to_float32(X_tgt), y_tgt.to_numpy().astype(np.int64),
    )


# ---------------------------------------------------------------------------
# Train and evaluate
# ---------------------------------------------------------------------------


def run_direction(name: str, models: list[str], max_train: int, max_in_domain: int,
                  n_jobs: int, save_models: bool) -> list[dict]:
    d = DIRECTIONS[name]
    print(f"\n=== {d['source']} -> {d['target']} ({d['split']}) ===", flush=True)
    t0 = time.perf_counter()
    X_tr, y_tr, X_va, y_va, X_in, y_in, X_tg, y_tg = load_direction(d["split"], max_train, max_in_domain)
    print(
        f"loaded in {time.perf_counter() - t0:.1f}s: train {len(y_tr):,} | val {len(y_va):,} "
        f"| in-domain test {len(y_in):,} | target {len(y_tg):,} rows, {X_tr.shape[1]} features "
        f"| attack rate source {y_tr.mean():.2f}, target {y_tg.mean():.2f}",
        flush=True,
    )

    rows = []
    for m in models:
        print(f"-> {MODEL_LABELS[m]} ...", end=" ", flush=True)
        t = time.perf_counter()
        pipe = fit_model(m, X_tr, y_tr, X_va, y_va, n_classes=2, n_jobs=n_jobs)
        train_s = time.perf_counter() - t

        p_va = pipe.predict_proba(X_va)[:, 1]
        p_in = pipe.predict_proba(X_in)[:, 1]
        p_tg = pipe.predict_proba(X_tg)[:, 1]
        thr = best_f1_threshold(y_va, p_va)
        thr_tg = best_f1_threshold(y_tg, p_tg)

        base = {"direction": name, "source": d["source"], "target": d["target"], "model": m,
                "n_train": len(y_tr), "train_seconds": round(train_s, 1)}
        for setting, y, p, th in [
            ("in_domain", y_in, p_in, thr),
            ("cross", y_tg, p_tg, thr),
            ("cross_retuned", y_tg, p_tg, thr_tg),
        ]:
            met = binary_metrics(y, p, th)
            rows.append({**base, "setting": setting, "threshold": th, "n_test": len(y),
                         "attack_rate_test": float(y.mean()),
                         "mean_p_attack": float(p.mean()),
                         **{k: met[k] for k in METRICS}})
        cross = rows[-2]
        print(f"done in {train_s:.0f}s | in-domain F1-macro {rows[-3]['f1_macro']:.3f} "
              f"-> cross {cross['f1_macro']:.3f} (ROC-AUC {cross['roc_auc']:.3f})", flush=True)

        if save_models:
            MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(
                {"pipeline": pipe, "class_names": ["Benign", "Attack"], "threshold": thr,
                 "features": list(X_tr.columns), "split": d["split"], "task": "binary",
                 "model": m, "sample_frac": None, "max_train": max_train},
                MODELS_DIR / f"{d['split']}__binary__{m}.joblib", compress=3,
            )
    return rows


def add_target_trained(df: pd.DataFrame) -> pd.DataFrame:
    """The other direction's in-domain rows, relabelled as 'trained on target'."""
    extra = []
    for name, d in DIRECTIONS.items():
        other = df[(df["setting"] == "in_domain") & (df["source"] == d["target"])].copy()
        if other.empty:
            continue
        other["direction"], other["source"], other["target"] = name, d["source"], d["target"]
        other["setting"] = "target_trained"
        extra.append(other)
    return pd.concat([df, *extra], ignore_index=True) if extra else df


# ---------------------------------------------------------------------------
# Plots and write-up
# ---------------------------------------------------------------------------


def plot_drop(df: pd.DataFrame, out_path: Path) -> None:
    dirs = [n for n in DIRECTIONS if (df["direction"] == n).any()]
    models = [m for m in MODEL_NAMES if (df["model"] == m).any()]
    settings = [s for s in SETTINGS if (df["setting"] == s).any()]
    fig, axes = plt.subplots(2, len(dirs), figsize=(5.5 * len(dirs), 7), squeeze=False, sharey=True)
    width = 0.8 / len(settings)
    x = np.arange(len(models))
    for c, name in enumerate(dirs):
        d = DIRECTIONS[name]
        for r, (metric, label) in enumerate([("f1_macro", "F1-macro"), ("roc_auc", "ROC-AUC")]):
            ax = axes[r, c]
            for i, s in enumerate(settings):
                vals = [
                    df.loc[(df["direction"] == name) & (df["model"] == m) & (df["setting"] == s), metric].mean()
                    for m in models
                ]
                ax.bar(x + (i - (len(settings) - 1) / 2) * width, vals, width * 0.92,
                       color=SETTING_COLORS[s], label=SETTINGS[s])
            ax.axhline(0.5, color=TEXT_2, lw=0.8, ls="--")
            ax.set_xticks(x, [MODEL_LABELS[m] for m in models], fontsize=8, color=TEXT)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{label}: trained on {d['source']}, tested on {d['target']}",
                         fontsize=9, color=TEXT, loc="left")
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(settings), frameon=False, fontsize=8)
    fig.suptitle("Distribution shift: same features, other dataset", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _table(df: pd.DataFrame, cols: list[str]) -> str:
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else ""
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.3f}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)

    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df[cols].itertuples(index=False)]
    return "\n".join(out)


def write_summary(df: pd.DataFrame | None) -> None:
    lines = [
        "# Cross-dataset distribution-shift test",
        "",
        "Generated by `src/shift_test.py`. Binary task on the 10 harmonised flow features "
        "(`src/harmonize.py`). *in-domain* = held-out rows of the training dataset; *cross* = "
        "the other dataset with the threshold tuned on source validation data; *cross, re-tuned* "
        "= threshold chosen on the target itself (optimistic); *trained on target* = a model "
        "trained on the target dataset's own rows.",
        "",
    ]

    if df is not None and not df.empty:
        for name, d in DIRECTIONS.items():
            sub = df[df["direction"] == name]
            if sub.empty:
                continue
            def val(model, setting, metric):
                v = sub.loc[(sub["model"] == model) & (sub["setting"] == setting), metric]
                return float(v.iloc[0]) if len(v) else np.nan

            cols = [  # (column title, setting, metric)
                ("F1-macro in-domain", "in_domain", "f1_macro"),
                ("F1-macro trained on target", "target_trained", "f1_macro"),
                ("F1-macro cross", "cross", "f1_macro"),
                ("F1-attack cross", "cross", "f1_attack"),
                ("F1-attack cross, re-tuned", "cross_retuned", "f1_attack"),
                ("ROC-AUC in-domain", "in_domain", "roc_auc"),
                ("ROC-AUC cross", "cross", "roc_auc"),
                ("recall cross", "cross", "recall_attack"),
                ("FPR cross", "cross", "false_positive_rate"),
            ]
            models = [m for m in MODEL_NAMES if (sub["model"] == m).any()]
            tab = pd.DataFrame({"model": [MODEL_LABELS[m] for m in models]})
            for title, setting, metric in cols:
                tab[title] = [val(m, setting, metric) for m in models]
            lines += [f"## Trained on {d['source']}, tested on {d['target']}", "", _table(tab, list(tab.columns)), ""]

            def avg(setting, metric):
                v = sub.loc[sub["setting"] == setting, metric]
                return v.mean() if len(v) else np.nan

            ind, cr, tt = (avg(s, "f1_macro") for s in ["in_domain", "cross", "target_trained"])
            fa_cr, fa_rt = avg("cross", "f1_attack"), avg("cross_retuned", "f1_attack")
            prev = avg("cross", "attack_rate_test")
            trivial = 2 * prev / (1 + prev)  # F1-attack of "everything is an attack"
            auc_cr = avg("cross", "roc_auc")
            fpr_cr, rec_cr = avg("cross", "false_positive_rate"), avg("cross", "recall_attack")
            txt = (
                f"Averaged over the models, F1-macro falls from **{ind:.3f}** on held-out {d['source']} rows "
                f"to **{cr:.3f}** on {d['target']}"
            )
            if not np.isnan(tt):
                txt += f" (a model trained on {d['target']} itself reaches {tt:.3f})"
            txt += (
                f". With the threshold from source validation data the models catch {rec_cr:.0%} of "
                f"the target's attacks at a false-positive rate of {fpr_cr:.0%}. Re-tuning the "
                f"threshold on the target (cheating: needs target labels) moves attack-class F1 from "
                f"{fa_cr:.3f} to {fa_rt:.3f} (flagging *everything* as an attack already gives "
                f"{trivial:.3f} at the target's attack rate of {prev:.0%}). Mean ROC-AUC on the target is **{auc_cr:.3f}**"
            )
            if auc_cr < 0.45:
                txt += (" - below 0.5, so the learned ranking is systematically *reversed*: what looks "
                        "like an attack in the source looks benign in the target.")
            elif auc_cr < 0.6:
                txt += " - close to 0.5, i.e. barely better than random ranking."
            else:
                txt += " (0.5 = random ranking), so part of the ranking survives but the score scale shifts."
            lines += [txt, ""]
        lines += ["![shift drop](shift_drop.png)", ""]

    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary: {OUT_DIR / 'summary.md'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    p.add_argument("--directions", nargs="+", choices=list(DIRECTIONS), default=list(DIRECTIONS))
    p.add_argument("--max-train", type=int, default=200_000,
                   help="max training rows per direction, stratified (default 200k)")
    p.add_argument("--max-in-domain", type=int, default=200_000,
                   help="max rows of the in-domain (source) test set")
    p.add_argument("--n-jobs", type=int, default=default_n_jobs())
    p.add_argument("--no-save-models", action="store_true")
    p.add_argument("--diagnostics-only", action="store_true",
                   help="skip training, only the feature-shift analysis")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_csv = OUT_DIR / "results.csv"

    df = pd.read_csv(results_csv) if results_csv.exists() else None
    if not args.diagnostics_only:
        rows = []
        for name in args.directions:
            rows += run_direction(name, args.models, args.max_train, args.max_in_domain,
                                  args.n_jobs, not args.no_save_models)
        new = pd.DataFrame(rows)
        if df is not None:  # keep earlier runs of other models/directions
            df = df[df["setting"] != "target_trained"]
            key = ["direction", "model"]
            old = df.merge(new[key].drop_duplicates(), on=key, how="left", indicator=True)
            df = pd.concat([df[old["_merge"].eq("left_only").to_numpy()], new], ignore_index=True)
        else:
            df = new
        df = add_target_trained(df)
        df.to_csv(results_csv, index=False)

    if df is not None and not df.empty:
        plot_drop(df, OUT_DIR / "shift_drop.png")
    write_summary(df)


if __name__ == "__main__":
    main()
