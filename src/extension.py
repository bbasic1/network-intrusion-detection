"""Advanced extension: probability calibration and cost-sensitive decision thresholds.

Works on the models saved by src/train.py and src/shift_test.py (models/*.joblib); nothing
is retrained. For every saved model:

1. Predict the validation and test rows of its split.
2. Split the validation rows 50/50 (stratified) into a *calibration* half, used to fit
   the calibrators, and a *selection* half, used to choose between them and to tune
   thresholds. The test set is only used for the final numbers.
3. Binary: compare uncalibrated scores with Platt, isotonic and prior correction
   (Brier, log loss, ECE, reliability diagrams). Multiclass: temperature scaling.
4. Binary: expected cost of missed attacks vs false alarms for several thresholds
   (best-F1 from step 2, 0.5, Bayes threshold on raw / calibrated scores, min-cost
   threshold tuned on validation rows), swept over cost ratios 1..1000.
5. Cross-dataset models (shift test): calibrators and thresholds are fitted on the
   *source* dataset and evaluated on the *target*, to see whether calibration and the
   cost-optimal threshold survive a distribution shift.

Usage (run from the repo root):

    python src/extension.py                          # every saved model
    python src/extension.py --splits unsw_official --tasks binary
    python src/extension.py --main-ratio 20          # missed attack = 20 false alarms
    python src/extension.py --summary-only           # rebuild summary.md from the CSVs

Outputs in reports/extension/:
    calibration.csv, costs.csv, summary.md
    <split>/<task>/reliability_<model>.png    reliability diagrams (test set)
    <split>/binary/cost_curves.png            normalised cost vs cost ratio, per model
and models/<split>__<task>__<model>__calibration.joblib (calibrator + cost thresholds,
for the dashboard; not committed).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import (  # noqa: E402
    BINARY_CALIBRATORS,
    binary_calibration_metrics,
    fit_binary_calibrator,
    plot_reliability,
    TemperatureScaling,
    multiclass_calibration_metrics,
    top_label,
)
from src.costs import (  # noqa: E402
    CostMatrix,
    bayes_threshold,
    confusion_counts,
    min_cost_threshold,
    normalised_cost,
    plot_cost_curves,
    total_cost,
)
from src.models import MODEL_LABELS, MODEL_NAMES, SEED  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.train import stratified_sample  # noqa: E402

MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "reports" / "extension"

# (split, task) in report order; only those with saved models are run
RUNS = [
    ("cic_random", "binary"),
    ("cic_time", "binary"),
    ("unsw_official", "binary"),
    ("unsw_official-nottl", "binary"),
    ("cross_cic_to_unsw", "binary"),
    ("cross_unsw_to_cic", "binary"),
    ("cic_random", "multiclass"),
    ("unsw_official", "multiclass"),
    ("unsw_official-nottl", "multiclass"),
]
CROSS_SPLITS = {
    "cross_cic_to_unsw": ("CIC-IDS2017", "UNSW-NB15"),
    "cross_unsw_to_cic": ("UNSW-NB15", "CIC-IDS2017"),
}
DEFAULT_RATIOS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
POLICIES = ["f1", "default_0.5", "bayes_raw", "bayes_calibrated", "min_cost", "oracle"]


# ---------------------------------------------------------------------------
# Models and data
# ---------------------------------------------------------------------------


def saved_models(split: str, task: str, models: list[str]) -> list[str]:
    return [m for m in models if (MODELS_DIR / f"{split}__{task}__{m}.joblib").exists()]


def encode(y: pd.Series, task: str, class_names: list[str]) -> np.ndarray:
    """Labels -> 0..K-1 in the order the model was trained with; -1 for unseen classes."""
    if task == "binary":
        return y.to_numpy().astype(np.int64)
    lookup = {name: i for i, name in enumerate(class_names)}
    return y.astype(str).map(lookup).fillna(-1).to_numpy().astype(np.int64)


def cap_rows(X: pd.DataFrame, y: np.ndarray, max_rows: int | None):
    """Stratified sample of at most max_rows rows (small classes keep up to 200 rows)."""
    if not max_rows or len(y) <= max_rows:
        return X, y
    idx = stratified_sample(pd.Series(y), max_rows / len(y), min_per_class=200)
    return X.iloc[idx].reset_index(drop=True), y[idx]


def load_eval_data(split: str, task: str, class_names: list[str], max_rows: int | None):
    """Validation and test rows of a split, labels encoded like the saved model's."""
    target = "y_binary" if task == "binary" else "y_multi"
    _, _, X_va, y_va, X_te, y_te = load_split(split.removesuffix("-nottl"), target=target)
    out = []
    for X, y in ((X_va, y_va), (X_te, y_te)):
        y = encode(y, task, class_names)
        keep = y >= 0
        if not keep.all():
            print(f"  dropping {int((~keep).sum())} rows of classes the model never saw", flush=True)
            X, y = X[keep].reset_index(drop=True), y[keep]
        out += list(cap_rows(X, y, max_rows))
    return out


def calibration_split(y: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Validation rows -> (calibration half, selection half), stratified where possible."""
    idx = np.arange(len(y))
    counts = np.bincount(y)
    strat = y if counts[counts > 0].min() >= 2 else None
    cal, sel = train_test_split(idx, test_size=0.5, random_state=seed, stratify=strat)
    return np.sort(cal), np.sort(sel)


def predict(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(bundle["pipeline"].predict_proba(X[bundle["features"]]), dtype=np.float64)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibrate_binary(y_cal, p_cal, y_sel, p_sel, y_te, p_te):
    """Fit every binary calibrator on the calibration half.

    Returns (rows, scores, best): metric rows for the selection half and the test set,
    calibrated scores per method {method: (p_sel, p_te)}, and the method with the lowest
    Brier score on the selection half ("raw" if no calibrator helps).
    """
    scores = {"raw": (p_sel, p_te)}
    fitted = {"raw": None}
    for name in BINARY_CALIBRATORS:
        cal = fit_binary_calibrator(name, p_cal, y_cal)
        fitted[name] = cal
        scores[name] = (cal.transform(p_sel), cal.transform(p_te))

    rows = []
    for name, (ps, pt) in scores.items():
        for eval_set, y, p in (("val_selection", y_sel, ps), ("test", y_te, pt)):
            rows.append({"method": name, "eval_set": eval_set, **binary_calibration_metrics(y, p)})
    sel = {r["method"]: r["brier"] for r in rows if r["eval_set"] == "val_selection"}
    best = min(sel, key=sel.get)
    return rows, scores, best, fitted


def calibrate_multiclass(y_cal, P_cal, y_sel, P_sel, y_te, P_te):
    """Temperature scaling; rows for the selection half and the test set."""
    ts = TemperatureScaling().fit(P_cal, y_cal)
    scores = {"raw": (P_sel, P_te), "temperature": (ts.transform(P_sel), ts.transform(P_te))}
    rows = []
    for name, (ps, pt) in scores.items():
        for eval_set, y, P in (("val_selection", y_sel, ps), ("test", y_te, pt)):
            rows.append({
                "method": name, "eval_set": eval_set,
                "temperature": ts.T_ if name == "temperature" else 1.0,
                **multiclass_calibration_metrics(y, P),
            })
    return rows, scores, ts


# ---------------------------------------------------------------------------
# Cost-sensitive thresholds
# ---------------------------------------------------------------------------


def policy_thresholds(cm: CostMatrix, f1_thr: float, y_sel, p_sel_raw, y_te, p_te_raw) -> dict:
    """Threshold of every policy, and which scores it applies to ("raw" or "calibrated")."""
    t_bayes = bayes_threshold(cm)
    return {
        "f1": (f1_thr, "raw"),
        "default_0.5": (0.5, "raw"),
        "bayes_raw": (t_bayes, "raw"),
        "bayes_calibrated": (t_bayes, "calibrated"),
        "min_cost": (min_cost_threshold(y_sel, p_sel_raw, cm), "raw"),
        # lower bound: the best any threshold on the raw score can do on this test set
        "oracle": (min_cost_threshold(y_te, p_te_raw, cm), "raw"),
    }


def evaluate_costs(ratios, main_ratio, f1_thr, y_sel, p_sel_raw, y_te, p_te_raw, p_te_cal):
    """Rows (ratio x policy) with cost per 1000 flows, normalised cost, recall and FPR."""
    rows = []
    for r in ratios:
        cm = CostMatrix.from_ratio(r)
        for policy, (t, which) in policy_thresholds(cm, f1_thr, y_sel, p_sel_raw, y_te, p_te_raw).items():
            p = p_te_cal if which == "calibrated" else p_te_raw
            y_pred = (p >= t).astype(int)
            k = confusion_counts(y_te, y_pred)
            rows.append({
                "ratio": r,
                "main": r == main_ratio,
                "policy": policy,
                "scores": which,
                "threshold": t,
                "cost_per_1000": 1000 * total_cost(y_te, y_pred, cm) / len(y_te),
                "normalised_cost": normalised_cost(y_te, y_pred, cm),
                "recall_attack": k["tp"] / max(k["tp"] + k["fn"], 1),
                "false_positive_rate": k["fp"] / max(k["fp"] + k["tn"], 1),
                "precision_attack": k["tp"] / max(k["tp"] + k["fp"], 1),
                "fn": k["fn"],
                "fp": k["fp"],
            })
    return rows


def curves_for_plot(cost_rows: list[dict]) -> dict:
    df = pd.DataFrame(cost_rows)
    return {
        pol: (g["ratio"].to_numpy(), g["normalised_cost"].to_numpy())
        for pol, g in df.groupby("policy", sort=False)
    }


def save_calibration_bundle(split, task, model, calibrator, method, cost_rows) -> None:
    """Calibrator + min-cost thresholds per ratio, next to the model (for the dashboard)."""
    thresholds = {
        int(r["ratio"]): float(r["threshold"]) for r in cost_rows if r["policy"] == "min_cost"
    }
    joblib.dump(
        {"method": method, "calibrator": calibrator, "min_cost_thresholds": thresholds,
         "bayes_threshold": {r: bayes_threshold(CostMatrix.from_ratio(r)) for r in thresholds}},
        MODELS_DIR / f"{split}__{task}__{model}__calibration.joblib",
    )


# ---------------------------------------------------------------------------
# One split / task
# ---------------------------------------------------------------------------


def run(split: str, task: str, models: list[str], args) -> tuple[list[dict], list[dict]]:
    models = saved_models(split, task, models)
    if not models:
        return [], []
    print(f"\n=== {split} | {task} | {', '.join(models)} ===", flush=True)
    t0 = time.perf_counter()
    bundles = {m: joblib.load(MODELS_DIR / f"{split}__{task}__{m}.joblib") for m in models}
    class_names = bundles[models[0]]["class_names"]
    X_va, y_va, X_te, y_te = load_eval_data(split, task, class_names, args.max_rows)
    cal, sel = calibration_split(y_va)
    print(
        f"loaded in {time.perf_counter() - t0:.1f}s: val {len(y_va):,} (calibration {len(cal):,} "
        f"| selection {len(sel):,}) | test {len(y_te):,} rows",
        flush=True,
    )

    out_dir = OUT_DIR / split / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_rows, cost_rows = [], []
    cost_panels = {}
    for m in models:
        b = bundles[m]
        t = time.perf_counter()
        P_va = predict(b, X_va)
        P_te = predict(b, X_te)
        base = {"split": split, "task": task, "model": m, "n_cal": len(cal), "n_sel": len(sel),
                "n_test": len(y_te)}
        if split in CROSS_SPLITS:
            base["source"], base["target"] = CROSS_SPLITS[split]
        print(f"-> {MODEL_LABELS[m]}: predicted in {time.perf_counter() - t:.0f}s", end="", flush=True)

        if task == "binary":
            p_va, p_te = P_va[:, 1], P_te[:, 1]
            rows, scores, best, fitted = calibrate_binary(
                y_va[cal], p_va[cal], y_va[sel], p_va[sel], y_te, p_te
            )
            cal_rows += [{**base, **r, "best_method": best} for r in rows]
            plot_reliability(
                {k: (y_te, v[1]) for k, v in scores.items()},
                f"{MODEL_LABELS[m]} | {split} | test set",
                out_dir / f"reliability_{m}.png",
                n_bins=args.n_bins,
            )
            ece = {r["method"]: r["ece"] for r in rows if r["eval_set"] == "test"}
            print(f" | test ECE raw {ece['raw']:.3f} -> {best} {ece[best]:.3f}", end="", flush=True)

            f1_thr = b["threshold"] if b.get("threshold") is not None else 0.5
            crows = evaluate_costs(
                args.ratios, args.main_ratio, f1_thr,
                y_va[sel], p_va[sel], y_te, p_te, scores[best][1],
            )
            cost_rows += [{**base, "calibration": best, **r} for r in crows]
            cost_panels[MODEL_LABELS[m]] = curves_for_plot(crows)
            save_calibration_bundle(split, task, m, fitted[best], best, crows)
            main = {r["policy"]: r["normalised_cost"] for r in crows if r["main"]}
            if main:
                print(f" | cost @{args.main_ratio:g}: F1-thr {main['f1']:.3f}, "
                      f"Bayes calibrated {main['bayes_calibrated']:.3f}", end="", flush=True)
        else:
            rows, scores, ts = calibrate_multiclass(
                y_va[cal], P_va[cal], y_va[sel], P_va[sel], y_te, P_te
            )
            cal_rows += [{**base, **r, "best_method": "temperature"} for r in rows]
            plot_reliability(
                {k: top_label(y_te, v[1])[::-1] for k, v in scores.items()},
                f"{MODEL_LABELS[m]} | {split} | multiclass, test set",
                out_dir / f"reliability_{m}.png",
                n_bins=args.n_bins,
                xlabel="Confidence of the predicted class",
                ylabel="Accuracy",
            )
            joblib.dump({"method": "temperature", "calibrator": ts},
                        MODELS_DIR / f"{split}__{task}__{m}__calibration.joblib")
            ece = {r["method"]: r["ece"] for r in rows if r["eval_set"] == "test"}
            print(f" | T = {ts.T_:.2f}, top-label ECE {ece['raw']:.3f} -> {ece['temperature']:.3f}",
                  end="", flush=True)
        print(flush=True)

    if cost_panels:
        plot_cost_curves(
            cost_panels,
            f"Cost of missed attacks vs false alarms | {split} (test set)",
            out_dir / "cost_curves.png",
            main_ratio=args.main_ratio,
        )
    return cal_rows, cost_rows


def merge_csv(path: Path, rows: list[dict], keys=("split", "task", "model")) -> pd.DataFrame:
    """Write rows to path, replacing earlier rows of the same split/task/model."""
    new = pd.DataFrame(rows)
    if path.exists() and not new.empty:
        old = pd.read_csv(path)
        done = set(map(tuple, new[list(keys)].drop_duplicates().to_numpy()))
        old = old[[tuple(r) not in done for r in old[list(keys)].to_numpy()]]
        new = pd.concat([old, new], ignore_index=True)
    elif new.empty and path.exists():
        return pd.read_csv(path)
    if not new.empty:
        new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _fmt(x, nd=3) -> str:
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def _run_order(df: pd.DataFrame) -> list[tuple[str, str]]:
    have = set(map(tuple, df[["split", "task"]].drop_duplicates().to_numpy()))
    return [r for r in RUNS if r in have]


def binary_calibration_section(cal: pd.DataFrame) -> list[str]:
    t = cal[(cal["task"] == "binary") & (cal["eval_set"] == "test")
            & ~cal["split"].isin(CROSS_SPLITS)]
    if t.empty:
        return []
    lines = [
        "## Calibration, binary task (test set)",
        "",
        "ECE = expected calibration error (15 equal-width bins), lower is better. "
        "*best* = calibrator with the lowest Brier score on the validation selection half "
        "(chosen without looking at the test set).",
        "",
        "| split | model | attack rate val | attack rate test | mean P(attack) raw | ECE raw | ECE Platt "
        "| ECE isotonic | ECE prior | Brier raw | Brier best | log loss raw | log loss best | best |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    v = cal[(cal["task"] == "binary") & (cal["eval_set"] == "val_selection") & (cal["method"] == "raw")]
    val_rate = v.groupby("split")["attack_rate"].first()
    for split, task in _run_order(t):
        for m in MODEL_NAMES:
            g = t[(t["split"] == split) & (t["model"] == m)].set_index("method")
            if g.empty:
                continue
            best = g["best_method"].iloc[0]
            lines.append(
                f"| {split} | {MODEL_LABELS[m]} | {_fmt(val_rate.get(split, np.nan))} "
                f"| {_fmt(g.loc['raw', 'attack_rate'])} "
                f"| {_fmt(g.loc['raw', 'mean_p'])} | {_fmt(g.loc['raw', 'ece'])} "
                f"| {_fmt(g.loc['platt', 'ece'])} | {_fmt(g.loc['isotonic', 'ece'])} "
                f"| {_fmt(g.loc['prior', 'ece'])} | {_fmt(g.loc['raw', 'brier'], 4)} "
                f"| {_fmt(g.loc[best, 'brier'], 4)} | {_fmt(g.loc['raw', 'log_loss'])} "
                f"| {_fmt(g.loc[best, 'log_loss'])} | {best} |"
            )
    raw = t[t["method"] == "raw"]
    best = t[t["method"] == t["best_method"]]
    over = (raw["mean_p"] > raw["attack_rate"]).mean()
    shifted = [s for s in val_rate.index if s in set(raw["split"])
               and abs(val_rate[s] - raw.loc[raw["split"] == s, "attack_rate"].iloc[0]) > 0.02]
    lines += [
        "",
        f"On average the raw scores have ECE **{raw['ece'].mean():.3f}**; the selected calibrator "
        f"brings it to **{best['ece'].mean():.3f}** (Brier {raw['brier'].mean():.4f} -> "
        f"{best['brier'].mean():.4f}). In {over:.0%} of the runs the mean raw P(attack) is above the "
        "test attack rate. "
        + (f"In {', '.join(shifted)} the attack rate of the validation rows differs from the test set "
           "(prior shift), so a calibrator fitted on validation rows cannot be right on the test set."
           if shifted else "Validation and test have the same attack rate in every split."),
        "",
    ]
    for split, _ in _run_order(t):
        lines += [f"![reliability {split} {m}]({split}/binary/reliability_{m}.png)"
                  for m in MODEL_NAMES if (OUT_DIR / split / "binary" / f"reliability_{m}.png").exists()]
    lines.append("")
    return lines


def multiclass_calibration_section(cal: pd.DataFrame) -> list[str]:
    t = cal[(cal["task"] == "multiclass") & (cal["eval_set"] == "test")]
    if t.empty:
        return []
    lines = [
        "## Calibration, multiclass task (test set)",
        "",
        "Top-label ECE: confidence of the predicted class vs. how often it is right. "
        "Temperature scaling never changes the predicted class, so F1 and accuracy stay the same. "
        "T > 1 means the model was over-confident.",
        "",
        "| split | model | accuracy | mean confidence raw | T | ECE raw | ECE temperature "
        "| class-wise ECE raw | class-wise ECE temperature | log loss raw | log loss temperature |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split, task in _run_order(t):
        for m in MODEL_NAMES:
            g = t[(t["split"] == split) & (t["model"] == m)].set_index("method")
            if g.empty:
                continue
            lines.append(
                f"| {split} | {MODEL_LABELS[m]} | {_fmt(g.loc['raw', 'accuracy'])} "
                f"| {_fmt(g.loc['raw', 'mean_confidence'])} | {_fmt(g.loc['temperature', 'temperature'], 2)} "
                f"| {_fmt(g.loc['raw', 'ece'])} | {_fmt(g.loc['temperature', 'ece'])} "
                f"| {_fmt(g.loc['raw', 'classwise_ece'])} | {_fmt(g.loc['temperature', 'classwise_ece'])} "
                f"| {_fmt(g.loc['raw', 'log_loss'])} | {_fmt(g.loc['temperature', 'log_loss'])} |"
            )
    lines.append("")
    for split, _ in _run_order(t):
        lines += [f"![reliability {split} {m} multiclass]({split}/multiclass/reliability_{m}.png)"
                  for m in MODEL_NAMES if (OUT_DIR / split / "multiclass" / f"reliability_{m}.png").exists()]
    lines.append("")
    return lines


def cost_section(costs: pd.DataFrame, main_ratio: float) -> list[str]:
    c = costs[costs["main"] & ~costs["split"].isin(CROSS_SPLITS)]
    if c.empty:
        return []
    pols = ["f1", "default_0.5", "bayes_raw", "bayes_calibrated", "min_cost", "oracle"]
    lines = [
        f"## Cost-sensitive thresholds (test set, missed attack = {main_ratio:g} false alarms)",
        "",
        "Cells: cost per 1000 flows (normalised cost in brackets: 1 = no better than the best "
        "of *flag nothing* / *flag everything*, 0 = perfect). *best-F1* is the threshold from "
        "step 2; *Bayes* uses t = 1 / (1 + ratio) on raw or calibrated probabilities; *min-cost* "
        "is tuned on the validation selection half; *oracle* is the best threshold on the test "
        "set itself (a lower bound, not a usable policy).",
        "",
        "| split | model | best-F1 | 0.5 | Bayes raw | Bayes calibrated | min-cost | oracle "
        "| recall / FPR (Bayes calibrated) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for split, task in _run_order(c):
        for m in MODEL_NAMES:
            g = c[(c["split"] == split) & (c["model"] == m)].set_index("policy")
            if g.empty:
                continue
            cells = [f"{g.loc[p, 'cost_per_1000']:.2f} ({g.loc[p, 'normalised_cost']:.2f})" for p in pols]
            bc = g.loc["bayes_calibrated"]
            lines.append(
                f"| {split} | {MODEL_LABELS[m]} | " + " | ".join(cells)
                + f" | {bc['recall_attack']:.3f} / {bc['false_positive_rate']:.4f} |"
            )
    piv = c.pivot_table(index=["split", "model"], columns="policy", values="cost_per_1000")
    better = (piv["bayes_calibrated"] < piv["f1"]).mean()
    saving = 1 - (piv["bayes_calibrated"] / piv["f1"]).median()
    raw_vs = (piv["bayes_calibrated"] < piv["bayes_raw"]).mean()
    lines += [
        "",
        f"With calibrated probabilities the Bayes threshold beats the best-F1 threshold in "
        f"{better:.0%} of the runs (median cost change {-saving:+.0%}), and beats the same rule on "
        f"raw scores in {raw_vs:.0%} of the runs. The min-cost threshold, which needs labelled "
        "validation data but no calibration, is the reference for what a tuned threshold can do.",
        "",
    ]
    for split, _ in _run_order(c):
        if (OUT_DIR / split / "binary" / "cost_curves.png").exists():
            lines.append(f"![cost curves {split}]({split}/binary/cost_curves.png)")
    lines.append("")
    return lines


def shift_section(cal: pd.DataFrame, costs: pd.DataFrame) -> list[str]:
    t = cal[cal["split"].isin(CROSS_SPLITS)]
    if t.empty:
        return []
    lines = [
        "## Calibration and costs under distribution shift",
        "",
        "Models from the shift test (10 common features). Calibrators and thresholds are fitted "
        "on the **source** dataset's validation rows; *source* = held-out source validation half, "
        "*target* = the other dataset. Costs are on the target, missed attack = "
        f"{costs.loc[costs['main'], 'ratio'].iloc[0] if costs['main'].any() else '?'} false alarms.",
        "",
        "| direction | model | best calibrator | ECE source | ECE target (raw) | ECE target (calibrated) "
        "| attack rate target | mean P(attack) target (calibrated) | normalised cost best-F1 "
        "| normalised cost Bayes calibrated | normalised cost oracle |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    c = costs[costs["main"] & costs["split"].isin(CROSS_SPLITS)]
    for split, (src, tgt) in CROSS_SPLITS.items():
        for m in MODEL_NAMES:
            g = t[(t["split"] == split) & (t["model"] == m)]
            if g.empty:
                continue
            best = g["best_method"].iloc[0]
            gs = g[g["eval_set"] == "val_selection"].set_index("method")
            gt = g[g["eval_set"] == "test"].set_index("method")
            cc = c[(c["split"] == split) & (c["model"] == m)].set_index("policy")
            nc = {p: (_fmt(cc.loc[p, "normalised_cost"], 2) if p in cc.index else "") for p in
                  ("f1", "bayes_calibrated", "oracle")}
            lines.append(
                f"| {src} -> {tgt} | {MODEL_LABELS[m]} | {best} | {_fmt(gs.loc[best, 'ece'])} "
                f"| {_fmt(gt.loc['raw', 'ece'])} | {_fmt(gt.loc[best, 'ece'])} "
                f"| {_fmt(gt.loc['raw', 'attack_rate'])} | {_fmt(gt.loc[best, 'mean_p'])} "
                f"| {nc['f1']} | {nc['bayes_calibrated']} | {nc['oracle']} |"
            )
    gs = t[(t["eval_set"] == "val_selection") & (t["method"] == t["best_method"])]
    gt = t[(t["eval_set"] == "test") & (t["method"] == t["best_method"])]
    worse = (c.loc[c["policy"] == "bayes_calibrated", "normalised_cost"] >= 1).mean() if not c.empty else np.nan
    lines += [
        "",
        f"Calibrated on the source, the models have ECE **{gs['ece'].mean():.3f}** on held-out source "
        f"rows but **{gt['ece'].mean():.3f}** on the target dataset: a calibration map learned on one "
        "network does not transfer, because both the score distribution and the attack rate change. "
        + (f"In {worse:.0%} of the cross-dataset runs the Bayes threshold on source-calibrated "
           "probabilities is no better than a trivial policy on the target. " if not np.isnan(worse) else "")
        + "Calibration therefore has to be re-done (with a small labelled sample) in every new "
        "deployment, which is the practical consequence of the shift test.",
        "",
    ]
    for split in CROSS_SPLITS:
        if (OUT_DIR / split / "binary" / "cost_curves.png").exists():
            lines.append(f"![cost curves {split}]({split}/binary/cost_curves.png)")
    lines.append("")
    return lines


def build_summary(main_ratio: float) -> None:
    cal_path, cost_path = OUT_DIR / "calibration.csv", OUT_DIR / "costs.csv"
    if not cal_path.exists():
        print("No results yet: run python src/extension.py first.")
        return
    cal = pd.read_csv(cal_path)
    costs = pd.read_csv(cost_path) if cost_path.exists() else pd.DataFrame(columns=["split", "main"])
    if not costs.empty:
        costs["main"] = costs["ratio"] == main_ratio
    lines = [
        "# Advanced extension: calibration and cost-sensitive thresholds",
        "",
        "Generated by `src/extension.py` from the saved models (nothing retrained). Validation rows "
        "are split 50/50 into a calibration half (fits the calibrators) and a selection half "
        "(chooses the calibrator and the min-cost threshold); all numbers below are on the test set "
        "unless marked otherwise. See `docs/calibration_costs.md`.",
        "",
    ]
    lines += binary_calibration_section(cal)
    lines += multiclass_calibration_section(cal)
    if not costs.empty:
        lines += cost_section(costs, main_ratio)
    lines += shift_section(cal, costs)
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary: {OUT_DIR / 'summary.md'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", help="only these splits (default: every split with saved models)")
    p.add_argument("--tasks", nargs="+", choices=["binary", "multiclass"])
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    p.add_argument("--max-rows", type=int, default=300_000,
                   help="cap validation and test rows per split (stratified sample; default 300000)")
    p.add_argument("--n-bins", type=int, default=15, help="probability bins for ECE / reliability plots")
    p.add_argument("--ratios", type=float, nargs="+", default=DEFAULT_RATIOS,
                   help="cost ratios (missed attack : false alarm) to evaluate")
    p.add_argument("--main-ratio", type=float, default=10,
                   help="cost ratio used in the summary tables (default 10)")
    p.add_argument("--summary-only", action="store_true", help="only rebuild summary.md from the CSVs")
    args = p.parse_args(argv)
    if args.main_ratio not in args.ratios:
        args.ratios = sorted(set(args.ratios) | {args.main_ratio})
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.summary_only:
        build_summary(args.main_ratio)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        (s, t) for s, t in RUNS
        if (not args.splits or s in args.splits) and (not args.tasks or t in args.tasks)
    ]
    cal_rows, cost_rows = [], []
    for split, task in runs:
        c, k = run(split, task, args.models, args)
        cal_rows += c
        cost_rows += k
    if not cal_rows:
        print("No matching saved models in models/. Run src/train.py (and src/shift_test.py) first.")
        return
    merge_csv(OUT_DIR / "calibration.csv", cal_rows)
    merge_csv(OUT_DIR / "costs.csv", cost_rows)
    build_summary(args.main_ratio)
    print(f"\nResults: {OUT_DIR}")


if __name__ == "__main__":
    main()
