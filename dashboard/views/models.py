"""Models: test-set comparison, then one run in detail (confusion matrix, per-class scores, SHAP)."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, data
from dashboard import theme as T

st.title("Models")
summ = data.results_summary()
if summ is None:
    st.info("No results yet. Run `python src/train.py --all --sample-frac 0.1` first.")
    st.stop()

METRICS = {
    "binary": {"f1_macro": "F1-macro", "f1_attack": "F1 (attack)", "pr_auc": "PR-AUC", "recall_attack": "recall (attack)",
               "false_positive_rate": "false-positive rate"},
    "multiclass": {"f1_macro": "F1-macro", "f1_weighted": "F1-weighted", "pr_auc": "PR-AUC (macro)",
                   "balanced_accuracy": "balanced accuracy"},
}

c1, c2, _ = st.columns([1, 1.4, 3])
task = c1.segmented_control("Task", ["binary", "multiclass"], default="binary", key="m_task") or "binary"
metric = c2.selectbox("Metric", list(METRICS[task]), format_func=METRICS[task].get, key="m_metric")

d = summ[summ["task"] == task].dropna(subset=[metric]).copy()
d["split_label"] = d["split"].map(data.split_label)

left, right = st.columns([3, 2], gap="large")
with left:
    T.label(f"{METRICS[task][metric]} on the test sets")
    if metric == "false_positive_rate":
        T.note("Lower is better.")
        st.dataframe(
            d.pivot_table(index="split_label", columns="model", values=metric)[
                [m for m in data.MODEL_ORDER if m in set(d["model"])]],
            column_config={m: st.column_config.NumberColumn(charts.SHORT[m], format="%.5f") for m in data.MODEL_ORDER},
        )
    else:
        st.altair_chart(charts.metric_bars(d, metric, METRICS[task][metric]), width="stretch", theme=None)
with right:
    T.label("Table")
    cols = ["split", "model", *METRICS[task]]
    if task == "binary":
        cols.append("threshold")
    st.dataframe(
        d[[c for c in cols if c in d.columns]], hide_index=True, height=420,
        column_config={
            "split": st.column_config.TextColumn("split"),
            "model": st.column_config.TextColumn("model", width="small"),
            **{m: st.column_config.NumberColumn(lbl, format="%.4f") for m, lbl in METRICS[task].items()},
            "threshold": st.column_config.NumberColumn("F1 threshold", format="%.3f"),
        },
    )

st.divider()
T.label("One run in detail")
s1, s2, _ = st.columns([2, 1.2, 2])
split = s1.selectbox("Split", [s for s in data.SPLIT_ORDER if s in set(d["split"])], format_func=data.split_label,
                     key="m_split")
models = [m for m in data.MODEL_ORDER if ((d["split"] == split) & (d["model"] == m)).any()]
model = s2.selectbox("Model", models, format_func=data.model_label, key="m_model")

met = data.metrics(split, task, model) or {}
test = met.get("test", {})
row = d[(d["split"] == split) & (d["model"] == model)].iloc[0]
items = [(T.fmt(row["f1_macro"]), "F1-macro"), (T.fmt(row["pr_auc"]), "PR-AUC")]
if task == "binary":
    items += [(T.fmt(row["recall_attack"]), "recall"), (T.fmt(row["precision_attack"]), "precision"),
              (T.fmt(row["false_positive_rate"], 5), "FPR"), (T.fmt(row["threshold"]), "threshold (best F1 on val)")]
else:
    items += [(T.fmt(row["balanced_accuracy"]), "balanced accuracy"), (T.fmt(row["accuracy"]), "accuracy")]
items.append((f"{int(row['n_train']):,}", "training rows"))
T.kpis(items)

a, b = st.columns([1, 1], gap="large")
with a:
    T.label("Confusion matrix (share of each true class)")
    cm = data.confusion(split, task, model)
    if cm is not None:
        st.altair_chart(charts.confusion(cm), theme=None)
    if task == "binary":
        pr = data.image("results", split, task, "pr_curves.png")
        if pr:
            with st.expander("Precision–recall curves, all models"):
                st.image(str(pr))
with b:
    if task == "multiclass":
        rep = data.class_report(split, task, model)
        if rep is not None:
            T.label("Per class")
            st.dataframe(rep, height=420)
    imp = data.shap_importance(split, task, model)
    if imp is not None:
        meta = data.shap_meta(split, task, model) or {}
        T.label("Global SHAP importance (top 15)")
        st.altair_chart(charts.importance(imp, meta.get("units", "SHAP")), width="stretch", theme=None)
        img = data.image("shap", split, task, model, "beeswarm.png" if task == "binary" else "importance_by_class.png")
        if img:
            with st.expander("Beeswarm" if task == "binary" else "Importance by class"):
                st.image(str(img))
    elif model in ("logreg", "mlp"):
        T.note("SHAP explanations are computed for the tree models (random forest, XGBoost).")
