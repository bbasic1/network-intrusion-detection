"""Calibration & cost: can the score be read as a probability, and where should the alert threshold be?"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, data, runtime
from dashboard import theme as T

st.title("Calibration & cost")
st.html(
    '<p class="xa-why">An analyst reads "P(attack) = 0.93" as a probability, so it should be one. And a missed attack '
    "costs more than a false alarm, so the threshold should follow from what each mistake costs, not from F1.</p>"
)

cal = data.calibration_table()
costs = data.costs_table()
if cal is None or costs is None:
    st.info("No extension results yet. Run `python src/extension.py`.")
    st.stop()

runs = cal[["split", "task", "model"]].drop_duplicates()
c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 2])
split = c1.selectbox("Split", [s for s in data.SPLIT_ORDER if s in set(runs["split"])], format_func=data.split_label,
                     key="c_split")
tasks = [t for t in ("binary", "multiclass") if ((runs["split"] == split) & (runs["task"] == t)).any()]
task = c2.selectbox("Task", tasks, key="c_task")
models = [m for m in data.MODEL_ORDER if ((runs["split"] == split) & (runs["task"] == task) & (runs["model"] == m)).any()]
model = c3.selectbox("Model", models, format_func=lambda m: charts.SHORT[m], key="c_model")
ratio = c4.select_slider("A missed attack costs … false alarms", sorted(costs["ratio"].unique()), value=10,
                         key="c_ratio") if task == "binary" else None

r = cal[(cal["split"] == split) & (cal["task"] == task) & (cal["model"] == model) & (cal["eval_set"] == "test")]
best = r["best_method"].iloc[0]
raw = r[r["method"] == "raw"].iloc[0]
chosen = r[r["method"] == best].iloc[0]
kpi = [(f"{raw['ece']:.3f} → {chosen['ece']:.3f}", f"ECE, raw → {best}"),
       (f"{raw['brier']:.4f} → {chosen['brier']:.4f}", "Brier score"),
       (f"{raw['log_loss']:.3f} → {chosen['log_loss']:.3f}", "log loss")]
if task == "binary":
    kpi.append((f"{raw['mean_p']:.3f} vs {raw['attack_rate']:.3f}", "mean P(attack) vs attack rate"))
T.kpis(kpi)

left, right = st.columns([1, 1], gap="large")
with left:
    T.label("Reliability on the test set")
    calib = runtime.load_calibration(split, task, model)
    rel = runtime.reliability(split, task, model, calib)
    if rel is not None:
        args = () if task == "binary" else ("confidence of predicted class", "accuracy")
        st.altair_chart(charts.reliability(rel, *args), width="stretch", theme=None)
        T.note("Quantile bins, so each point holds the same number of flows. On the dashed line the score is a probability.")
    else:
        img = data.image("extension", split, task, f"reliability_{model}.png")
        if img:
            st.image(str(img))
    T.label("All calibrators, test set")
    cols = ["method", "ece", "brier", "log_loss"] + (["mean_p"] if task == "binary" else ["mean_confidence", "accuracy"])
    st.dataframe(r[[c for c in cols if c in r.columns]], hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in cols[1:]})

with right:
    if task != "binary":
        T.note("Cost-sensitive thresholds are evaluated for the binary task.")
    else:
        c = costs[(costs["split"] == split) & (costs["task"] == task) & (costs["model"] == model)]
        T.label("Cost by threshold policy")
        st.altair_chart(charts.cost_curves(c, ratio), width="stretch", theme=None)
        at = c[c["ratio"] == ratio].copy()
        at["policy"] = at["policy"].map(charts.POLICY_LABELS)
        T.label(f"At {ratio}× ")
        st.dataframe(
            at[["policy", "threshold", "cost_per_1000", "normalised_cost", "recall_attack", "false_positive_rate"]]
            .sort_values("cost_per_1000"),
            hide_index=True,
            column_config={
                "threshold": st.column_config.NumberColumn(format="%.3f"),
                "cost_per_1000": st.column_config.NumberColumn("cost / 1000", format="%.1f"),
                "normalised_cost": st.column_config.NumberColumn("normalised", format="%.3f"),
                "recall_attack": st.column_config.NumberColumn("recall", format="%.3f"),
                "false_positive_rate": st.column_config.NumberColumn("FPR", format="%.4f"),
            },
        )
        T.note("Bayes (calibrated): alert when calibrated P(attack) ≥ 1 / (1 + ratio). Oracle: best threshold chosen on "
               "the test set itself, a lower bound no real policy can reach.")
