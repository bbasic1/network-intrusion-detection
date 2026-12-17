"""Flow explorer: alert queue, one flow's calibrated score and its SHAP explanation,
and the cost setting that decides what becomes an alert."""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts, data, runtime
from dashboard import theme as T
from dashboard.explain_text import fmt_value, outcome_note, summary

RATIOS = [1, 2, 5, 10, 20, 50, 100]
DEFAULT_RATIO = 10

runs = runtime.explorer_runs()
if not runs:
    st.title("Flow explorer")
    st.info(
        "No SHAP samples found. The explorer needs the saved models and the SHAP samples:\n\n"
        "```\npython src/train.py --all --sample-frac 0.1\npython src/explain.py\npython src/extension.py\n```"
    )
    st.stop()

# -- which model --------------------------------------------------------------------

splits = [s for s in data.SPLIT_ORDER if any(r[0] == s for r in runs)]
head_l, head_r = st.columns([3, 2], vertical_alignment="bottom")
with head_r:
    c1, c2, c3 = st.columns([2.2, 1.2, 1])
    split = c1.selectbox("Data", splits, format_func=data.split_label, key="xp_split")
    tasks = [t for t in ("binary", "multiclass") if (split, t) in {(r[0], r[1]) for r in runs}]
    task = c2.selectbox("Task", tasks, key="xp_task")
    models = [m for m in runtime.EXPLAINED_MODELS if (split, task, m) in runs]
    model = c3.selectbox("Model", models, format_func=lambda m: charts.SHORT[m], key="xp_model")

sample = runtime.load_sample(split, task, model)
calib = runtime.load_calibration(split, task, model)
calib_name = calib["method"] if calib else "none"

with head_l:
    st.html(
        f'<div class="xa-meta">{escape(data.split_label(split)).upper()} · {task.upper()} · TEST SAMPLE '
        f'{len(sample.test_row):,} FLOWS</div>'
    )

# -- cost setting (decides the threshold, so it comes first) --------------------------

if "xp_ratio" not in st.session_state:
    st.session_state.xp_ratio = DEFAULT_RATIO

costs_all = data.costs_table()
run_costs = None
if costs_all is not None:
    run_costs = costs_all[(costs_all["split"] == split) & (costs_all["task"] == task) & (costs_all["model"] == model)]
    if run_costs.empty:
        run_costs = None

ratio = st.session_state.xp_ratio
threshold = runtime.bayes_threshold(ratio)

# -- KPI strip ------------------------------------------------------------------------

summ = data.results_summary()
srow = None
if summ is not None:
    m = summ[(summ["split"] == split) & (summ["task"] == task) & (summ["model"] == model)]
    srow = m.iloc[0] if len(m) else None

kpi = []
if run_costs is not None and (run_costs["ratio"] == ratio).any():
    c = run_costs[(run_costs["ratio"] == ratio) & (run_costs["policy"] == "bayes_calibrated")].iloc[0]
    f1 = 2 * c["precision_attack"] * c["recall_attack"] / max(c["precision_attack"] + c["recall_attack"], 1e-12)
    kpi += [(T.fmt(f1), "F1 at this threshold"), (T.fmt(c["recall_attack"]), "recall"),
            (T.fmt(c["precision_attack"]), "precision"), (T.fmt(c["false_positive_rate"], 4), "false-positive rate"),
            (T.fmt(c["cost_per_1000"], 1), "cost / 1,000 flows")]
if srow is not None:
    kpi.insert(1, (T.fmt(srow["pr_auc"]), "PR-AUC"))
    if not kpi[0][1].startswith("F1"):
        kpi.insert(0, (T.fmt(srow["f1_macro"]), "F1-macro"))
if kpi:
    T.kpis(kpi)
st.caption("Metrics on the full test set. The queue below is the SHAP sample, stratified by class, so it over-represents rare attacks.")

# -- three panes ---------------------------------------------------------------------

left, mid, right = st.columns([1.45, 2.6, 1.3], gap="large")

with right:
    T.label("Cost of a missed attack")
    st.select_slider("Missed attack = … false alarms", RATIOS, key="xp_ratio",
                     format_func=lambda r: f"{r}×", label_visibility="collapsed")
    st.html(
        f'<div class="xa-note">One missed attack is worth <b style="color:{T.TEXT}">{ratio}</b> false alarms. '
        f'With calibrated probabilities the cheapest rule is to alert when P(attack) ≥ 1 / (1 + {ratio}) = '
        f'<span class="mono" style="color:{T.ACCENT}">{threshold:.3f}</span>.</div>'
    )
    if run_costs is not None:
        st.altair_chart(charts.cost_curves(run_costs, ratio), width="stretch", theme=None)
        T.note("Normalised cost on the test set: 1 = no better than the best trivial rule (flag nothing or everything).")
    rel = runtime.reliability(split, task, model, calib)
    cal_tab = data.calibration_table()
    ece_txt = ""
    if cal_tab is not None:
        ct = cal_tab[(cal_tab["split"] == split) & (cal_tab["task"] == task) & (cal_tab["model"] == model)
                     & (cal_tab["eval_set"] == "test")]
        if len(ct):
            best = ct["best_method"].iloc[0]
            raw_ece = ct.loc[ct["method"] == "raw", "ece"]
            best_ece = ct.loc[ct["method"] == best, "ece"]
            if len(raw_ece) and len(best_ece):
                ece_txt = f"ECE {raw_ece.iloc[0]:.3f} → {best_ece.iloc[0]:.3f} ({best})"
    st.html(f'<div class="xa-label" style="margin-top:18px">Reliability <span style="float:right;letter-spacing:0;text-transform:none">{escape(ece_txt)}</span></div>')
    if rel is not None:
        if sample.binary:
            st.altair_chart(charts.reliability(rel), width="stretch", theme=None)
        else:
            st.altair_chart(charts.reliability(rel, "confidence of predicted class", "accuracy"),
                            width="stretch", theme=None)
    else:
        img = data.image("extension", split, task, f"reliability_{model}.png")
        if img:
            st.image(str(img))
        else:
            T.note("No test predictions found (reports/results/.../predictions.npz).")

queue = runtime.build_queue(sample, calib, threshold)

with left:
    n_alerts = int(queue["alert"].sum())
    st.html(f'<div class="xa-label">Queue <span style="float:right;letter-spacing:0">{n_alerts} / {len(queue)}</span></div>')
    show = st.segmented_control("Show", ["Alerts", "Mistakes", "All"], default="Alerts", key="xp_show",
                                label_visibility="collapsed") or "Alerts"
    if show == "Alerts":
        view = queue[queue["alert"]]
    elif show == "Mistakes":
        view = queue[queue["outcome"].isin(["false alarm", "missed"])]
    else:
        view = queue
    view = view.reset_index(drop=True)
    if view.empty:
        T.note("Nothing to show at this threshold.")
        st.stop()
    event = st.dataframe(
        view[["flow", "p_attack", "outcome"] if sample.binary else ["flow", "predicted", "p_attack", "outcome"]],
        hide_index=True, height=640, on_select="rerun", selection_mode="single-row", key="xp_queue",
        column_config={
            "flow": st.column_config.TextColumn("Flow", width=70),
            "predicted": st.column_config.TextColumn("Predicted", width=90),
            "p_attack": st.column_config.NumberColumn("P(attack)", format="%.2f", width=70),
            "outcome": st.column_config.TextColumn("vs. label", width=90),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    pick = view.iloc[rows[0]] if rows else view.iloc[0]

i = int(pick["i"])
P = runtime.calibrated(sample.proba, calib, sample.binary)
j = runtime.explained_output(sample, i, P)
contrib = runtime.contributions(sample, i, j, k=8)
target = "attack" if sample.binary else sample.output_names[j]
pa = float(pick["p_attack"])
alert = bool(pick["alert"])

with mid:
    color = T.ATTACK if alert else T.TEXT
    st.html(
        f'<div class="xa-verdict"><div><div class="xa-meta">{escape(pick["flow"])} · test row {int(sample.test_row[i]):,}'
        f' · {escape(data.model_label(model))}</div><h2>{escape(str(pick["predicted"]))}</h2></div>'
        f'<div style="display:flex;gap:28px;align-items:flex-end">'
        f'<div><div class="xa-score" style="color:{color}">{pa:.2f}</div><div class="xa-score-cap">P(attack), calibrated ({escape(calib_name)})</div></div>'
        f'<div><div class="xa-score" style="color:{T.FAINT};font-weight:400">{float(pick["p_raw"]):.2f}</div><div class="xa-score-cap">raw score</div></div>'
        f'</div></div>'
    )
    st.html(f'<p class="xa-why">{escape(summary(contrib, pa, threshold, target))}</p>')
    text, kind = outcome_note(str(pick["truth"]), alert, runtime.BENIGN_NAMES)
    pill = "attack" if kind == "warn" else "benign"
    st.html(f'<span class="xa-pill {pill}">{escape(text)}</span>')

    st.html(
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin:22px 0 4px 0">'
        f'<div class="xa-label" style="margin:0">How the score is built · SHAP</div>'
        + T.legend([(T.ATTACK, f"toward {target}"), (T.BENIGN, f"away from {target}")]) + "</div>"
    )
    st.altair_chart(charts.waterfall(contrib, float(sample.base[j]), sample.units), width="stretch", theme=None)
    T.note(
        f"SHAP in {sample.units}. Base value = the model's average output on the background data; each row adds one "
        f"feature's contribution and the last row is this flow's {'margin' if sample.units == 'log-odds' else 'score'} "
        f"before calibration."
        + ("" if sample.binary else f" Multiclass: the explanation is for the predicted class ({target}).")
    )
    with st.expander("All feature values of this flow"):
        vals = pd.DataFrame({
            "feature": sample.feature_names,
            "value": [fmt_value(sample.raw.iloc[i, f]) if f < sample.raw.shape[1] else "?"
                      for f in range(len(sample.feature_names))],
            "SHAP": sample.values[i, :, j],
        }).sort_values("SHAP", key=np.abs, ascending=False)
        st.dataframe(vals, hide_index=True,
                     column_config={"SHAP": st.column_config.NumberColumn(format="%+.3f")})
