"""Overview: the research question and the headline numbers, each linking to its page."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from dashboard import charts, data
from dashboard import theme as T

st.html('<div class="xa-meta">MLST 2026/27 · EXPLAINABLE AI FOR NETWORK INTRUSION DETECTION</div>')
st.title("Does the model generalise across time and networks?")
st.html(
    '<p class="xa-why">Four models (logistic regression, random forest, XGBoost, MLP) classify network flows '
    "from CIC-IDS2017 and UNSW-NB15 as benign or attack, and by attack type. SHAP explains each decision, "
    "a cross-dataset test measures distribution shift, and calibrated probabilities with a cost-based threshold "
    "decide what becomes an alert.</p>"
)

summ = data.results_summary()
shift = data.shift_results()
costs = data.costs_table()
cal = data.calibration_table()

if summ is None:
    st.info("No results yet. Run `python src/train.py --all --sample-frac 0.1` first.")
    st.stop()

binary = summ[summ["task"] == "binary"]


def best(split: str, metric: str = "f1_macro"):
    d = binary[binary["split"] == split]
    return d.loc[d[metric].idxmax()] if len(d) else None


kpi = []
rnd, tim = best("cic_random"), best("cic_time")
if rnd is not None:
    kpi.append((T.fmt(rnd["f1_macro"]), f"F1-macro, CIC random ({charts.SHORT[rnd['model']]})"))
if tim is not None:
    kpi.append((T.fmt(tim["f1_macro"]), f"F1-macro, CIC time split ({charts.SHORT[tim['model']]})"))
uns = best("unsw_official")
if uns is not None:
    kpi.append((T.fmt(uns["f1_macro"]), f"F1-macro, UNSW official ({charts.SHORT[uns['model']]})"))
if shift is not None:
    cross = shift[shift["setting"] == "cross"]
    if len(cross):
        kpi.append((T.fmt(cross["f1_macro"].max()), "best F1-macro, cross-dataset"))
T.kpis(kpi)

left, right = st.columns([3, 2], gap="large")

with left:
    T.label("Binary F1-macro on the test sets")
    d = binary.copy()
    d["split_label"] = d["split"].map(data.split_label)
    st.altair_chart(charts.metric_bars(d, "f1_macro", "F1-macro"), width="stretch", theme=None)
    T.note("Cross-dataset rows use the 10 harmonised features only.")

with right:
    T.label("What the numbers say")
    points = []
    if rnd is not None and tim is not None:
        points.append((
            "Time matters",
            f"The best model drops from F1-macro {rnd['f1_macro']:.3f} on a random split to {tim['f1_macro']:.3f} "
            f"when it is trained on Monday–Wednesday and tested on Thursday–Friday, which contain new attack types.",
            "views/models.py",
        ))
    if shift is not None:
        x = shift[shift["model"] == "xgb"].pivot_table(index="direction", columns="setting", values="f1_macro")
        if {"in_domain", "cross"} <= set(x.columns) and len(x):
            worst = x["cross"].idxmin()
            points.append((
                "Networks matter more",
                f"Trained on one dataset and tested on the other, XGBoost falls from F1-macro "
                f"{x.loc[worst, 'in_domain']:.3f} to {x.loc[worst, 'cross']:.3f} "
                f"({worst.replace('_to_', ' → ').upper()}).",
                "views/shift.py",
            ))
    if costs is not None:
        main = costs[(costs["ratio"] == 10) & costs["policy"].isin(["f1", "bayes_calibrated"])]
        p = main.pivot_table(index=["split", "task", "model"], columns="policy", values="cost_per_1000")
        if {"f1", "bayes_calibrated"} <= set(p.columns) and len(p):
            share = float((p["bayes_calibrated"] < p["f1"]).mean())
            med = float(((p["f1"] - p["bayes_calibrated"]) / p["f1"]).median())
            points.append((
                "Price the mistakes",
                f"When a missed attack costs 10 false alarms, the cost-based threshold beats the best-F1 threshold "
                f"in {share:.0%} of runs (median saving {med:.0%}).",
                "views/calibration.py",
            ))
    if cal is not None:
        t = cal[(cal["eval_set"] == "test") & (cal["task"] == "binary")]
        raw = t[t["method"] == "raw"].set_index(["split", "model"])["ece"]
        bestm = t[t["method"] == t["best_method"]].set_index(["split", "model"])["ece"]
        if len(raw) and len(bestm):
            points.append((
                "Calibration has limits",
                f"Mean ECE goes from {raw.mean():.3f} to {bestm.reindex(raw.index).mean():.3f}: well-matched splits "
                f"had little to fix, and shifted ones cannot be fixed from validation data.",
                "views/calibration.py",
            ))
    for title, body, page in points:
        st.html(f'<div style="margin:0 0 4px 0;font-weight:500;color:{T.TEXT}">{escape(title)}</div>'
                f'<div class="xa-note" style="font-size:13px;color:{T.TEXT_2}">{escape(body)}</div>')
        st.page_link(page, label="Open", icon=":material/arrow_forward:")

st.divider()
T.label("Try it")
st.page_link("views/explorer.py", label="Open the flow explorer: pick an alert and see why the model raised it",
             icon=":material/manage_search:")
