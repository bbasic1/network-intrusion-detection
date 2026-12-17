"""Shift test: train on one dataset, test on the other, and look at why it breaks."""

from __future__ import annotations

from html import escape

import streamlit as st

from dashboard import charts, data
from dashboard import theme as T

st.title("Distribution shift")
st.html(
    '<p class="xa-why">Same 10 harmonised flow features on both datasets. <b>Cross</b> keeps the threshold from the '
    "source validation set (realistic: no labels on the new network); <b>cross, re-tuned</b> picks the best threshold "
    "on the target itself (an optimistic upper bound). If re-tuning rescues the model, the scores only moved; if it "
    "does not, the ranking itself broke.</p>"
)

res = data.shift_results()
if res is None:
    st.info("No shift results yet. Run `python src/shift_test.py`.")
    st.stop()

dom = data.domain_classifier()
xgb = res[res["model"] == "xgb"].pivot_table(index="direction", columns="setting", values=["f1_macro", "roc_auc"])
kpi = []
for direction in ("cic_to_unsw", "unsw_to_cic"):
    if direction in xgb.index and ("f1_macro", "cross") in xgb.columns:
        name = direction.replace("_to_", " → ").upper()
        kpi.append((f"{xgb.loc[direction, ('f1_macro', 'in_domain')]:.3f} → {xgb.loc[direction, ('f1_macro', 'cross')]:.3f}",
                    f"XGBoost F1-macro, {name}"))
        kpi.append((T.fmt(xgb.loc[direction, ("roc_auc", "cross")]), f"cross ROC-AUC, {name}"))
if dom:
    kpi.append((T.fmt(dom["roc_auc"], 4), "ROC-AUC of telling the datasets apart"))
T.kpis(kpi)

cols = st.columns(2, gap="large")
for col, (direction, g) in zip(cols, res.groupby("direction", sort=False)):
    with col:
        T.label(f"{g['source'].iloc[0]} → {g['target'].iloc[0]}")
        st.altair_chart(charts.shift_f1(g), width="stretch", theme=None)
        attack_rate = g.loc[g["setting"] == "cross", "attack_rate_test"]
        if len(attack_rate):
            T.note(f"Attack rate of the target: {attack_rate.iloc[0]:.1%}. "
                   f"Flagging everything would give F1 (attack) {2 * attack_rate.iloc[0] / (1 + attack_rate.iloc[0]):.2f}.")

st.divider()
a, b = st.columns([3, 2], gap="large")
fs = data.feature_shift()
with a:
    T.label("Which features move between the datasets")
    if fs is not None:
        st.altair_chart(charts.feature_shift(fs), width="stretch", theme=None)
with b:
    T.label("Reading it")
    if fs is not None:
        flips = fs[fs["direction_flips"].astype(str).str.lower() == "true"]["feature"].tolist()
        top = fs.sort_values("ks_all", ascending=False)["feature"].head(3).tolist()
        st.html(
            f'<div class="xa-note" style="font-size:13px;color:{T.TEXT_2};line-height:1.6">'
            f"The largest gaps are in <span class='mono'>{escape(', '.join(top))}</span>. "
            + (f"For <span class='mono'>{escape(', '.join(flips))}</span> the attack/benign relationship points the "
               "opposite way on the two datasets, so a rule learned on one is wrong on the other, whatever the threshold."
               if flips else "No feature flips its attack/benign direction.")
            + "</div>"
        )
    if dom:
        T.note(f"A classifier separates CIC-IDS2017 from UNSW-NB15 flows with ROC-AUC {dom['roc_auc']:.4f} "
               f"(top feature: {dom['top_features'][0]}): the two networks barely overlap.")
    img = data.image("shift", "feature_distributions.png")
    if img:
        with st.expander("Feature distributions"):
            st.image(str(img))

with st.expander("All shift results"):
    st.dataframe(res, hide_index=True)
