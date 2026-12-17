"""Altair charts in the dashboard's dark style.

Text uses the theme's text colours, never a series colour; red/blue are kept for "pushes
toward attack / toward benign"; the accent (amber) marks the current choice.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from dashboard import theme as T
from dashboard.explain_text import fmt_value

SHORT = {"logreg": "LogReg", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP"}
POLICY_LABELS = {
    "f1": "best-F1",
    "default_0.5": "0.5",
    "bayes_raw": "Bayes (raw)",
    "bayes_calibrated": "Bayes (calibrated)",
    "min_cost": "min-cost (val)",
    "oracle": "oracle",
}
POLICY_COLORS = {
    "f1": "#338ced",
    "bayes_calibrated": T.ACCENT,
    "min_cost": "#00a888",
    "oracle": T.FAINT,
}


def style(chart: alt.Chart, height: int | None = None) -> alt.Chart:
    c = chart.properties(height=height) if height else chart
    return (
        c.configure(background="transparent", font=T.SANS)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=T.MUTED, titleColor=T.MUTED, gridColor=T.LINE, domainColor=T.LINE_2,
            tickColor=T.LINE_2, labelFont=T.MONO, titleFont=T.SANS, labelFontSize=11,
            titleFontSize=11, titleFontWeight="normal",
        )
        .configure_legend(
            labelColor=T.TEXT_2, titleColor=T.MUTED, labelFont=T.SANS, titleFont=T.SANS,
            labelFontSize=11, titleFontSize=11, titleFontWeight="normal", orient="top",
        )
        .configure_header(labelColor=T.TEXT_2, titleColor=T.MUTED, labelFont=T.SANS)
    )


def waterfall(contrib: pd.DataFrame, base: float, units: str) -> alt.Chart:
    """SHAP waterfall: base value, one floating bar per feature, model output."""
    rows = [{"label": "Base value", "start": base, "end": base, "kind": "base", "shown": f"{base:.2f}"}]
    run = base
    for r in contrib.itertuples():
        rows.append({
            "label": r.feature + ("" if pd.isna(r.value) else f"  =  {fmt_value(r.value)}"),
            "start": run, "end": run + r.shap,
            "kind": "attack" if r.shap > 0 else "benign", "shown": f"{r.shap:+.2f}",
        })
        run += r.shap
    rows.append({"label": "Model output", "start": run, "end": run, "kind": "output", "shown": f"{run:.2f}"})
    df = pd.DataFrame(rows)
    df["order"] = np.arange(len(df))
    lo, hi = float(min(df["start"].min(), df["end"].min())), float(max(df["start"].max(), df["end"].max()))
    pad = (hi - lo) * 0.06 or 0.1
    x = alt.X("start:Q", title=f"SHAP ({units})", scale=alt.Scale(domain=[lo - pad, hi + pad], nice=False))
    y = alt.Y("label:N", sort=alt.EncodingSortField("order"), title=None,
              axis=alt.Axis(labelFont=T.SANS, labelFontSize=12, labelColor=T.TEXT, labelLimit=320))
    color = alt.Color(
        "kind:N", legend=None,
        scale=alt.Scale(domain=["attack", "benign", "base", "output"], range=[T.ATTACK, T.BENIGN, T.FAINT, T.ACCENT]),
    )
    tooltip = [alt.Tooltip("label:N", title="feature"), alt.Tooltip("shown:N", title="SHAP")]
    bars = alt.Chart(df[df["kind"].isin(["attack", "benign"])]).mark_bar(cornerRadius=3, height=16).encode(
        x=x, x2="end:Q", y=y, color=color, tooltip=tooltip)
    ticks = alt.Chart(df[df["kind"].isin(["base", "output"])]).mark_tick(thickness=3, size=18).encode(
        x=x, y=y, color=color, tooltip=tooltip)
    text = alt.Chart(df).mark_text(align="left", dx=6, font=T.MONO, fontSize=11, color=T.TEXT_2).encode(
        x=alt.X("right:Q"), y=y, text="shown:N").transform_calculate(right="max(datum.start, datum.end)")
    return style(alt.layer(bars, ticks, text), height=34 * len(df))


def cost_curves(costs: pd.DataFrame, ratio: float) -> alt.Chart:
    """Normalised cost by cost ratio for the main threshold policies; the rule marks the chosen ratio."""
    df = costs[costs["policy"].isin(POLICY_COLORS)].copy()
    df["policy_label"] = df["policy"].map(POLICY_LABELS)
    dom = [POLICY_LABELS[p] for p in POLICY_COLORS]
    base = alt.Chart(df).encode(
        x=alt.X("ratio:Q", title="a missed attack costs … false alarms", scale=alt.Scale(type="log"),
                axis=alt.Axis(values=[1, 10, 100, 1000], format="~s")),
        y=alt.Y("normalised_cost:Q", title="normalised cost", scale=alt.Scale(domain=[0, 1.5], clamp=True)),
        color=alt.Color("policy_label:N", title=None,
                        scale=alt.Scale(domain=dom, range=list(POLICY_COLORS.values())),
                        legend=alt.Legend(orient="bottom", columns=2, symbolSize=40)),
        tooltip=[alt.Tooltip("policy_label:N", title="policy"), alt.Tooltip("ratio:Q"),
                 alt.Tooltip("threshold:Q", format=".3f"), alt.Tooltip("cost_per_1000:Q", format=".1f", title="cost / 1000"),
                 alt.Tooltip("recall_attack:Q", format=".3f", title="recall")],
    )
    lines = base.mark_line(strokeWidth=2) + base.mark_point(size=40, filled=True)
    rule = alt.Chart(pd.DataFrame({"ratio": [ratio]})).mark_rule(color=T.ACCENT, strokeDash=[3, 3]).encode(x="ratio:Q")
    return style(alt.layer(rule, lines), height=230)


def reliability(bins: pd.DataFrame, xlabel: str = "predicted P(attack)", ylabel: str = "observed attack rate") -> alt.Chart:
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color=T.LINE_2, strokeDash=[3, 3]).encode(x="x:Q", y="y:Q")
    pts = alt.Chart(bins).mark_point(size=60, strokeWidth=1.5).encode(
        x=alt.X("mean_pred:Q", title=xlabel, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("frac_pos:Q", title=ylabel, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("scores:N", title=None, scale=alt.Scale(domain=["raw", "calibrated"], range=[T.MUTED, T.ACCENT])),
        fill=alt.Fill("scores:N", legend=None, scale=alt.Scale(domain=["raw", "calibrated"], range=["transparent", T.ACCENT])),
        tooltip=[alt.Tooltip("scores:N"), alt.Tooltip("mean_pred:Q", format=".3f"),
                 alt.Tooltip("frac_pos:Q", format=".3f"), alt.Tooltip("count:Q", format=",")],
    )
    return style(diag + pts, height=240)


def metric_bars(df: pd.DataFrame, metric: str, title: str) -> alt.Chart:
    """Grouped horizontal bars: one group per split, one bar per model (colour = model)."""
    d = df.copy()
    d["model_label"] = d["model"].map(SHORT)
    splits = list(d["split_label"].drop_duplicates())
    models = [SHORT[m] for m in SHORT if m in set(d["model"])]
    lo = max(0.0, float(d[metric].min()) - 0.05)
    enc = dict(
        y=alt.Y("split_label:N", sort=splits, title=None,
                axis=alt.Axis(labelFont=T.SANS, labelColor=T.TEXT, labelLimit=260, labelPadding=8)),
        yOffset=alt.YOffset("model_label:N", sort=models),
    )
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=2, height=13).encode(
        x=alt.X(f"{metric}:Q", title=title, scale=alt.Scale(domain=[lo, 1.0], clamp=True)),
        color=alt.Color("model_label:N", title=None, sort=models,
                        scale=alt.Scale(domain=list(SHORT.values()), range=[T.MODEL_COLORS[m] for m in SHORT])),
        tooltip=[alt.Tooltip("split_label:N", title="split"), alt.Tooltip("model_label:N", title="model"),
                 alt.Tooltip(f"{metric}:Q", format=".4f")],
        **enc,
    )
    vals = bars.mark_text(align="left", dx=4, font=T.MONO, fontSize=10).encode(
        text=alt.Text(f"{metric}:Q", format=".3f"), color=alt.value(T.TEXT_2))
    return style(alt.layer(bars, vals), height=len(splits) * len(models) * 19 + 24)


def importance(imp: pd.DataFrame, units: str, top: int = 15, mark: set[str] | None = None) -> alt.Chart:
    d = imp.head(top).copy()
    d["flag"] = d["feature"].isin(mark or set())
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=14).encode(
        x=alt.X("mean_abs_shap:Q", title=f"mean |SHAP| ({units})"),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelFont=T.SANS, labelColor=T.TEXT, labelLimit=280)),
        color=alt.condition(alt.datum.flag, alt.value(T.ACCENT), alt.value("#5b6068")),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("mean_abs_shap:Q", format=".4f"),
                 alt.Tooltip("share:Q", format=".1%")],
    )
    return style(bars, height=24 * len(d))


def confusion(cm: pd.DataFrame) -> alt.Chart:
    """Row-normalised confusion matrix (share of each true class), counts in the tooltip."""
    m = cm.copy()
    m.index = [str(i).removeprefix("true_") for i in m.index]
    m.columns = [str(c).removeprefix("pred_") for c in m.columns]
    long = m.reset_index(names="true").melt(id_vars="true", var_name="predicted", value_name="count")
    long["share"] = long["count"] / long.groupby("true")["count"].transform("sum").replace(0, np.nan)
    order = list(m.index)
    base = alt.Chart(long).encode(
        x=alt.X("predicted:N", sort=order, title="predicted", axis=alt.Axis(labelAngle=-40, labelFont=T.SANS)),
        y=alt.Y("true:N", sort=order, title="true", axis=alt.Axis(labelFont=T.SANS)),
    )
    heat = base.mark_rect(cornerRadius=2).encode(
        color=alt.Color("share:Q", legend=None, scale=alt.Scale(domain=[0, 1], range=[T.SURFACE, "#338ced"])),
        tooltip=[alt.Tooltip("true:N"), alt.Tooltip("predicted:N"), alt.Tooltip("count:Q", format=","),
                 alt.Tooltip("share:Q", format=".1%")],
    )
    text = base.mark_text(font=T.MONO, fontSize=11).encode(
        text=alt.Text("share:Q", format=".0%"),
        color=alt.condition(alt.datum.share > 0.5, alt.value("#ffffff"), alt.value(T.MUTED)),
    )
    side = max(220, 34 * len(order))
    return style((heat + text).properties(width=side, height=side))


def shift_f1(df: pd.DataFrame, metric: str = "f1_attack") -> alt.Chart:
    """One direction: F1 per model (groups) and evaluation setting (bars)."""
    from dashboard.data import SHIFT_SETTINGS

    d = df[df["setting"].isin(SHIFT_SETTINGS)].copy()
    d["setting_label"] = d["setting"].map(SHIFT_SETTINGS)
    d["model_label"] = d["model"].map(SHORT)
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=2, height=13).encode(
        x=alt.X(f"{metric}:Q", title="F1 (attack)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("model_label:N", title=None, sort=list(SHORT.values()),
                axis=alt.Axis(labelFont=T.SANS, labelColor=T.TEXT, labelPadding=8)),
        yOffset=alt.YOffset("setting_label:N", sort=list(SHIFT_SETTINGS.values())),
        color=alt.Color("setting_label:N", title=None, sort=list(SHIFT_SETTINGS.values()),
                        scale=alt.Scale(domain=list(SHIFT_SETTINGS.values()),
                                        range=["#5b6068", "#338ced", T.ATTACK, T.ACCENT])),
        tooltip=[alt.Tooltip("model_label:N", title="model"), alt.Tooltip("setting_label:N", title="setting"),
                 alt.Tooltip(f"{metric}:Q", format=".3f"), alt.Tooltip("roc_auc:Q", format=".3f", title="ROC-AUC"),
                 alt.Tooltip("pr_auc:Q", format=".3f", title="PR-AUC")],
    )
    vals = bars.mark_text(align="left", dx=4, font=T.MONO, fontSize=10).encode(
        text=alt.Text(f"{metric}:Q", format=".2f"), color=alt.value(T.TEXT_2))
    return style(alt.layer(bars, vals), height=4 * 4 * 19 + 24)


def feature_shift(fs: pd.DataFrame) -> alt.Chart:
    d = fs.sort_values("ks_all", ascending=False).copy()
    d["flips"] = d["direction_flips"].astype(str).str.lower().eq("true")
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=14).encode(
        x=alt.X("ks_all:Q", title="Kolmogorov–Smirnov distance, CIC vs UNSW", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelFont=T.MONO, labelColor=T.TEXT)),
        color=alt.Color("flips:N", title=None,
                        scale=alt.Scale(domain=[True, False], range=[T.ATTACK, "#5b6068"]),
                        legend=alt.Legend(labelExpr="datum.value ? 'attack/benign direction flips' : 'same direction'")),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("ks_all:Q", format=".2f", title="KS all"),
                 alt.Tooltip("ks_benign:Q", format=".2f", title="KS benign"),
                 alt.Tooltip("ks_attack:Q", format=".2f", title="KS attacks"),
                 alt.Tooltip("cic_attack_vs_benign:Q", format=".2f", title="CIC attack/benign median"),
                 alt.Tooltip("unsw_attack_vs_benign:Q", format=".2f", title="UNSW attack/benign median")],
    )
    return style(bars, height=26 * len(d))
