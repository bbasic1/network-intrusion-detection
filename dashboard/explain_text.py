"""Plain-language summary of one explanation, for the analyst reading the flow explorer.

Built only from the numbers on screen (probability, threshold, top SHAP contributions),
so it never claims more than the model's own explanation shows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fmt_value(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "?"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if x == int(x) and abs(x) < 1e12:
        return f"{int(x):,}"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.3g}"


def _join(parts: list[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _features(rows: pd.DataFrame, n: int) -> str:
    return _join([f"{r.feature} = {fmt_value(r.value)}" for r in rows.head(n).itertuples()])


def summary(
    contrib: pd.DataFrame,
    p_attack: float,
    threshold: float,
    target: str = "attack",
    n: int = 2,
) -> str:
    """Two or three sentences: decision, what pushed toward it, what pushed against it.

    contrib: feature, value, shap (the "N other features" row, if any, is ignored).
    target:  what positive SHAP values push toward ("attack" or a class name).
    """
    feats = contrib[~contrib["feature"].str.endswith(" other features")]
    pos = feats[feats["shap"] > 0].sort_values("shap", ascending=False)
    neg = feats[feats["shap"] < 0].sort_values("shap")

    alert = p_attack >= threshold
    verdict = (
        f"P(attack) is {p_attack:.2f}, at or above the alert threshold of {threshold:.2f}, so this flow is raised as an alert."
        if alert else
        f"P(attack) is {p_attack:.2f}, below the alert threshold of {threshold:.2f}, so no alert is raised."
    )
    parts = [verdict]
    if len(pos):
        parts.append(f"The strongest signals toward {target} are {_features(pos, n)}.")
    if len(neg):
        parts.append(f"Pulling the other way: {_features(neg, 1)}.")
    return " ".join(parts)


def outcome_note(truth: str, alert: bool, benign_names: set[str]) -> tuple[str, str]:
    """(text, kind) comparing the decision with the label; kind is ok / warn."""
    is_attack = truth not in benign_names
    if alert and is_attack:
        return f"Labelled {truth}: caught.", "ok"
    if alert and not is_attack:
        return f"Labelled {truth}: false alarm.", "warn"
    if not alert and is_attack:
        return f"Labelled {truth}: missed attack.", "warn"
    return f"Labelled {truth}: correctly let through.", "ok"
