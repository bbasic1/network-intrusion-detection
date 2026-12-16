"""Probability calibration: metrics, calibrators and reliability diagrams.

A model is *calibrated* when its predicted probabilities can be read as frequencies:
of all flows that get P(attack) = 0.8, about 80% should really be attacks. Our models
are trained with balanced class weights (src/models.py), which on purpose pushes the
attack probability up for the minority class, so their raw scores are good for ranking
(ROC-AUC, PR-AUC) but not necessarily honest probabilities. Calibration matters as soon
as the probability itself is used: the dashboard shows it to an analyst, and the
cost-sensitive threshold in src/costs.py assumes it.

Metrics (lower is better for all of them)
    Brier score   mean squared error between probability and outcome
    log loss      negative log-likelihood
    ECE           expected calibration error: |mean predicted - observed frequency| per
                  probability bin, weighted by the share of rows in the bin
    MCE           maximum calibration error: the worst bin

Calibrators (all fitted on held-out validation rows, never on training rows)
    platt         logistic regression on the logit of the score (Platt, 1999)
    isotonic      monotone step function (Zadrozny & Elkan, 2002)
    prior         undo the class weighting: rescale the odds from the balanced 50/50
                  training prior to the real attack rate (Elkan, 2001). No fitting.
    temperature   multiclass: divide the log-probabilities by one temperature T
                  (Guo et al., 2017)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6
N_BINS = 15


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)


# ---------------------------------------------------------------------------
# Binary metrics
# ---------------------------------------------------------------------------


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def log_loss_binary(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(
    y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS, strategy: str = "uniform"
) -> pd.DataFrame:
    """Rows per probability bin: count, mean predicted probability, observed frequency.

    strategy="uniform": equal-width bins on [0, 1] (the usual reliability diagram).
    strategy="quantile": bins with (about) the same number of rows each. Useful when
    almost all scores sit near 0 or 1, as they do for the tree models.
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError(f"unknown strategy '{strategy}'")

    # bin k holds edges[k] <= p < edges[k+1]; p == 1 goes into the last bin
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        m = idx == k
        n = int(m.sum())
        rows.append({
            "bin_lo": edges[k],
            "bin_hi": edges[k + 1],
            "count": n,
            "mean_pred": float(p[m].mean()) if n else np.nan,
            "frac_pos": float(y[m].mean()) if n else np.nan,
        })
    return pd.DataFrame(rows)


def calibration_errors(
    y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS, strategy: str = "uniform"
) -> tuple[float, float]:
    """(ECE, MCE) from the reliability bins."""
    b = reliability_bins(y, p, n_bins, strategy)
    b = b[b["count"] > 0]
    gap = (b["mean_pred"] - b["frac_pos"]).abs()
    ece = float(np.sum(gap * b["count"]) / b["count"].sum())
    return ece, float(gap.max())


def binary_calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> dict:
    ece, mce = calibration_errors(y, p, n_bins, "uniform")
    ece_q, _ = calibration_errors(y, p, n_bins, "quantile")
    return {
        "brier": brier_score(y, p),
        "log_loss": log_loss_binary(y, p),
        "ece": ece,
        "ece_quantile": ece_q,
        "mce": mce,
        "mean_p": float(np.mean(p)),
        "attack_rate": float(np.mean(y)),
    }
