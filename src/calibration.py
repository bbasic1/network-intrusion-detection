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
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar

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


# ---------------------------------------------------------------------------
# Binary calibrators: fit(p, y) on validation rows, transform(p) anywhere
# ---------------------------------------------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    p = _clip(p)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class PlattCalibrator:
    """q = sigmoid(a * logit(p) + b), fitted by maximum likelihood.

    Uses Platt's smoothed targets (N+ + 1) / (N+ + 2) and 1 / (N- + 2) so that a
    perfectly separated validation set does not push the scores to exactly 0 or 1.
    """

    name = "platt"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        z = _logit(p)
        y = np.asarray(y)
        n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

        def nll(w):
            s = w[0] * z + w[1]
            # log(1 + e^s) - t * s, written to stay finite for large |s|
            loss = np.logaddexp(0, s) - t * s
            q = _sigmoid(s)
            grad = np.array([np.mean((q - t) * z), np.mean(q - t)])
            return float(np.mean(loss)), grad

        res = minimize(nll, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
        self.a_, self.b_ = (float(v) for v in res.x)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a_ * _logit(p) + self.b_)


class IsotonicCalibrator:
    """Non-parametric monotone mapping from score to probability."""

    name = "isotonic"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.iso_.fit(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.iso_.predict(np.asarray(p, dtype=np.float64))


class PriorCorrection:
    """Undo balanced class weights: move the odds from the training prior to the real one.

    With balanced sample weights the model is trained as if attacks made up
    ``train_prior`` = 50% of the flows. Bayes' rule gives the probability under the
    real attack rate pi:  odds_real = odds_model * (pi / (1 - pi)) / (0.5 / 0.5).
    Only pi is estimated (from the labels passed to fit); the shape of the score is kept.
    """

    name = "prior"

    def __init__(self, train_prior: float = 0.5):
        self.train_prior = train_prior

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PriorCorrection":
        self.prior_ = float(np.clip(np.mean(y), EPS, 1 - EPS))
        tp = self.train_prior
        self.shift_ = np.log(self.prior_ / (1 - self.prior_)) - np.log(tp / (1 - tp))
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(_logit(p) + self.shift_)


BINARY_CALIBRATORS = {
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
    "prior": PriorCorrection,
}


def fit_binary_calibrator(name: str, p: np.ndarray, y: np.ndarray):
    if name not in BINARY_CALIBRATORS:
        raise ValueError(f"unknown calibrator '{name}', expected one of {list(BINARY_CALIBRATORS)}")
    return BINARY_CALIBRATORS[name]().fit(p, y)


# ---------------------------------------------------------------------------
# Multiclass: metrics on the predicted class, temperature scaling
# ---------------------------------------------------------------------------


def _normalise(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=np.float64), EPS, None)
    return P / P.sum(axis=1, keepdims=True)


def multiclass_brier(y: np.ndarray, P: np.ndarray) -> float:
    """Sum over classes of the squared error, averaged over rows (0 = perfect, 2 = worst)."""
    P = np.asarray(P, dtype=np.float64)
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def multiclass_log_loss(y: np.ndarray, P: np.ndarray) -> float:
    P = _normalise(P)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def top_label(y: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(confidence of the predicted class, 1 if that prediction is correct)."""
    P = np.asarray(P)
    pred = P.argmax(axis=1)
    return P.max(axis=1), (pred == np.asarray(y)).astype(np.float64)


def classwise_ece(y: np.ndarray, P: np.ndarray, n_bins: int = N_BINS) -> float:
    """Mean one-vs-rest ECE over the classes that occur in y."""
    P = np.asarray(P)
    vals = [
        calibration_errors((np.asarray(y) == k).astype(float), P[:, k], n_bins)[0]
        for k in np.unique(y)
    ]
    return float(np.mean(vals))


def multiclass_calibration_metrics(y: np.ndarray, P: np.ndarray, n_bins: int = N_BINS) -> dict:
    conf, correct = top_label(y, P)
    ece, mce = calibration_errors(correct, conf, n_bins)
    return {
        "brier": multiclass_brier(y, P),
        "log_loss": multiclass_log_loss(y, P),
        "ece": ece,  # top-label ECE: confidence vs accuracy
        "mce": mce,
        "classwise_ece": classwise_ece(y, P, n_bins),
        "mean_confidence": float(conf.mean()),
        "accuracy": float(correct.mean()),
    }


class TemperatureScaling:
    """softmax(log P / T) with one temperature T > 0 fitted by maximum likelihood.

    T > 1 softens over-confident predictions, T < 1 sharpens under-confident ones.
    The predicted class never changes, so accuracy and F1 stay the same.
    """

    name = "temperature"

    def fit(self, P: np.ndarray, y: np.ndarray) -> "TemperatureScaling":
        L = np.log(_normalise(P))
        y = np.asarray(y)

        def nll(log_t):
            Z = L / np.exp(log_t)
            Z = Z - Z.max(axis=1, keepdims=True)
            return float(np.mean(np.log(np.exp(Z).sum(axis=1)) - Z[np.arange(len(y)), y]))

        res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        self.T_ = float(np.exp(res.x))
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        Z = np.log(_normalise(P)) / self.T_
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------

METHOD_COLORS = {
    "raw": "#d03b3b",
    "platt": "#257de0",
    "isotonic": "#00b894",
    "prior": "#f2a600",
    "temperature": "#257de0",
}
METHOD_LABELS = {
    "raw": "uncalibrated",
    "platt": "Platt",
    "isotonic": "isotonic",
    "prior": "prior correction",
    "temperature": "temperature scaling",
}


def plot_reliability(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    out_path,
    n_bins: int = N_BINS,
    strategy: str = "quantile",
    xlabel: str = "Mean predicted P(attack)",
    ylabel: str = "Observed attack rate",
) -> None:
    """Reliability diagram: one line per method, plus a histogram of the raw scores.

    curves: method name -> (y, p). The diagonal is perfect calibration. Quantile bins by
    default, because most scores are piled up near 0 and 1.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluate import GRID, TEXT, TEXT_2

    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(5.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--", label="perfect")
    for name, (y, p) in curves.items():
        b = reliability_bins(y, p, n_bins, strategy)
        b = b[b["count"] > 0]
        ece, _ = calibration_errors(y, p, n_bins, "uniform")
        ax.plot(
            b["mean_pred"], b["frac_pos"], marker="o", ms=3.5, lw=1.6,
            color=METHOD_COLORS.get(name, TEXT_2),
            label=f"{METHOD_LABELS.get(name, name)} (ECE {ece:.3f})",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    y0, p0 = next(iter(curves.values()))
    axh.hist(np.asarray(p0), bins=np.linspace(0, 1, 41), color=METHOD_COLORS["raw"], alpha=0.8)
    axh.set_yscale("log")
    axh.set_xlabel(xlabel, color=TEXT_2)
    axh.set_ylabel("rows", color=TEXT_2, fontsize=8)
    for a in (ax, axh):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
