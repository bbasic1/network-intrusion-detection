"""Cost-sensitive evaluation and decision thresholds for the binary task.

F1 treats a missed attack and a false alarm as equally bad. In a security operations
centre they are not: a missed attack (false negative) can mean a breach, a false alarm
(false positive) costs an analyst a few minutes. We write that down as a cost matrix

                    predicted benign   predicted attack
    true benign          c_tn               c_fp        (false alarm)
    true attack          c_fn               c_tp        (missed attack)

with c_tn = c_tp = 0 and c_fp = 1 by default, so c_fn is the *cost ratio*: how many
false alarms one missed attack is worth. The report uses 10 as the main setting and
sweeps 1 to 1000.

Thresholds compared (all on P(attack)):
    bayes         t* = c_fp / (c_fp + c_fn): the cost-optimal rule *if* the probabilities
                  are calibrated (Elkan, 2001). No tuning needed, but only as good as the
                  calibration.
    min-cost      the threshold with the lowest total cost on held-out validation rows.
                  Works on any score (only the ranking matters) but needs labelled data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostMatrix:
    c_fn: float = 10.0  # missed attack
    c_fp: float = 1.0  # false alarm
    c_tp: float = 0.0  # caught attack (e.g. cost of the investigation itself)
    c_tn: float = 0.0  # benign flow let through

    @classmethod
    def from_ratio(cls, ratio: float) -> "CostMatrix":
        """Missed attack costs ``ratio`` false alarms."""
        return cls(c_fn=float(ratio), c_fp=1.0)

    def label(self) -> str:
        return f"FN:FP = {self.c_fn:g}:{self.c_fp:g}"


def confusion_counts(y: np.ndarray, y_pred: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    return {
        "tp": int(np.sum(y & y_pred)),
        "fp": int(np.sum(~y & y_pred)),
        "fn": int(np.sum(y & ~y_pred)),
        "tn": int(np.sum(~y & ~y_pred)),
    }


def total_cost(y: np.ndarray, y_pred: np.ndarray, cm: CostMatrix) -> float:
    c = confusion_counts(y, y_pred)
    return float(cm.c_fn * c["fn"] + cm.c_fp * c["fp"] + cm.c_tp * c["tp"] + cm.c_tn * c["tn"])


def cost_per_1000(y: np.ndarray, y_pred: np.ndarray, cm: CostMatrix) -> float:
    """Average cost per 1000 flows, comparable across test sets of different size."""
    return 1000.0 * total_cost(y, y_pred, cm) / max(len(y), 1)


def trivial_cost(y: np.ndarray, cm: CostMatrix) -> float:
    """Cost of the better of the two no-model policies: flag nothing or flag everything."""
    y = np.asarray(y)
    none = total_cost(y, np.zeros_like(y), cm)
    every = total_cost(y, np.ones_like(y), cm)
    return min(none, every)


def normalised_cost(y: np.ndarray, y_pred: np.ndarray, cm: CostMatrix) -> float:
    """Total cost / cost of the best trivial policy. 0 = perfect, 1 = no better than no model."""
    return total_cost(y, y_pred, cm) / max(trivial_cost(y, cm), 1e-12)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


def bayes_threshold(cm: CostMatrix) -> float:
    """Flag a flow when P(attack) >= this. Assumes calibrated probabilities."""
    gain_fp = cm.c_fp - cm.c_tn  # what a false alarm costs on top of letting benign through
    gain_fn = cm.c_fn - cm.c_tp  # what a miss costs on top of catching it
    return float(gain_fp / (gain_fp + gain_fn))


def cost_by_threshold(y: np.ndarray, p: np.ndarray, cm: CostMatrix) -> tuple[np.ndarray, np.ndarray]:
    """Total cost of every distinct threshold on p, in one pass.

    Returns (thresholds, costs). Rule: flag when p >= threshold. Thresholds are the
    midpoints between neighbouring distinct scores (plus "flag all" at 0 and
    "flag none" above the highest score), so a chosen threshold does not sit exactly
    on one validation row's score.
    """
    y = np.asarray(y).astype(np.float64)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    n_pos, n_neg = ys.sum(), len(ys) - ys.sum()

    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # last position of every run of equal scores: ties are flagged together
    last = np.r_[np.flatnonzero(ps[1:] != ps[:-1]), len(ps) - 1]
    tp, fp = tp[last], fp[last]
    nxt = np.r_[ps[last[:-1] + 1], -np.inf]
    thr = np.where(np.isfinite(nxt), (ps[last] + nxt) / 2, 0.0)

    cost = cm.c_fn * (n_pos - tp) + cm.c_fp * fp + cm.c_tp * tp + cm.c_tn * (n_neg - fp)
    cost_none = cm.c_fn * n_pos + cm.c_tn * n_neg
    thr = np.r_[np.nextafter(ps[0], np.inf) if len(ps) else 1.0, thr]
    cost = np.r_[cost_none, cost]
    return thr, cost


def min_cost_threshold(y: np.ndarray, p: np.ndarray, cm: CostMatrix) -> float:
    """Threshold with the lowest total cost on (y, p) - tune it on validation rows."""
    thr, cost = cost_by_threshold(y, p, cm)
    return float(thr[int(np.argmin(cost))])
