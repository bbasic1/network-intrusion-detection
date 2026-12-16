"""Checks for src/calibration.py and src/costs.py on synthetic data.

Run with  python tests/test_calibration_costs.py  (or pytest, if installed).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import (  # noqa: E402
    IsotonicCalibrator,
    PlattCalibrator,
    PriorCorrection,
    TemperatureScaling,
    binary_calibration_metrics,
    calibration_errors,
    multiclass_calibration_metrics,
)
from src.costs import (  # noqa: E402
    CostMatrix,
    bayes_threshold,
    cost_by_threshold,
    min_cost_threshold,
    normalised_cost,
    total_cost,
)

RNG = np.random.default_rng(0)


def calibrated_sample(n=20_000, rate=0.2):
    """Scores that are calibrated by construction: y ~ Bernoulli(p)."""
    p = RNG.beta(rate * 4, (1 - rate) * 4, size=n)
    y = (RNG.random(n) < p).astype(int)
    return y, p


def test_ece_small_for_calibrated_scores():
    y, p = calibrated_sample()
    ece, _ = calibration_errors(y, p)
    assert ece < 0.02, ece


def test_ece_large_for_overconfident_scores():
    y, p = calibrated_sample()
    p_bad = np.clip(p * 2.5, 0, 1)  # over-predicts attacks
    assert calibration_errors(y, p_bad)[0] > 0.1


def test_calibrators_repair_distorted_scores():
    y, p = calibrated_sample()
    # the kind of distortion balanced class weights cause: odds multiplied by 4
    z = np.log(p / (1 - p)) + np.log(4)
    p_bad = 1 / (1 + np.exp(-z))
    half = len(y) // 2
    raw = binary_calibration_metrics(y[half:], p_bad[half:])
    for cal in (PlattCalibrator(), IsotonicCalibrator()):
        q = cal.fit(p_bad[:half], y[:half]).transform(p_bad[half:])
        m = binary_calibration_metrics(y[half:], q)
        assert m["ece"] < raw["ece"] / 3, (cal.name, m["ece"], raw["ece"])
        assert m["brier"] < raw["brier"]


def test_prior_correction_undoes_balanced_weighting():
    # model trained on a 50/50 prior, real attack rate 10%
    n, rate = 40_000, 0.1
    y = (RNG.random(n) < rate).astype(int)
    s = RNG.normal(loc=np.where(y == 1, 1.5, -1.5), scale=1.0)
    p_bal = 1 / (1 + np.exp(-3 * s))  # exact posterior under equal priors
    pc = PriorCorrection().fit(p_bal, y)
    q = pc.transform(p_bal)
    assert abs(q.mean() - rate) < 0.01
    assert calibration_errors(y, q)[0] < calibration_errors(y, p_bal)[0]


def test_platt_keeps_ranking():
    y, p = calibrated_sample(5000)
    q = PlattCalibrator().fit(p, y).transform(p)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)


def test_temperature_scaling_softens_overconfidence():
    n, k = 10_000, 4
    y = RNG.integers(0, k, size=n)
    logits = RNG.normal(size=(n, k))
    logits[np.arange(n), y] += 1.0
    sharp = np.exp(4 * logits)  # far too confident
    P = sharp / sharp.sum(axis=1, keepdims=True)
    ts = TemperatureScaling().fit(P[: n // 2], y[: n // 2])
    Q = ts.transform(P[n // 2:])
    before = multiclass_calibration_metrics(y[n // 2:], P[n // 2:])
    after = multiclass_calibration_metrics(y[n // 2:], Q)
    assert ts.T_ > 2
    assert after["ece"] < before["ece"] / 2
    assert np.array_equal(P[n // 2:].argmax(1), Q.argmax(1))  # predictions unchanged


def test_bayes_threshold():
    assert bayes_threshold(CostMatrix(c_fn=1, c_fp=1)) == 0.5
    assert abs(bayes_threshold(CostMatrix.from_ratio(9)) - 0.1) < 1e-12


def test_cost_by_threshold_matches_brute_force():
    y = RNG.integers(0, 2, size=300)
    p = np.round(RNG.random(300), 2)  # many ties on purpose
    cm = CostMatrix.from_ratio(7)
    thr, cost = cost_by_threshold(y, p, cm)
    for t, c in zip(thr, cost):
        assert abs(total_cost(y, (p >= t).astype(int), cm) - c) < 1e-9, t
    # the minimum over the scan equals the best of all brute-force thresholds
    brute = min(total_cost(y, (p >= t).astype(int), cm) for t in np.r_[np.unique(p), 2.0])
    assert abs(cost.min() - brute) < 1e-9
    t = min_cost_threshold(y, p, cm)
    assert abs(total_cost(y, (p >= t).astype(int), cm) - brute) < 1e-9


def test_bayes_threshold_is_optimal_for_calibrated_scores():
    y, p = calibrated_sample(50_000)
    for ratio in (1, 5, 20):
        cm = CostMatrix.from_ratio(ratio)
        c_bayes = normalised_cost(y, (p >= bayes_threshold(cm)).astype(int), cm)
        c_best = normalised_cost(y, (p >= min_cost_threshold(y, p, cm)).astype(int), cm)
        assert c_bayes <= c_best + 0.02, (ratio, c_bayes, c_best)


def test_normalised_cost_of_trivial_policy_is_one():
    y = np.array([0] * 90 + [1] * 10)
    cm = CostMatrix.from_ratio(5)
    assert normalised_cost(y, np.zeros_like(y), cm) == 1.0  # 50 < 90
    assert normalised_cost(y, y, cm) == 0.0


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")
