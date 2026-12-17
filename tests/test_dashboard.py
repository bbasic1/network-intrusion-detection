"""Checks for the dashboard's logic (no browser, no saved models needed).

Run with  python tests/test_dashboard.py  (or pytest, if installed).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import charts  # noqa: E402
from dashboard.explain_text import fmt_value, outcome_note, summary  # noqa: E402
from dashboard.runtime import (  # noqa: E402
    BENIGN_NAMES,
    Sample,
    bayes_threshold,
    benign_index,
    build_queue,
    calibrated,
    contributions,
    p_attack,
)
from src.calibration import PlattCalibrator, TemperatureScaling  # noqa: E402
from src.costs import CostMatrix  # noqa: E402
from src.costs import bayes_threshold as costs_bayes  # noqa: E402


def make_sample(binary: bool = True, n: int = 40, f: int = 6, seed: int = 0) -> Sample:
    rng = np.random.default_rng(seed)
    classes = ["Benign", "Attack"] if binary else ["BENIGN", "DoS", "PortScan"]
    k = len(classes)
    logits = rng.normal(size=(n, k))
    P = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    o = 1 if binary else k
    return Sample(
        values=rng.normal(size=(n, f, o)).astype(np.float32),
        base=np.zeros(o),
        raw=pd.DataFrame(rng.lognormal(size=(n, f)), columns=[f"f{i}" for i in range(f)]),
        feature_names=[f"f{i}" for i in range(f)],
        output_names=["Attack"] if binary else classes,
        class_names=classes,
        test_row=np.arange(n) * 3,
        y_true=rng.integers(0, k, n),
        proba=P,
        units="log-odds",
        binary=binary,
    )


def test_bayes_threshold_matches_src_costs():
    for r in (1, 2, 10, 100):
        assert abs(bayes_threshold(r) - costs_bayes(CostMatrix.from_ratio(r))) < 1e-12


def test_benign_index():
    assert benign_index(["Benign", "Attack"]) == 0
    assert benign_index(["DoS", "Normal", "Exploits"]) == 1
    assert benign_index(["a", "b"]) == 0


def test_calibrated_without_calibrator_is_identity():
    s = make_sample()
    assert np.allclose(calibrated(s.proba, None, True), s.proba)
    assert np.allclose(calibrated(s.proba, {"method": "raw", "calibrator": None}, True), s.proba)


def test_calibrated_binary_rows_sum_to_one():
    s = make_sample()
    cal = PlattCalibrator().fit(s.proba[:, 1], (s.y_true == 1).astype(int))
    Pc = calibrated(s.proba, {"method": "platt", "calibrator": cal}, True)
    assert Pc.shape == s.proba.shape
    assert np.allclose(Pc.sum(axis=1), 1.0)


def test_calibrated_multiclass_with_temperature():
    s = make_sample(binary=False)
    ts = TemperatureScaling().fit(s.proba, s.y_true)
    Pc = calibrated(s.proba, {"method": "temperature", "calibrator": ts}, False)
    assert np.allclose(Pc.sum(axis=1), 1.0)
    assert (Pc.argmax(axis=1) == s.proba.argmax(axis=1)).all()  # temperature keeps the ranking


def test_p_attack_multiclass_is_one_minus_benign():
    s = make_sample(binary=False)
    assert np.allclose(p_attack(s.proba, s.class_names, False), 1 - s.proba[:, 0])


def test_queue_alerts_follow_threshold():
    s = make_sample(n=200)
    for t in (0.1, 0.5, 0.9):
        q = build_queue(s, None, t)
        assert len(q) == 200
        assert (q["alert"] == (q["p_attack"] >= t)).all()
        assert set(q["outcome"]) <= {"caught", "false alarm", "missed", "ok"}
        # alerts first, then by score
        assert q["alert"].is_monotonic_decreasing
        assert q.loc[q["alert"], "p_attack"].is_monotonic_decreasing


def test_queue_multiclass_predicts_attack_class_only_for_alerts():
    s = make_sample(binary=False, n=100)
    q = build_queue(s, None, 0.5)
    assert (q.loc[~q["alert"], "predicted"] == "BENIGN").all()
    assert (q.loc[q["alert"], "predicted"] != "BENIGN").all()


def test_contributions_sum_to_total():
    s = make_sample(f=12)
    c = contributions(s, 3, 0, k=5)
    assert len(c) == 6 and c["feature"].iloc[-1] == "7 other features"
    assert abs(c["shap"].sum() - float(s.values[3, :, 0].sum())) < 1e-6
    assert (c["shap"].iloc[:5].abs().diff().dropna() <= 1e-9).all()  # sorted by |SHAP|


def test_summary_mentions_decision_and_top_feature():
    c = pd.DataFrame({"feature": ["A", "B", "C", "2 other features"], "value": [10.0, 2.5, 1, np.nan],
                      "shap": [1.5, -0.7, 0.2, 0.1]})
    text = summary(c, 0.8, 0.09)
    assert "raised as an alert" in text and "A = 10" in text and "B = 2.5" in text
    assert "other features" not in text
    assert "no alert" in summary(c, 0.05, 0.09)


def test_outcome_note():
    assert outcome_note("Attack", True, BENIGN_NAMES)[1] == "ok"
    assert outcome_note("Benign", True, BENIGN_NAMES)[0].endswith("false alarm.")
    assert outcome_note("DoS", False, BENIGN_NAMES)[0].endswith("missed attack.")


def test_fmt_value():
    assert fmt_value(1448.0) == "1,448"
    assert fmt_value(0.0213) == "0.0213"
    assert fmt_value(float("nan")) == "?"


def test_charts_build():
    c = pd.DataFrame({"feature": ["A", "B"], "value": [1.0, 2.0], "shap": [0.5, -0.2]})
    spec = charts.waterfall(c, -1.0, "log-odds").to_dict()
    assert spec["config"]["background"] == "transparent"
    costs = pd.DataFrame({"ratio": [1, 10, 1, 10], "policy": ["f1", "f1", "bayes_calibrated", "bayes_calibrated"],
                          "normalised_cost": [0.2, 0.4, 0.2, 0.3], "threshold": [0.5, 0.5, 0.5, 0.09],
                          "cost_per_1000": [1, 2, 1, 1.5], "recall_attack": [0.9, 0.9, 0.9, 0.95]})
    charts.cost_curves(costs, 10).to_dict()
    cm = pd.DataFrame([[90, 10], [5, 95]], index=["true_Benign", "true_Attack"], columns=["pred_Benign", "pred_Attack"])
    charts.confusion(cm).to_dict()


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")
