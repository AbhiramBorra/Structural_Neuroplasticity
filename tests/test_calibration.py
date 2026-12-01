"""Unit tests for core.calibration: calibration fits and the dual-constraint feasibility rule."""
import math

import pytest

from core import calibration as C


def test_bias_recovers_constant_offset():
    x = [80.0, 85.0, 88.0]
    f = C.fit("bias", x, [v + 1.5 for v in x])
    assert f(70.0) == pytest.approx(71.5)


def test_linear_recovers_exact_line_when_lambda_small():
    x = [80.0, 84.0, 88.0]
    y = [2 + 0.9 * v for v in x]
    f = C.fit("linear", x, y, lam=1e-12)
    assert f(90.0) == pytest.approx(2 + 0.9 * 90.0)


def test_linear_shrinks_toward_identity_slope():
    x = [80.0, 84.0, 88.0]
    y = [2 + 0.5 * v for v in x]          # true slope 0.5
    assert C.linear_slope(x, y, lam=1e9) == pytest.approx(1.0, abs=1e-6)
    s = C.linear_slope(x, y, lam=10.0)    # sxx = 32: s = (16 + 10) / (32 + 10)
    assert s == pytest.approx(26 / 42)
    # with two identical x values the slope is defined only by the penalty: s = 1
    assert C.linear_slope([85.0, 85.0], [86.0, 87.0], lam=10.0) == pytest.approx(1.0)


def test_uncalibrated_is_identity_and_ignores_measurements():
    inh = {"a": 80.0, "b": 85.0}
    assert C.predict("uncalibrated", inh, {"a": 99.0}, ["a"]) == inh


def test_predict_keeps_measured_value_for_calibration_set():
    inh = {"a": 80.0, "b": 85.0, "c": 87.0}
    meas = {"a": 81.0, "b": 87.0}
    p = C.predict("bias", inh, meas, ["a", "b"])
    assert p["a"] == 81.0 and p["b"] == 87.0
    assert p["c"] == pytest.approx(87.0 + 1.5)


def test_feasible_dual_constraint_boundaries():
    # exactly 1 point below and exactly 70% of SynOps both count as feasible
    assert C.feasible(89.0, 70.0, 90.0, 100.0)
    assert not C.feasible(88.99, 70.0, 90.0, 100.0)
    assert not C.feasible(89.5, 70.01, 90.0, 100.0)
    # accuracy-only rule ignores SynOps
    assert C.feasible(89.5, 1000.0, 90.0, 100.0, max_synops_frac=None)


def test_reference_is_never_dual_feasible_against_itself():
    fs = C.feasible_set({"800x800": 90.0, "a": 89.5}, {"800x800": 100.0, "a": 50.0}, "800x800")
    assert fs == {"800x800": False, "a": True}


def test_select_fewest_params_with_tiebreak_and_empty():
    feas = {"a": True, "b": True, "c": False}
    params = {"a": 10, "b": 10, "c": 1}
    synops = {"a": 5.0, "b": 3.0, "c": 1.0}
    assert C.select(feas, params, synops) == "b"
    assert C.select(feas, params, synops, objective="synops") == "b"
    assert C.select({"a": False}, params, synops) is None


def test_confusion_counts():
    true = {"a": True, "b": False, "c": True, "d": False}
    pred = {"a": False, "b": True, "c": True, "d": False}
    assert C.confusion(pred, true) == {"false_feasible": 1, "false_infeasible": 1,
                                       "true_feasible": 1, "true_infeasible": 1}


def test_errors():
    p, t = {"a": 1.0, "b": 3.0}, {"a": 2.0, "b": 2.0}
    assert C.mae(p, t, ["a", "b"]) == 1.0
    assert C.mean_signed_error(p, t, ["a", "b"]) == 0.0
    assert math.isnan(C.mae(p, t, []))
    with pytest.raises(ValueError):
        C.fit("bias", [], [])


def test_margin_raises_accuracy_bar_only():
    acc = {"800x800": 90.0, "a": 89.2, "b": 89.6}
    syn = {"800x800": 100.0, "a": 10.0, "b": 20.0}
    assert C.margin_feasible_set(acc, syn, "800x800", 0.0) == C.feasible_set(acc, syn, "800x800")
    fs = C.margin_feasible_set(acc, syn, "800x800", 0.5)   # bar = 89.5
    assert fs == {"800x800": False, "a": False, "b": True}
    assert C.margin_feasible_set(acc, syn, "800x800", 0.25)["a"] is False   # bar = 89.25
    with pytest.raises(ValueError):
        C.margin_feasible_set(acc, syn, "800x800", -0.1)
