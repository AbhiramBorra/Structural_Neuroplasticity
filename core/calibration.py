"""Calibrating inherited-weight accuracy estimates against independent training, and the
proposal's dual-constraint (accuracy + SynOps) feasibility rule.

All accuracies here are in percentage points. Plain functions over dicts keyed by architecture
name ("w1xw2"), so they work on any supernet results file. See vision/calibration/ANALYSIS_PLAN.md.
"""
import math

EPS = 1e-9
METHODS = ("uncalibrated", "bias", "linear")


def fit(method, x_cal, y_cal, lam=10.0):
    """Fit a calibration map from inherited (x) to independent (y) accuracy on the calibration
    set. Returns a function ŷ(x). 'uncalibrated': identity. 'bias': x + mean(y - x).
    'linear': least squares with penalty lam*(s-1)^2 on the slope (shrinks toward identity)."""
    if method == "uncalibrated":
        return lambda x: x
    if not x_cal or len(x_cal) != len(y_cal):
        raise ValueError("calibration needs at least one (x, y) pair")
    n = len(x_cal)
    if method == "bias":
        b = sum(y - x for x, y in zip(x_cal, y_cal)) / n
        return lambda x: x + b
    if method == "linear":
        xb, yb = sum(x_cal) / n, sum(y_cal) / n
        sxy = sum((x - xb) * (y - yb) for x, y in zip(x_cal, y_cal))
        sxx = sum((x - xb) ** 2 for x in x_cal)
        s = (sxy + lam) / (sxx + lam)
        return lambda x: yb + s * (x - xb)
    raise ValueError(f"unknown calibration method {method!r}")


def linear_slope(x_cal, y_cal, lam=10.0):
    """The slope s that fit('linear', ...) uses (for reporting)."""
    n = len(x_cal)
    xb, yb = sum(x_cal) / n, sum(y_cal) / n
    return (sum((x - xb) * (y - yb) for x, y in zip(x_cal, y_cal)) + lam) / (sum((x - xb) ** 2 for x in x_cal) + lam)


def predict(method, inherited_acc, measured_acc, cal_keys, lam=10.0):
    """Predicted independent accuracy for every candidate.
    inherited_acc: {key: x}; measured_acc: {key: y} for independently trained architectures;
    cal_keys: the calibration subset (must be in both). Architectures in the calibration set keep
    their measured value, except for 'uncalibrated', which uses no independent training at all."""
    cal_keys = list(cal_keys)
    if method == "uncalibrated":
        return dict(inherited_acc)
    f = fit(method, [inherited_acc[k] for k in cal_keys], [measured_acc[k] for k in cal_keys], lam)
    out = {k: f(x) for k, x in inherited_acc.items()}
    for k in cal_keys:
        out[k] = measured_acc[k]
    return out


def feasible(acc, synops, ref_acc, ref_synops, max_drop_pts=1.0, max_synops_frac=0.70):
    """Proposal rule: within max_drop_pts of the reference accuracy AND at most max_synops_frac of
    the reference SynOps. max_synops_frac=None drops the SynOps constraint (v2 accuracy-only rule)."""
    ok = acc >= ref_acc - max_drop_pts - EPS
    if max_synops_frac is not None:
        ok = ok and synops <= max_synops_frac * ref_synops + EPS
    return bool(ok)


def feasible_set(acc, synops, ref_key, max_drop_pts=1.0, max_synops_frac=0.70, keys=None):
    """{key: bool} for every key (or the given keys), against the reference architecture ref_key."""
    keys = list(acc) if keys is None else list(keys)
    return {k: feasible(acc[k], synops[k], acc[ref_key], synops[ref_key], max_drop_pts, max_synops_frac)
            for k in keys}


def margin_feasible_set(acc, synops, ref_key, margin_pts, max_drop_pts=1.0, max_synops_frac=0.70, keys=None):
    """Conservative feasibility: the accuracy bar is raised by margin_pts (acc >= ref - max_drop
    + margin), the SynOps ceiling and the reference are unchanged. margin_pts = 0 is the plain rule."""
    if margin_pts < 0:
        raise ValueError("margin_pts must be >= 0")
    return feasible_set(acc, synops, ref_key, max_drop_pts - margin_pts, max_synops_frac, keys)


def select(feas, params, synops, objective="params"):
    """Among feasible keys, the one with the fewest parameters (ties: fewer SynOps, then name)
    when objective='params', or the fewest SynOps (ties: fewer parameters) when 'synops'.
    None if nothing is feasible."""
    cands = [k for k, ok in feas.items() if ok]
    if not cands:
        return None
    if objective == "params":
        return min(cands, key=lambda k: (params[k], synops[k], k))
    if objective == "synops":
        return min(cands, key=lambda k: (synops[k], params[k], k))
    raise ValueError(objective)


def confusion(pred, true):
    """Feasibility classification counts over the keys of `true`: false_feasible (predicted
    feasible, truly not), false_infeasible (predicted infeasible, truly feasible), and the
    correct counts."""
    out = {"false_feasible": 0, "false_infeasible": 0, "true_feasible": 0, "true_infeasible": 0}
    for k, t in true.items():
        p = pred[k]
        if p and not t:
            out["false_feasible"] += 1
        elif t and not p:
            out["false_infeasible"] += 1
        elif t:
            out["true_feasible"] += 1
        else:
            out["true_infeasible"] += 1
    return out


def mae(pred, true, keys):
    keys = list(keys)
    return sum(abs(pred[k] - true[k]) for k in keys) / len(keys) if keys else math.nan


def mean_signed_error(pred, true, keys):
    keys = list(keys)
    return sum(pred[k] - true[k] for k in keys) / len(keys) if keys else math.nan
