"""Result schema (v1), statistics, validation and cross-modality aggregation.

The full field reference is RESULTS_SCHEMA.md. Every experiment writes one
<modality folder>/results/<experiment>/results.json with the same structure, so results from
different modalities can be loaded and tabulated together (`cross_modal`).

Statistics: seeds are paired (same seed = same primary network for every specialist), so
methods are compared by per-seed differences. Each comparison reports the mean difference,
its standard deviation and standard error, a 95% t-interval, how many seeds point each way,
and an exact sign-flip permutation p-value. With 5 seeds the smallest attainable two-sided
p-value is 0.0625, so p is descriptive; decisions use the interval (see `classify`).
"""
import itertools, json, math

import numpy as np

SCHEMA_VERSION = "snn-realloc-results/1.0"

# two-sided 95% Student-t critical values
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042}


def t95(df):
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    keys = sorted(_T95)
    return _T95[max(k for k in keys if k <= df)] if df < 30 else 1.960


def describe(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    m = float(a.mean()) if n else float("nan")
    h = t95(n - 1) * se if n > 1 else float("nan")
    return {"n": n, "mean": m, "std": sd, "sem": se, "ci95": [m - h, m + h], "per_seed": [float(v) for v in a]}


def sign_flip_p(diffs):
    """Exact two-sided sign-flip permutation p-value for the mean of paired differences."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0 or n > 16:
        return float("nan")
    obs = abs(d.mean())
    hits = sum(abs((d * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product((1, -1), repeat=n))
    return hits / 2 ** n


def paired(a, b, scale=100.0):
    """Per-seed differences a - b (in points when scale=100)."""
    d = scale * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    out = describe(d)
    out.update({"n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()), "n_zero": int((d == 0).sum()),
                "sign_flip_p": sign_flip_p(d), "unit": "accuracy points" if scale == 100 else "raw"})
    return out


def classify(comp, equivalence_margin):
    """Pre-registered decision rule for one paired comparison (accuracy points, A - B).
      supported      95% CI entirely above 0, and no more than one seed pointing the other way
                     (none if fewer than 4 seeds)
      contradicted   the mirror image: CI entirely below 0
      equivalent     95% CI entirely inside [-margin, +margin]
      inconclusive   anything else (the expected outcome for small effects with few seeds)"""
    lo, hi = comp["ci95"]
    n = comp["n"]
    if n < 2 or any(map(math.isnan, (lo, hi))):
        return "inconclusive"
    allowed = 1 if n >= 4 else 0
    if lo > 0 and comp["n_negative"] <= allowed:
        return "supported"
    if hi < 0 and comp["n_positive"] <= allowed:
        return "contradicted"
    if lo >= -equivalence_margin and hi <= equivalence_margin:
        return "equivalent"
    return "inconclusive"


# ---- pre-registered comparisons ---------------------------------------------------------------
# (id, question, A=(config, method), B=(config, method))
COMPARISONS = [
    ("C1_specialist_vs_primary", "Does the recycled hard-focused specialist (gated) beat the pruned primary?",
     ("recycled_hard", "gated"), ("recycled_hard", "primary")),
    ("C2_recycled_vs_new", "Do recycled dormant neurons beat the same number of newly added neurons (gated)?",
     ("recycled_hard", "gated"), ("new_hard", "gated")),
    ("C2b_recycled_vs_new_always_on", "Same as C2 with the specialist always on.",
     ("recycled_hard", "always_on"), ("new_hard", "always_on")),
    ("C3_hard_vs_uniform_recycled", "Does hard-example sampling beat uniform sampling (recycled, gated)?",
     ("recycled_hard", "gated"), ("recycled_uniform", "gated")),
    ("C4_hard_vs_uniform_new", "Does hard-example sampling beat uniform sampling (new neurons, gated)?",
     ("new_hard", "gated"), ("new_uniform", "gated")),
    ("C5_gated_vs_always_on", "Does margin gating change accuracy relative to always-on (recycled, hard)?",
     ("recycled_hard", "gated"), ("recycled_hard", "always_on")),
    ("C6_new_vs_primary", "Do newly added neurons (gated) beat the full primary they were added to?",
     ("new_hard", "gated"), ("new_hard", "primary")),
]


# ---- validation ---------------------------------------------------------------------------------

METRIC_FIELDS = ("acc", "n_corrected", "n_damaged", "correction_rate", "damage_rate", "routing_frac",
                 "error_recall", "hard_acc", "spikes_per_sample", "synops_per_sample", "synops_per_sample_cached")


def _req(obj, keys, where, errs):
    for k in keys:
        if k not in obj:
            errs.append(f"{where}: missing '{k}'")


def validate(r):
    """Returns a list of schema violations (empty = valid)."""
    errs = []
    _req(r, ("schema_version", "experiment", "status", "per_seed", "aggregate", "decisions"), "root", errs)
    if errs:
        return errs
    if r["schema_version"] != SCHEMA_VERSION:
        errs.append(f"root: schema_version {r['schema_version']} != {SCHEMA_VERSION}")
    _req(r["experiment"], ("name", "modality", "dataset", "config", "created_utc", "git_commit", "device",
                           "versions"), "experiment", errs)
    _req(r["experiment"].get("dataset", {}), ("name", "modality", "input_type", "n_features", "n_classes",
                                              "timesteps", "input_shape", "class_names", "split_sizes",
                                              "manifest_sha256"), "experiment.dataset", errs)
    _req(r["status"], ("phases_completed", "stopped", "warnings", "overrides"), "status", errs)
    for s, ps in r["per_seed"].items():
        w = f"per_seed[{s}]"
        if "primary" in ps:
            _req(ps["primary"], ("params_total", "train_seconds", "eval_seconds", "history", "acc", "firing",
                                 "dormancy", "margins", "oracle", "error_recall_lowest", "kill_test"),
                 f"{w}.primary", errs)
            for layer in ("layer1", "layer2"):
                _req(ps["primary"].get("firing", {}).get(layer, {}), ("hist_edges", "hist_counts", "n_zero",
                                                                      "mean_rate", "quantiles"),
                     f"{w}.primary.firing.{layer}", errs)
        if "verify" in ps:
            _req(ps["verify"], ("aggregation_check", "jaccard_train_vs_val", "ablation", "safe_threshold",
                                "n_dormant_safe", "eval_seconds"), f"{w}.verify", errs)
        for c, sp in ps.get("specialists", {}).items():
            ww = f"{w}.specialists.{c}"
            _req(sp, ("kind", "regime", "init", "n_specialist", "params", "hard_pool", "budget", "best_epoch",
                      "selected", "curves", "freeze_checks_passed", "recruited_rate_test", "runtime", "test"),
                 ww, errs)
            _req(sp.get("params", {}), ("primary_total", "primary_active", "specialist_trainable",
                                        "network_total"), f"{ww}.params", errs)
            _req(sp.get("runtime", {}), ("train_seconds", "eval_seconds"), f"{ww}.runtime", errs)
            for m in ("primary", "always_on", "gated"):
                _req(sp.get("test", {}).get(m, {}), METRIC_FIELDS, f"{ww}.test.{m}", errs)
    return errs


# ---- aggregation --------------------------------------------------------------------------------

def _seed_values(r, path):
    out = {}
    for s, ps in r["per_seed"].items():
        cur = ps
        try:
            for k in path:
                cur = cur[k]
        except (KeyError, TypeError):
            continue
        out[s] = cur
    return out


def aggregate(r, equivalence_margin=0.25):
    """Fills r["aggregate"] and r["decisions"]["hypotheses"] from r["per_seed"]."""
    agg = {}
    acc = {k: describe(list(_seed_values(r, ("primary", "acc", k)).values())) for k in ("val", "test")}
    if acc["val"]["n"]:
        agg["primary"] = {
            "acc": acc,
            "dormant_frac": {l: describe(list(_seed_values(r, ("primary", "dormancy", l, "frac")).values()))
                             for l in ("layer1", "layer2", "both")},
            "oracle_gain_pts_val": describe(list(_seed_values(r, ("primary", "kill_test", "oracle_gain_pts_val")).values())),
            "train_seconds": describe(list(_seed_values(r, ("primary", "train_seconds")).values())),
        }
    safe = _seed_values(r, ("verify", "safe_threshold"))
    if safe:
        agg["verify"] = {"safe_threshold_per_seed": safe,
                         "val_delta_pts_at_safe": describe([v for v in _seed_values(r, ("verify", "val_delta_pts_at_safe")).values()
                                                            if v is not None])}
    configs = sorted({c for ps in r["per_seed"].values() for c in ps.get("specialists", {})})
    if configs:
        spec = {}
        for c in configs:
            spec[c] = {"methods": {}}
            for m in ("primary", "always_on", "gated", "random_routing"):
                vals = _seed_values(r, ("specialists", c, "test", m))
                if vals:
                    spec[c]["methods"][m] = {f: describe([v[f] for v in vals.values()]) for f in METRIC_FIELDS
                                             if all(f in v for v in vals.values())}
            for k, path in (("train_seconds", ("runtime", "train_seconds")), ("eval_seconds", ("runtime", "eval_seconds")),
                            ("best_epoch", ("best_epoch",)), ("specialist_trainable", ("params", "specialist_trainable"))):
                spec[c][k] = describe(list(_seed_values(r, ("specialists", c) + path).values()))
        agg["specialists"] = spec
        comps, hyp = {}, {}
        for cid, question, (ca, ma), (cb, mb) in COMPARISONS:
            va = _seed_values(r, ("specialists", ca, "test", ma, "acc"))
            vb = _seed_values(r, ("specialists", cb, "test", mb, "acc"))
            seeds = sorted(set(va) & set(vb), key=int)
            if len(seeds) < 2:
                continue
            comp = paired([va[s] for s in seeds], [vb[s] for s in seeds])
            comp.update({"question": question, "A": f"{ca}/{ma}", "B": f"{cb}/{mb}", "seeds": seeds})
            comp["outcome"] = classify(comp, equivalence_margin)
            comps[cid] = comp
            hyp[cid] = comp["outcome"]
        agg["comparisons"] = comps
        r["decisions"]["hypotheses"] = hyp
        r["decisions"]["equivalence_margin_pts"] = equivalence_margin
    r["aggregate"] = agg
    return r


# ---- cross-modality table --------------------------------------------------------------------------

def _fmt(d, scale=100.0, digits=2):
    if not d or d.get("n", 0) == 0:
        return "—"
    if d["n"] == 1 or math.isnan(d["std"]):
        return f"{scale * d['mean']:.{digits}f}"
    return f"{scale * d['mean']:.{digits}f} ± {scale * d['std']:.{digits}f}"


def cross_modal(results_list):
    """One row per experiment with the standardized fields; returns (rows, markdown)."""
    rows = []
    for r in results_list:
        errs = validate(r)
        if errs:
            raise ValueError(f"{r.get('experiment', {}).get('name')}: invalid results: {errs[:5]}")
        e, a = r["experiment"], r.get("aggregate", {})
        sp = a.get("specialists", {})

        def m(c, meth, f="acc"):
            return sp.get(c, {}).get("methods", {}).get(meth, {}).get(f)

        rows.append({
            "experiment": e["name"], "modality": e["modality"], "dataset": e["dataset"]["name"],
            "input_type": e["dataset"]["input_type"], "n_seeds": len(r["per_seed"]),
            "status": "stopped: " + r["status"]["stopped"]["condition"] if r["status"]["stopped"] else "complete",
            "primary_test_acc": a.get("primary", {}).get("acc", {}).get("test"),
            "dormant_frac_both": a.get("primary", {}).get("dormant_frac", {}).get("both"),
            "safe_threshold_per_seed": a.get("verify", {}).get("safe_threshold_per_seed"),
            "recycled_hard_gated": m("recycled_hard", "gated"), "recycled_hard_always_on": m("recycled_hard", "always_on"),
            "recycled_uniform_gated": m("recycled_uniform", "gated"), "new_hard_gated": m("new_hard", "gated"),
            "new_uniform_gated": m("new_uniform", "gated"), "pruned_primary": m("recycled_hard", "primary"),
            "routing_frac": m("recycled_hard", "gated", "routing_frac"),
            "n_corrected": m("recycled_hard", "gated", "n_corrected"), "n_damaged": m("recycled_hard", "gated", "n_damaged"),
            "synops_primary": m("recycled_hard", "primary", "synops_per_sample"),
            "synops_gated": m("recycled_hard", "gated", "synops_per_sample"),
            "synops_always_on": m("recycled_hard", "always_on", "synops_per_sample"),
            "specialist_trainable_params": sp.get("recycled_hard", {}).get("specialist_trainable"),
            "comparisons": {k: {"mean": v["mean"], "ci95": v["ci95"], "outcome": v["outcome"]}
                            for k, v in a.get("comparisons", {}).items()},
        })
    head = ("| Experiment | Modality | Input | Seeds | Status | Primary test acc | Dormant (both layers) | "
            "Pruned primary | Recycled hard, gated | Recycled uniform, gated | New hard, gated | Routed | "
            "SynOps primary / gated / always-on (M) |")
    lines = [head, "|" + "---|" * 13]
    for w in rows:
        syn = "/".join("—" if w[k] is None else f"{w[k]['mean'] / 1e6:.2f}"
                       for k in ("synops_primary", "synops_gated", "synops_always_on"))
        lines.append(f"| {w['experiment']} | {w['modality']} | {w['input_type']} | {w['n_seeds']} | {w['status']} | "
                     f"{_fmt(w['primary_test_acc'])} | {_fmt(w['dormant_frac_both'])}% | {_fmt(w['pruned_primary'])} | "
                     f"{_fmt(w['recycled_hard_gated'])} | {_fmt(w['recycled_uniform_gated'])} | "
                     f"{_fmt(w['new_hard_gated'])} | {_fmt(w['routing_frac'], digits=0)}% | {syn} |")
    lines += ["", "| Experiment | Comparison | Mean diff (pts) | 95% CI | Outcome |", "|---|---|---|---|---|"]
    for w in rows:
        for k, v in w["comparisons"].items():
            lines.append(f"| {w['experiment']} | {k} | {v['mean']:+.2f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | "
                         f"{v['outcome']} |")
    return rows, "\n".join(lines)


def load(path):
    return json.load(open(path))
