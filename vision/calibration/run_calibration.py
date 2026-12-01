"""Post hoc calibration and dual-constraint analysis on the existing Fashion-MNIST v2 supernetwork
results. No training; validation numbers only (test accuracy is never read).

    python vision/calibration/run_calibration.py

Plan (fixed before running): vision/calibration/ANALYSIS_PLAN.md (its SHA-256 is recorded).
Reads  vision/results/fmnist_supernet_v2/results.json (read only).
Writes vision/results/fmnist_calibration/{calibration_results.json, dual_constraint_table.md,
       plots/calibration_errors.png}.
"""
import collections, hashlib, itertools, json, os, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import calibration as C
from core.search import rank_correlation

SRC = os.path.join(ROOT, "vision", "results", "fmnist_supernet_v2", "results.json")
OUT = os.path.join(ROOT, "vision", "results", "fmnist_calibration")
PLAN = os.path.join(ROOT, "vision", "calibration", "ANALYSIS_PLAN.md")

REF = "800x800"
FIXED8 = ["32x32", "64x64", "128x128", "256x256", "512x512", "800x800", "32x800", "800x32"]
KS = (2, 3, 4)
PRIMARY_K = 3
LAM = 10.0
MAX_DROP, MAX_SYN = 1.0, 0.70


def key(w):
    return f"{w[0]}x{w[1]}"


def wsort(keys):
    return sorted(keys, key=lambda k: tuple(map(int, k.split("x"))))


def load_seed(p):
    """Validation-only numbers for one seed. Accuracies in points."""
    cands = p["search"]["candidates"]
    assert p["search"]["split"] == "val"
    inh_acc = {key(c["widths"]): 100 * c["acc"] for c in cands}
    inh_syn = {key(c["widths"]): c["synops_per_sample"] for c in cands}
    params = {key(c["widths"]): c["active_params"] for c in cands}
    ind = p["benchmark"]["independent"]
    ind_acc = {k: 100 * v["val"]["acc"] for k, v in ind.items()}
    ind_syn = {k: v["val"]["synops_per_sample"] for k, v in ind.items()}
    secs = p["benchmark"]["cost"]["independent_train_seconds"]
    return dict(inh_acc=inh_acc, inh_syn=inh_syn, params=params, ind_acc=ind_acc, ind_syn=ind_syn,
                audited=wsort(ind), train_secs=secs, v2_selected=key(p["search"]["selection"]["selected_widths"]))


def evaluate(d, method, cal):
    """One (seed, calibration subset, method) evaluation."""
    aud, E = d["audited"], [a for a in d["audited"] if a not in cal]
    pred = C.predict(method, d["inh_acc"], d["ind_acc"], cal, LAM)
    allk = list(d["inh_acc"])
    pred_dual = C.feasible_set(pred, d["inh_syn"], REF, MAX_DROP, MAX_SYN, keys=allk)
    pred_acc = C.feasible_set(pred, d["inh_syn"], REF, MAX_DROP, None, keys=allk)
    true_dual = C.feasible_set(d["ind_acc"], d["ind_syn"], REF, MAX_DROP, MAX_SYN, keys=aud)
    true_acc = C.feasible_set(d["ind_acc"], d["ind_syn"], REF, MAX_DROP, None, keys=aud)
    rc = rank_correlation([pred[e] for e in E], [d["ind_acc"][e] for e in E])
    sel49 = C.select(pred_dual, d["params"], d["inh_syn"], "params")
    sel49_acc = C.select(pred_acc, d["params"], d["inh_syn"], "synops")
    sel_aud = C.select({a: pred_dual[a] for a in aud}, d["params"], d["inh_syn"], "params")
    true_small = C.select(true_dual, d["params"], d["ind_syn"], "params")
    out = {
        "method": method, "cal": list(cal), "eval": E,
        "mae": C.mae(pred, d["ind_acc"], E), "signed_error": C.mean_signed_error(pred, d["ind_acc"], E),
        "kendall_tau_b": rc["kendall_tau_b"],
        "confusion_dual": C.confusion({e: pred_dual[e] for e in E}, {e: true_dual[e] for e in E}),
        "confusion_acc_only": C.confusion({e: pred_acc[e] for e in E}, {e: true_acc[e] for e in E}),
        "pred_ref_acc": pred[REF],
        "selected_49_dual": sel49,
        "selected_49_dual_pred_acc": pred[sel49] if sel49 else None,
        "selected_49_dual_verified_feasible": (true_dual[sel49] if sel49 in true_dual else None) if sel49 else None,
        "selected_49_acc_only": sel49_acc,
        "selected_audited_dual": sel_aud,
        "selected_audited_dual_truly_feasible": true_dual[sel_aud] if sel_aud else None,
        "size_gap_params_ratio": (d["params"][sel_aud] / d["params"][true_small]) if sel_aud and true_small else None,
        "calibration_train_seconds": sum(d["train_secs"].get(c, float("nan")) for c in cal),
        "n_extra_independent_trainings": len(cal) if method != "uncalibrated" else 0,
    }
    if method == "linear":
        out["slope"] = C.linear_slope([d["inh_acc"][c] for c in cal], [d["ind_acc"][c] for c in cal], LAM)
    return out


def summarise(rows, u_rows):
    """Mean over calibration subsets for one (seed, k, method)."""
    m = lambda f: statistics.mean(f(r) for r in rows)
    sel_changed = statistics.mean(r["selected_49_dual"] != u["selected_49_dual"] for r, u in zip(rows, u_rows))
    verified = [r["selected_49_dual_verified_feasible"] for r in rows if r["selected_49_dual_verified_feasible"] is not None]
    aud_ok = [r["selected_audited_dual_truly_feasible"] for r in rows if r["selected_audited_dual_truly_feasible"] is not None]
    gaps = [r["size_gap_params_ratio"] for r in rows if r["size_gap_params_ratio"] is not None]
    return {
        "n_subsets": len(rows),
        "mae": m(lambda r: r["mae"]), "signed_error": m(lambda r: r["signed_error"]),
        "kendall_tau_b": statistics.mean(r["kendall_tau_b"] for r in rows if r["kendall_tau_b"] == r["kendall_tau_b"]),
        "false_feasible_dual_per_subset": m(lambda r: r["confusion_dual"]["false_feasible"]),
        "false_infeasible_dual_per_subset": m(lambda r: r["confusion_dual"]["false_infeasible"]),
        "misclassified_dual_per_subset": m(lambda r: r["confusion_dual"]["false_feasible"] + r["confusion_dual"]["false_infeasible"]),
        "false_feasible_acc_only_per_subset": m(lambda r: r["confusion_acc_only"]["false_feasible"]),
        "false_infeasible_acc_only_per_subset": m(lambda r: r["confusion_acc_only"]["false_infeasible"]),
        "misclassified_acc_only_per_subset": m(lambda r: r["confusion_acc_only"]["false_feasible"] + r["confusion_acc_only"]["false_infeasible"]),
        "selected_49_dual_counts": dict(collections.Counter(r["selected_49_dual"] for r in rows).most_common()),
        "selected_49_acc_only_counts": dict(collections.Counter(r["selected_49_acc_only"] for r in rows).most_common()),
        "fraction_selection_differs_from_uncalibrated": sel_changed,
        "fraction_49_selection_audited": len(verified) / len(rows),
        "fraction_49_selection_verified_feasible_of_audited": (statistics.mean(verified) if verified else None),
        "audited_selection_truly_feasible_rate": (statistics.mean(aud_ok) if aud_ok else None),
        "audited_selection_none_rate": statistics.mean(r["selected_audited_dual"] is None for r in rows),
        "audited_size_gap_params_ratio_mean": (statistics.mean(gaps) if gaps else None),
        "calibration_train_seconds_mean": m(lambda r: r["calibration_train_seconds"]),
        "n_extra_independent_trainings": rows[0]["n_extra_independent_trainings"],
    }


def baseline(d):
    """Per-seed facts that do not depend on a calibration subset."""
    aud, allk = d["audited"], list(d["inh_acc"])
    true_dual = C.feasible_set(d["ind_acc"], d["ind_syn"], REF, MAX_DROP, MAX_SYN, keys=aud)
    true_acc = C.feasible_set(d["ind_acc"], d["ind_syn"], REF, MAX_DROP, None, keys=aud)
    inh_dual = C.feasible_set(d["inh_acc"], d["inh_syn"], REF, MAX_DROP, MAX_SYN, keys=allk)
    inh_acc = C.feasible_set(d["inh_acc"], d["inh_syn"], REF, MAX_DROP, None, keys=allk)
    sel_u = C.select(inh_dual, d["params"], d["inh_syn"], "params")
    sel_true = C.select(true_dual, d["params"], d["ind_syn"], "params")
    rc = rank_correlation([d["inh_acc"][a] for a in aud], [d["ind_acc"][a] for a in aud])
    return {
        "audited": aud,
        "penalty_pts_independent_minus_inherited": {a: d["ind_acc"][a] - d["inh_acc"][a] for a in aud},
        "inherited_val_acc": {a: d["inh_acc"][a] for a in aud},
        "independent_val_acc": {a: d["ind_acc"][a] for a in aud},
        "inherited_synops_ratio": {a: d["inh_syn"][a] / d["inh_syn"][REF] for a in aud},
        "independent_synops_ratio": {a: d["ind_syn"][a] / d["ind_syn"][REF] for a in aud},
        "params": {a: d["params"][a] for a in aud},
        "kendall_tau_b_all_audited": rc["kendall_tau_b"],
        "reference": {"inherited_acc": d["inh_acc"][REF], "independent_acc": d["ind_acc"][REF],
                      "inherited_synops": d["inh_syn"][REF], "independent_synops": d["ind_syn"][REF],
                      "params": d["params"][REF]},
        "true_dual_feasible_audited": [a for a in aud if true_dual[a]],
        "true_acc_only_feasible_audited": [a for a in aud if true_acc[a]],
        "inherited_dual_feasible_audited": [a for a in aud if inh_dual[a]],
        "inherited_dual_feasible_all49": wsort(k for k in allk if inh_dual[k]),
        "inherited_dual_n_feasible_49": sum(inh_dual.values()),
        "inherited_acc_only_n_feasible_49": sum(inh_acc.values()),
        "uncalibrated_dual_selection_49": sel_u,
        "uncalibrated_dual_selection_49_audited": sel_u in aud,
        "uncalibrated_acc_only_selection_49_lowest_synops": C.select(inh_acc, d["params"], d["inh_syn"], "synops"),
        "v2_preregistered_selection": d["v2_selected"],
        "independent_dual_selection_audited": sel_true,
        "independent_train_seconds": d["train_secs"],
    }


def table_md(res):
    seeds = sorted(res["baseline"], key=int)
    pct = lambda x: f"{100 * x:.0f}%"
    L = ["# Dual-constraint selection (post hoc proposal-alignment analysis, not preregistered)", "",
         "Rule: validation accuracy ≥ reference − 1.0 pt **and** SynOps ≤ 70% of the reference; "
         "fewest parameters among feasible. Reference = 800×800 under the same accuracy source. "
         "Validation split only (3,000 samples).", "",
         "| Seed | Accuracy source | Candidates | Reference acc (800×800) | Feasible | Selected | Params | SynOps vs ref | Acc of selection | Verified by independent training? |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        b = res["baseline"][s]
        u = b["uncalibrated_dual_selection_49"]
        sv = b["independent_dual_selection_audited"]
        ver = "—"
        if u in b["audited"]:
            ver = "yes, feasible" if u in b["true_dual_feasible_audited"] else "yes, **infeasible**"
        else:
            ver = "no (not audited)"
        L.append(f"| {s} | Raw inherited | 49 | {b['reference']['inherited_acc']:.2f} | {b['inherited_dual_n_feasible_49']} | "
                 f"{u} | {res['params'][s][u]:,} | {pct(res['inh_syn_ratio'][s][u])} | {res['inh_acc'][s][u]:.2f} | {ver} |")
        for meth in ("bias", "linear"):
            ss = res["summary"][s][str(PRIMARY_K)][meth]
            cnt = ss["selected_49_dual_counts"]
            top, n = next(iter(cnt.items()))
            others = ", ".join(f"{k} ({v})" for k, v in list(cnt.items())[1:]) or "none"
            L.append(f"| {s} | Calibrated ({meth}, k = {PRIMARY_K}) | 49 | varies | varies | {top} in {n}/{ss['n_subsets']} subsets; "
                     f"others: {others} | {res['params'][s][top]:,} | {pct(res['inh_syn_ratio'][s][top])} | — | "
                     f"{100 * ss['fraction_49_selection_audited']:.0f}% of picks audited |")
        L.append(f"| {s} | Independently trained | 9 audited | {b['reference']['independent_acc']:.2f} | "
                 f"{len(b['true_dual_feasible_audited'])} ({', '.join(b['true_dual_feasible_audited']) or 'none'}) | "
                 f"{sv or 'none'} | {res['params'][s][sv]:,} | {pct(b['independent_synops_ratio'][sv])} | "
                 f"{b['independent_val_acc'][sv]:.2f} | ground truth (audited set only) |" if sv else
                 f"| {s} | Independently trained | 9 audited | {b['reference']['independent_acc']:.2f} | 0 | none | — | — | — | — |")
    return "\n".join(L) + "\n"


def plot(res, path):
    seeds = sorted(res["baseline"], key=int)
    colors = {"uncalibrated": "#7f7f7f", "bias": "#1f77b4", "linear": "#d62728"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for i, meth in enumerate(C.METHODS):
        errs = [abs_e for s in seeds for r in res["rows"][s][str(PRIMARY_K)] if r["method"] == meth
                for abs_e in r["abs_errors"]]
        bp = a1.boxplot([errs], positions=[i], widths=0.5, patch_artist=True, showfliers=True)
        for p in bp["boxes"]:
            p.set_facecolor(colors[meth]); p.set_alpha(0.35)
        for j, s in enumerate(seeds):
            a1.scatter([i - 0.15 + 0.15 * j], [res["summary"][s][str(PRIMARY_K)][meth]["mae"]],
                       color=colors[meth], edgecolor="k", s=36, zorder=3, marker="os^"[j],
                       label=f"seed {s} mean" if i == 0 else None)
    a1.set_xticks(range(3)); a1.set_xticklabels(["uncalibrated", "constant bias", "ridge-linear"])
    a1.set_ylabel("|predicted − independent| val accuracy (pts)")
    a1.set_title(f"Held-out prediction error, k = {PRIMARY_K} calibration architectures\n"
                 f"(boxes: every held-out architecture × subset × seed)", fontsize=9)
    a1.legend(fontsize=7, loc="upper right"); a1.grid(alpha=0.3, axis="y")
    for meth in C.METHODS:
        for j, s in enumerate(seeds):
            ys = [res["summary"][s][str(k)][meth]["mae"] for k in KS]
            a2.plot(KS, ys, color=colors[meth], marker="os^"[j], alpha=0.8, lw=1,
                    label=meth if j == 0 else None)
    a2.set_xticks(KS); a2.set_xlabel("calibration architectures k (independent trainings per seed)")
    a2.set_ylabel("mean absolute error on held-out audited (pts)")
    a2.set_title("Calibration-set size (markers: seed 0 ○, 1 □, 2 △)", fontsize=9)
    a2.legend(fontsize=8); a2.grid(alpha=0.3)
    a2.set_ylim(bottom=0); a1.set_ylim(bottom=0)
    fig.suptitle("Fashion-MNIST v2: calibrating inherited-weight accuracy (validation only, post hoc)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130)


def main():
    r = json.load(open(SRC))
    plan_sha = hashlib.sha256(open(PLAN, "rb").read()).hexdigest()
    seeds = sorted(r["per_seed"], key=int)
    res = {"plan": {"path": "vision/calibration/ANALYSIS_PLAN.md", "sha256": plan_sha},
           "source": "vision/results/fmnist_supernet_v2/results.json", "split": "val",
           "settings": {"reference": REF, "fixed_audited": FIXED8, "ks": KS, "primary_k": PRIMARY_K,
                        "ridge_lambda_pts2": LAM, "max_drop_pts": MAX_DROP, "max_synops_frac": MAX_SYN},
           "baseline": {}, "summary": {}, "rows": {}, "params": {}, "inh_syn_ratio": {}, "inh_acc": {}}
    for s in seeds:
        d = load_seed(r["per_seed"][s])
        assert set(FIXED8) <= set(d["audited"]) and len(d["audited"]) == 9
        res["baseline"][s] = baseline(d)
        res["params"][s] = d["params"]
        res["inh_acc"][s] = d["inh_acc"]
        res["inh_syn_ratio"][s] = {k: v / d["inh_syn"][REF] for k, v in d["inh_syn"].items()}
        res["summary"][s], res["rows"][s] = {}, {}
        for k in KS:
            rows = []
            for cal in itertools.combinations(FIXED8, k):
                for meth in C.METHODS:
                    row = evaluate(d, meth, list(cal))
                    pred = C.predict(meth, d["inh_acc"], d["ind_acc"], cal, LAM)
                    row["abs_errors"] = [abs(pred[e] - d["ind_acc"][e]) for e in row["eval"]]
                    rows.append(row)
            res["rows"][s][str(k)] = rows
            u_rows = [x for x in rows if x["method"] == "uncalibrated"]
            res["summary"][s][str(k)] = {m: summarise([x for x in rows if x["method"] == m], u_rows) for m in C.METHODS}
            # descriptive breakdown (not in the plan's decision rule): is the reference 800x800 itself
            # in the calibration set? A constant bias moves candidate and reference equally otherwise.
            for tag, has in (("ref_in_calibration_set", True), ("ref_not_in_calibration_set", False)):
                sub = [x for x in rows if (REF in x["cal"]) == has]
                su = [x for x in sub if x["method"] == "uncalibrated"]
                res["summary"][s][str(k)][tag] = {m: summarise([x for x in sub if x["method"] == m], su) for m in C.METHODS}
    # across seeds (seed = independent unit): per-seed values listed, plus mean
    res["across_seeds"] = {str(k): {m: {f: [res["summary"][s][str(k)][m][f] for s in seeds]
                                        for f in ("mae", "signed_error", "kendall_tau_b",
                                                  "misclassified_dual_per_subset", "false_feasible_dual_per_subset",
                                                  "false_infeasible_dual_per_subset", "misclassified_acc_only_per_subset",
                                                  "fraction_selection_differs_from_uncalibrated",
                                                  "audited_selection_truly_feasible_rate",
                                                  "audited_size_gap_params_ratio_mean")}
                                    for m in C.METHODS} for k in KS}
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
    plot(res, os.path.join(OUT, "plots", "calibration_errors.png"))
    open(os.path.join(OUT, "dual_constraint_table.md"), "w", encoding="utf-8").write(table_md(res))
    json.dump(res, open(os.path.join(OUT, "calibration_results.json"), "w"), indent=1)
    print(json.dumps(res["across_seeds"][str(PRIMARY_K)], indent=1))


if __name__ == "__main__":
    main()
