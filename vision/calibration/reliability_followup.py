"""Post hoc exploratory follow-up to the calibration analysis (Fashion-MNIST v2). No training;
validation numbers only (test accuracy is never read).

    python vision/calibration/reliability_followup.py

Experiment 1: why calibration did not improve feasibility decisions (9 audited architectures x 3 seeds).
Experiment 2: conservative selection with an accuracy safety margin delta (uncalibrated inherited
              accuracy, proposal rule: >= ref - 1.0 + delta and <= 70% reference SynOps, fewest params).

Reads  vision/results/fmnist_supernet_v2/results.json (read only).
Writes vision/results/fmnist_reliability/{reliability_results.json, plots/reliability_diagnostics.png}.
"""
import itertools, json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from core import calibration as C
from core.search import rank_correlation
from run_calibration import FIXED8, LAM, MAX_DROP, MAX_SYN, PRIMARY_K, REF, SRC, load_seed, wsort

OUT = os.path.join(ROOT, "vision", "results", "fmnist_reliability")
DELTAS = (0.0, 0.25, 0.5, 0.75)
SE_PTS = 100 * math.sqrt(0.89 * 0.11 / 3000)   # one validation standard error at 89%, 3,000 samples


def diagnose(d):
    """Per audited architecture: margins to the threshold, residuals, and how often U, B and L
    misclassify it (B and L: over the k = 3 calibration subsets in which it is held out)."""
    aud = d["audited"]
    ia, xa, isy, xsy = d["ind_acc"], d["inh_acc"], d["ind_syn"], d["inh_syn"]
    true = C.feasible_set(ia, isy, REF, MAX_DROP, MAX_SYN, keys=aud)
    pred_u = C.feasible_set(xa, xsy, REF, MAX_DROP, MAX_SYN, keys=aud)
    miss = {m: {a: [0, 0] for a in aud} for m in ("bias", "linear")}
    for cal in itertools.combinations(FIXED8, PRIMARY_K):
        for m in miss:
            pred = C.predict(m, xa, ia, cal, LAM)
            fs = C.feasible_set(pred, xsy, REF, MAX_DROP, MAX_SYN, keys=aud)
            for a in aud:
                if a not in cal:
                    miss[m][a][0] += fs[a] != true[a]
                    miss[m][a][1] += 1
    rows = []
    for a in aud:
        w1, w2 = map(int, a.split("x"))
        acc_ok_true = ia[a] >= ia[REF] - MAX_DROP - C.EPS
        syn_ok = isy[a] <= MAX_SYN * isy[REF] + C.EPS
        u_err = None if pred_u[a] == true[a] else ("false_feasible" if pred_u[a] else "false_infeasible")
        rows.append({
            "arch": a, "w1": w1, "w2": w2, "params": d["params"][a],
            "synops_ratio_independent": isy[a] / isy[REF],
            "inherited_acc": xa[a], "independent_acc": ia[a],
            "residual": ia[a] - xa[a],                                   # independent - inherited
            "relative_residual": (ia[a] - ia[REF]) - (xa[a] - xa[REF]),  # error in the gap to the reference
            "true_margin": ia[a] - (ia[REF] - MAX_DROP),                 # > 0: clears the true accuracy bar
            "pred_margin_uncalibrated": xa[a] - (xa[REF] - MAX_DROP),
            "synops_ok": syn_ok, "acc_ok_true": acc_ok_true,
            "true_feasible": true[a], "pred_feasible_uncalibrated": pred_u[a],
            "uncalibrated_error": u_err,
            "bias_misclass_rate": (miss["bias"][a][0] / miss["bias"][a][1]) if miss["bias"][a][1] else None,
            "linear_misclass_rate": (miss["linear"][a][0] / miss["linear"][a][1]) if miss["linear"][a][1] else None,
            "n_heldout_subsets": miss["bias"][a][1],
        })
    return rows


def margins(d):
    """Experiment 2: margin selection over all 49 candidates (uncalibrated inherited accuracy),
    plus a supplementary selection restricted to the 9 audited architectures."""
    aud, allk = d["audited"], list(d["inh_acc"])
    true = C.feasible_set(d["ind_acc"], d["ind_syn"], REF, MAX_DROP, MAX_SYN, keys=aud)
    out = {}
    for delta in DELTAS:
        res = {}
        for pool_name, pool in (("all49", allk), ("audited9", aud)):
            fs = C.margin_feasible_set(d["inh_acc"], d["inh_syn"], REF, delta, MAX_DROP, MAX_SYN, keys=pool)
            sel = C.select(fs, d["params"], d["inh_syn"], "params")
            res[pool_name] = {
                "n_predicted_feasible": sum(fs.values()),
                "selected": sel,
                "params": d["params"][sel] if sel else None,
                "synops_inherited": d["inh_syn"][sel] if sel else None,
                "synops_ratio_inherited": d["inh_syn"][sel] / d["inh_syn"][REF] if sel else None,
                "inherited_acc": d["inh_acc"][sel] if sel else None,
                "audited": (sel in true) if sel else None,
                "verified_feasible": true.get(sel) if sel else None,          # None = unverified
                "independent_acc": d["ind_acc"].get(sel) if sel else None,
                "true_margin": (d["ind_acc"][sel] - (d["ind_acc"][REF] - MAX_DROP)) if sel in true else None,
            }
        out[str(delta)] = res
    for pool_name in ("all49", "audited9"):
        base = out["0.0"][pool_name]
        for delta in DELTAS:
            r = out[str(delta)][pool_name]
            if r["selected"] and base["selected"]:
                r["params_vs_delta0"] = r["params"] / base["params"]
                r["synops_vs_delta0"] = r["synops_inherited"] / base["synops_inherited"]
    return out


def residual_correlations(rows_by_seed):
    """Spearman rho of residuals against size measures, per seed and pooled (descriptive)."""
    out = {}
    for target in ("residual", "relative_residual"):
        out[target] = {}
        for feat in ("w1", "w2", "params", "synops_ratio_independent"):
            per = {}
            for s, rows in rows_by_seed.items():
                rr = [r for r in rows if r["arch"] != REF]
                per[s] = rank_correlation([r[feat] for r in rr], [r[target] for r in rr])["spearman"]
            pooled = [r for rows in rows_by_seed.values() for r in rows if r["arch"] != REF]
            per["pooled"] = rank_correlation([r[feat] for r in pooled], [r[target] for r in pooled])["spearman"]
            out[target][feat] = per
    return out


def plot(rows_by_seed, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    marker = {"0": "o", "1": "s", "2": "^"}
    for s, rows in rows_by_seed.items():
        for r in rows:
            if r["arch"] == REF:
                continue
            e = r["uncalibrated_error"]
            if not r["synops_ok"]:
                col, ec = "#bbbbbb", "#888888"
            else:
                col = {"false_feasible": "#d62728", "false_infeasible": "#ff7f0e", None: "#2ca02c"}[e]
                ec = "k"
            a1.scatter(r["pred_margin_uncalibrated"], r["true_margin"], marker=marker[s], s=55, color=col,
                       edgecolor=ec, zorder=3)
            a1.annotate(r["arch"], (r["pred_margin_uncalibrated"], r["true_margin"]), fontsize=6,
                        xytext=(3, 2), textcoords="offset points", color="#444444")
    lo = min(min(r["pred_margin_uncalibrated"], r["true_margin"]) for rows in rows_by_seed.values() for r in rows) - 0.3
    hi = max(max(r["pred_margin_uncalibrated"], r["true_margin"]) for rows in rows_by_seed.values() for r in rows) + 0.3
    a1.axhline(0, color="k", lw=0.8); a1.axvline(0, color="k", lw=0.8)
    a1.axhspan(-SE_PTS, SE_PTS, color="#1f77b4", alpha=0.08, label=f"±1 val SE ({SE_PTS:.2f} pts)")
    a1.plot([lo, hi], [lo, hi], ls=":", color="#888888", lw=0.8, label="perfect estimate")
    a1.set_xlim(lo, hi); a1.set_ylim(lo, hi)
    a1.set_xlabel("predicted margin to accuracy bar, inherited (pts)")
    a1.set_ylabel("true margin, independent (pts)")
    a1.set_title("Uncalibrated feasibility decisions (dual rule)\nred: false-feasible, orange: false-infeasible, "
                 "green: correct, grey: fails SynOps", fontsize=8.5)
    for s, m in marker.items():
        a1.scatter([], [], marker=m, color="w", edgecolor="k", label=f"seed {s}")
    a1.legend(fontsize=7, loc="upper left"); a1.grid(alpha=0.25)
    for s, rows in rows_by_seed.items():
        rr = sorted((r for r in rows if r["arch"] != REF), key=lambda r: r["params"])
        a2.scatter([r["params"] for r in rr], [r["relative_residual"] for r in rr], marker=marker[s], s=45,
                   color="#1f77b4", edgecolor="k", alpha=0.8, label=f"seed {s}")
        for r in rr:
            if r["w1"] != r["w2"]:
                a2.annotate(r["arch"], (r["params"], r["relative_residual"]), fontsize=6, xytext=(3, 2),
                            textcoords="offset points", color="#444444")
    a2.axhline(0, color="k", lw=0.8)
    a2.axhspan(-SE_PTS * math.sqrt(2), SE_PTS * math.sqrt(2), color="#1f77b4", alpha=0.08,
               label="±1 SE of a difference of two val accuracies")
    a2.set_xscale("log"); a2.set_xlabel("active parameters (log)")
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_ylabel("error in gap to 800×800 (pts)\n(indep − indep_ref) − (inh − inh_ref)")
    a2.set_title("Relative residual vs size (what the uncalibrated rule gets wrong)", fontsize=8.5)
    a2.legend(fontsize=7); a2.grid(alpha=0.25)
    fig.suptitle("Fashion-MNIST v2, 9 audited architectures × 3 seeds, validation only (post hoc, exploratory)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130)


def main():
    r = json.load(open(SRC))
    seeds = sorted(r["per_seed"], key=int)
    data = {s: load_seed(r["per_seed"][s]) for s in seeds}
    rows = {s: diagnose(data[s]) for s in seeds}
    marg = {s: margins(data[s]) for s in seeds}
    pooled = [x for s in seeds for x in rows[s] if x["arch"] != REF]
    wrong = [x for x in pooled if x["uncalibrated_error"]]
    right = [x for x in pooled if not x["uncalibrated_error"]]
    summary = {
        "n_cases": len(pooled),
        "uncalibrated_errors": {"false_feasible": sum(x["uncalibrated_error"] == "false_feasible" for x in pooled),
                                "false_infeasible": sum(x["uncalibrated_error"] == "false_infeasible" for x in pooled)},
        "abs_true_margin_misclassified": sorted(round(abs(x["true_margin"]), 3) for x in wrong),
        "abs_true_margin_correct_median": statistics.median(abs(x["true_margin"]) for x in right),
        "share_misclassified_within_1se": (sum(abs(x["true_margin"]) <= SE_PTS for x in wrong) / len(wrong)) if wrong else None,
        "share_all_within_1se": sum(abs(x["true_margin"]) <= SE_PTS for x in pooled) / len(pooled),
        "val_se_pts": SE_PTS,
        "reference_residual": {s: next(x["residual"] for x in rows[s] if x["arch"] == REF) for s in seeds},
    }
    ver = {}
    for delta in DELTAS:
        sel = [marg[s][str(delta)]["all49"] for s in seeds]
        aud = [marg[s][str(delta)]["audited9"] for s in seeds]
        ver[str(delta)] = {
            "all49_verified": sum(x["verified_feasible"] is not None for x in sel),
            "all49_verified_feasible": sum(x["verified_feasible"] is True for x in sel),
            "audited9_feasible": sum(x["verified_feasible"] is True for x in aud),
            "audited9_n": sum(x["selected"] is not None for x in aud),
        }
    res = {"analysis": "post hoc exploratory; validation only; not preregistered",
           "source": "vision/results/fmnist_supernet_v2/results.json",
           "settings": {"reference": REF, "max_drop_pts": MAX_DROP, "max_synops_frac": MAX_SYN, "deltas": DELTAS,
                        "calibration_k": PRIMARY_K, "ridge_lambda_pts2": LAM, "val_se_pts": SE_PTS},
           "experiment1": {"per_seed": rows, "summary": summary, "residual_spearman": residual_correlations(rows)},
           "experiment2": {"per_seed": marg, "verification": ver}}
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
    plot(rows, os.path.join(OUT, "plots", "reliability_diagnostics.png"))
    json.dump(res, open(os.path.join(OUT, "reliability_results.json"), "w"), indent=1)
    print(json.dumps({"summary": summary, "verification": ver}, indent=1))


if __name__ == "__main__":
    main()
