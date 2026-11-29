"""Side-by-side numbers and one plot for the Fashion-MNIST supernetwork v1 and v2 runs.

    python vision/supernet_v2/compare_v1_v2.py

Reads vision/results/fmnist_supernet_v{1,2}/results.json (never writes to v1) and writes
vision/results/fmnist_supernet_v2/comparison_v1_v2.json and plots/v1_vs_v2_acc_vs_synops.png.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import schema as S

RES = os.path.join(ROOT, "vision", "results")


def load(v):
    return json.load(open(os.path.join(RES, f"fmnist_supernet_v{v}", "results.json")))


def summary(r):
    seeds = sorted(r["per_seed"], key=int)
    ps = [r["per_seed"][s] for s in seeds]
    cfg = r["experiment"]["config"]
    out = {"widths": cfg["supernet"]["widths1"], "n_candidates": len(ps[0]["search"]["candidates"]),
           "selected_per_seed": [p["search"]["selection"]["selected_widths"] for p in ps],
           "largest_val_inherited": S.describe([p["search"]["selection"]["largest_acc"] for p in ps]),
           "val_acc_range_inherited": [[min(c["acc"] for c in p["search"]["candidates"]),
                                        max(c["acc"] for c in p["search"]["candidates"])] for p in ps],
           "n_feasible": [p["search"]["selection"]["n_feasible"] for p in ps],
           "kendall_tau_primary": [p["benchmark"]["ranking"]["kendall_tau_b"] for p in ps],
           "spearman_primary": [p["benchmark"]["ranking"]["spearman"] for p in ps],
           "ranking_architectures": ps[0]["benchmark"]["ranking"]["architectures"],
           "ranking_subsets": {name: [p["benchmark"].get("ranking_subsets", {}).get(name, {}).get("kendall_tau_b") for p in ps]
                               for name in ps[0]["benchmark"].get("ranking_subsets", {})},
           "train_seconds": S.describe([p["train"]["train_seconds"] for p in ps]),
           "search_seconds": S.describe([p["search"]["search_seconds"] for p in ps]),
           "independent_mean_seconds": S.describe([p["benchmark"]["cost"]["independent_mean_seconds"] for p in ps]),
           "supernet_total_in_independent_trainings": S.describe(
               [p["benchmark"]["cost"]["supernet_total_in_independent_trainings"] for p in ps]),
           "cpu_load_train_mean": [((p["train"].get("system_load") or {}).get("cpu_percent") or {}).get("mean") for p in ps],
           "selected": {}}
    for s, p in zip(seeds, ps):
        w = p["search"]["selection"]["selected_widths"]
        if not w:
            continue
        k = f"{w[0]}x{w[1]}"
        b = p["benchmark"]
        out["selected"][s] = {"widths": w, "inherited_val": b["inherited"][k]["val"]["acc"],
                              "inherited_test": b["inherited"][k]["test"]["acc"],
                              "independent_val": b["independent"].get(k, {}).get("val", {}).get("acc"),
                              "independent_test": b["independent"].get(k, {}).get("test", {}).get("acc"),
                              "synops": b["inherited"][k]["test"]["synops_per_sample"],
                              "params": b["inherited"][k]["test"]["active_params"]}
    shared = sorted(set.intersection(*[set(p["benchmark"]["independent"]) for p in ps]),
                    key=lambda k: tuple(map(int, k.split("x"))))
    out["paired_independent_minus_inherited_pts"] = {
        k: {sp: S.paired([p["benchmark"]["independent"][k][sp]["acc"] for p in ps],
                         [p["benchmark"]["inherited"][k][sp]["acc"] for p in ps]) for sp in ("val", "test")}
        for k in shared if all(k in p["benchmark"]["inherited"] for p in ps)}
    out["independent_test"] = {k: S.describe([p["benchmark"]["independent"][k]["test"]["acc"] for p in ps]) for k in shared}
    out["independent_val"] = {k: S.describe([p["benchmark"]["independent"][k]["val"]["acc"] for p in ps]) for k in shared}
    out["inherited_test"] = {k: S.describe([p["benchmark"]["inherited"][k]["test"]["acc"] for p in ps])
                             for k in shared if all(k in p["benchmark"]["inherited"] for p in ps)}
    return out


def main():
    r1, r2 = load(1), load(2)
    s1, s2 = summary(r1), summary(r2)
    common = sorted(set(s1["independent_test"]) & set(s2["independent_test"]), key=lambda k: tuple(map(int, k.split("x"))))
    both = {k: {"v1_inherited_test": s1["inherited_test"].get(k), "v2_inherited_test": s2["inherited_test"].get(k),
                "v1_independent_test": s1["independent_test"][k], "v2_independent_test": s2["independent_test"][k]}
            for k in common}
    out = {"v1": s1, "v2": s2, "common_architectures": both}
    json.dump(out, open(os.path.join(RES, "fmnist_supernet_v2", "comparison_v1_v2.json"), "w"), indent=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    for r, color, lbl in ((r1, "#888888", "v1 supernetwork (inherited)"), (r2, "#2ca02c", "v2 supernetwork (inherited)")):
        ps = list(r["per_seed"].values())
        keys = [f"{c['widths'][0]}x{c['widths'][1]}" for c in ps[0]["search"]["candidates"]]
        xs = [np.mean([[c for c in p["search"]["candidates"] if f"{c['widths'][0]}x{c['widths'][1]}" == k][0]["synops_per_sample"]
                       for p in ps]) for k in keys]
        ys = [100 * np.mean([[c for c in p["search"]["candidates"] if f"{c['widths'][0]}x{c['widths'][1]}" == k][0]["acc"]
                             for p in ps]) for k in keys]
        ax.scatter(xs, ys, s=14, color=color, alpha=0.7, label=lbl)
    ps = list(r2["per_seed"].values())
    for k in s2["independent_val"]:
        x = np.mean([p["benchmark"]["independent"][k]["val"]["synops_per_sample"] for p in ps])
        y = 100 * s2["independent_val"][k]["mean"]
        ax.scatter([x], [y], marker="^", s=50, color="#1f77b4", label="v2 independent" if k == next(iter(s2["independent_val"])) else None)
        ax.annotate(k, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    sel = {tuple(w) for w in s2["selected_per_seed"] if w}
    for w in sel:
        k = f"{w[0]}x{w[1]}"
        x = np.mean([[c for c in p["search"]["candidates"] if c["widths"] == list(w)][0]["synops_per_sample"] for p in ps])
        y = 100 * np.mean([[c for c in p["search"]["candidates"] if c["widths"] == list(w)][0]["acc"] for p in ps])
        ax.scatter([x], [y], s=120, facecolors="none", edgecolors="red", lw=1.5, label=f"v2 selected {k}")
    ax.set_xscale("log"); ax.set_xlabel("synaptic operations per sample (val, mean over seeds)")
    ax.set_ylabel("validation accuracy (%)"); ax.set_title("Fashion-MNIST supernetwork: v1 vs v2 search space")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fmnist_supernet_v2", "plots", "v1_vs_v2_acc_vs_synops.png"), dpi=130)
    print(json.dumps({"v1_tau": s1["kendall_tau_primary"], "v2_tau": s2["kendall_tau_primary"],
                      "v2_selected": s2["selected_per_seed"], "v2_subsets": s2["ranking_subsets"]}, indent=1))


if __name__ == "__main__":
    main()
