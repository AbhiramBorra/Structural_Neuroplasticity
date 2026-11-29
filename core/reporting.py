"""Plots and a markdown summary for one experiment in the shared schema (protocol.py)."""
import os

import numpy as np

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
CONFIG_COLORS = {"recycled_hard": BLUE, "recycled_uniform": AQUA, "new_hard": ORANGE, "new_uniform": YELLOW,
                 "random_hard": MAGENTA}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5df",
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "legend.frameon": False, "lines.linewidth": 2})
    return plt


def plot_experiment(r, out):
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    name = r["experiment"]["name"]
    seeds = sorted(r["per_seed"], key=int)
    plt = _plt()

    prim = [r["per_seed"][s]["primary"] for s in seeds if "primary" in r["per_seed"][s]]
    if prim:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        thr = r["experiment"]["config"]["dormancy"]["rate_threshold"]
        for ax, layer in zip(axes, ("layer1", "layer2")):
            edges = np.array(prim[0]["firing"][layer]["hist_edges"])
            counts = np.array([p["firing"][layer]["hist_counts"] for p in prim])
            zeros = [p["firing"][layer]["n_zero"] for p in prim]
            ax.bar(edges[:-1], counts.mean(0), width=np.diff(edges), align="edge", color=BLUE, edgecolor=SURFACE,
                   linewidth=0.8)
            ax.bar(edges[0] * 0.55, np.mean(zeros), width=edges[0] * 0.25, color=INK2)
            ax.set_xscale("log"); ax.set_xlim(edges[0] * 0.4, 1)
            ax.axvline(thr, color=INK2, linestyle="--", linewidth=1)
            frac = np.mean([p["dormancy"][layer]["frac"] for p in prim])
            ax.set_title(f"Hidden {layer.replace('layer', 'layer ')}: {100 * frac:.1f}% below {thr}")
            ax.set_xlabel("mean firing rate (spikes / timestep); grey = exactly 0")
        axes[0].set_ylabel(f"neurons (mean of {len(prim)} seeds)")
        fig.suptitle(f"{name}: firing rates on the training split", fontweight="bold")
        fig.tight_layout(); fig.savefig(os.path.join(out, "plots", "firing_rate_hist.png"), dpi=130); plt.close(fig)

    comps = r.get("aggregate", {}).get("comparisons", {})
    if comps:
        fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(comps) + 1.6))
        for i, (cid, c) in enumerate(comps.items()):
            ax.scatter(c["per_seed"], [i] * len(c["per_seed"]), color=BLUE, alpha=0.4, s=16, linewidths=0)
            ax.errorbar(c["mean"], i, xerr=[[c["mean"] - c["ci95"][0]], [c["ci95"][1] - c["mean"]]], color=BLUE,
                        marker="D", capsize=3, markersize=6)
            ax.annotate(c["outcome"], (c["ci95"][1], i), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK2)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(range(len(comps))); ax.set_yticklabels([f"{k}\n{v['A']} − {v['B']}" for k, v in comps.items()],
                                                              fontsize=8)
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("paired test-accuracy difference, points (diamond = mean, bar = 95% CI, dots = seeds)")
        ax.set_title(f"{name}: pre-registered comparisons")
        fig.tight_layout(); fig.savefig(os.path.join(out, "plots", "comparisons.png"), dpi=130); plt.close(fig)

    configs = sorted({c for s in seeds for c in r["per_seed"][s].get("specialists", {})})
    if configs:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for c in configs:
            ys = [[row["val_gated_acc_best_tau"] for row in r["per_seed"][s]["specialists"][c]["curves"]]
                  for s in seeds if c in r["per_seed"][s].get("specialists", {})]
            ys = 100 * np.array(ys)
            for y in ys:
                ax.plot(y, color=CONFIG_COLORS.get(c, INK2), linewidth=0.7, alpha=0.3)
            ax.plot(ys.mean(0), color=CONFIG_COLORS.get(c, INK2), label=c)
        ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy, gated (best threshold), %")
        ax.set_title(f"{name}: specialist learning curves (checkpoint-selection criterion)")
        ax.legend(fontsize=8.5)
        fig.tight_layout(); fig.savefig(os.path.join(out, "plots", "learning_curves.png"), dpi=130); plt.close(fig)


def plot_supernet(r, out):
    """Validation accuracy vs. synaptic operations of every inherited-weight candidate (mean over
    seeds), the independently trained subnets, references, and each seed's selection."""
    seeds = sorted(r["per_seed"], key=int)
    se = [r["per_seed"][s]["search"] for s in seeds if "search" in r["per_seed"][s]]
    if not se:
        return
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)
    plt = _plt()
    keys = [f"{c['widths'][0]}x{c['widths'][1]}" for c in se[0]["candidates"]]
    acc = {k: np.mean([[c for c in x["candidates"] if f"{c['widths'][0]}x{c['widths'][1]}" == k][0]["acc"] for x in se])
           for k in keys}
    syn = {k: np.mean([[c for c in x["candidates"] if f"{c['widths'][0]}x{c['widths'][1]}" == k][0]["synops_per_sample"]
                       for x in se]) for k in keys}
    fig, ax = plt.subplots(figsize=(8.4, 5))
    ax.scatter([syn[k] / 1e6 for k in keys], [100 * acc[k] for k in keys], color=BLUE, s=22, alpha=0.75,
               label=f"inherited weights, {len(keys)} candidates (mean of {len(se)} seeds)", zorder=3)
    be = [r["per_seed"][s]["benchmark"] for s in seeds if "benchmark" in r["per_seed"][s]]
    if be:
        for k in sorted({k for b in be for k in b["independent"]}):
            vals = [b["independent"][k]["val"] for b in be if k in b["independent"]]
            x, y = np.mean([v["synops_per_sample"] for v in vals]) / 1e6, 100 * np.array([v["acc"] for v in vals])
            ax.errorbar(x, y.mean(), yerr=y.std(ddof=1) if len(y) > 1 else 0, color=ORANGE, marker="s", markersize=7,
                        capsize=3, linestyle="none", zorder=4)
            ax.annotate(k, (x, y.mean()), xytext=(6, -10), textcoords="offset points", fontsize=8, color=INK2)
            if k in acc:
                ax.plot([syn[k] / 1e6, x], [100 * acc[k], y.mean()], color=INK2, linewidth=0.8, alpha=0.6)
        ax.errorbar([], [], color=ORANGE, marker="s", linestyle="none", label="independently trained (mean ± std)")
        for name in sorted({k for b in be for k in b["reference"]}):
            vals = [b["reference"][name]["val"] for b in be if name in b["reference"]]
            ax.scatter(np.mean([v["synops_per_sample"] for v in vals]) / 1e6, 100 * np.mean([v["acc"] for v in vals]),
                       color=INK, marker="D", s=40, zorder=5, label=name.replace("_", " "))
    for x in se:
        w = x["selection"]["selected_widths"]
        if w:
            k = f"{w[0]}x{w[1]}"
            ax.scatter(syn[k] / 1e6, 100 * acc[k], facecolors="none", edgecolors=INK, s=140, linewidths=1.4, zorder=6)
    ax.scatter([], [], facecolors="none", edgecolors=INK, s=140, linewidths=1.4, label="selected (any seed)")
    ax.set_xlabel("estimated synaptic operations per sample on validation (millions)")
    ax.set_ylabel("validation accuracy, %")
    ax.set_title(f"{r['experiment']['name']}: subnet accuracy vs. cost (validation)")
    ax.legend(fontsize=8.5, loc="lower center")
    fig.tight_layout(); fig.savefig(os.path.join(out, "plots", "supernet_acc_vs_synops.png"), dpi=140); plt.close(fig)
