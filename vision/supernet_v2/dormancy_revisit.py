"""Dormancy revisited with the better-trained (cosine-decay) full-width network.

    python vision/supernet_v2/dormancy_revisit.py            (after the v2 benchmark phase)

For each seed, three 784-800-800-10 networks with identical architecture:
  original   the original study's primary (vision/fmnist_original/artifacts/primary_seed{S}.pt; no LR decay)
  cosine     the v2 independently trained 800x800 (same seed, data order, epochs; cosine LR decay)
  supernet   the 800x800 subnet extracted from the v2 weight-sharing supernetwork

Firing rates on the 50k training split; dormancy counts; layer-1 / layer-2 / joint ablation on
val and test; safe threshold chosen on val (same rule as vision/configs/fmnist_v2.json); Jaccard
overlap of dormant sets between models; width dependence of low-rate neurons from the v2 results.
Writes vision/results/fmnist_supernet_v2/dormancy_revisit.json and plots/dormancy_*.png.
Fixed in advance in vision/supernet_v2/PREREGISTRATION.md.
"""
import json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core import data as D
from core import masks as M
from core import profiling as P
from core import protocol as PR
from core import schema as S
from core.model import SNN
from core.supernet import SuperSNN

RES = os.path.join(ROOT, "vision", "results", "fmnist_supernet_v2")
COUNT_THR = [0, 0.001, 0.01, 0.05]
ABL_THR = [0, 0.001, 0.003, 0.01, 0.02, 0.05]
SAFE_CAND = [0, 0.001, 0.003, 0.01]
MAX_VAL_DROP = 0.5
MODELS = ("original", "cosine", "supernet")


def load_models(seed, dev, cfg):
    beta = cfg["model"]["beta"]
    out = {}
    m = SNN.from_config(784, 10, [800, 800], beta, 25).to(dev)
    m.load_state_dict(torch.load(os.path.join(ROOT, "vision", "fmnist_original", "artifacts", f"primary_seed{seed}.pt"),
                                 map_location=dev))
    out["original"] = m
    m = SNN.from_config(784, 10, [800, 800], beta, 25).to(dev)
    m.load_state_dict(torch.load(os.path.join(RES, "checkpoints", f"independent_seed{seed}_800x800.pt"), map_location=dev))
    out["cosine"] = m
    sup = SuperSNN(784, 10, (800, 800), beta, 25).to(dev)
    sup.load_state_dict(torch.load(os.path.join(RES, "checkpoints", f"supernet_seed{seed}.pt"), map_location=dev))
    out["supernet"] = sup.extract((800, 800)).to(dev)
    for m in out.values():
        z1, z2 = torch.zeros(800, dtype=torch.bool, device=dev), torch.zeros(800, dtype=torch.bool, device=dev)
        m.set_dormant(z1, z2)          # all neurons on; ablation sets its own masks
        m.eval()
    return out


def analyse(model, tr, va, te):
    r1, r2 = P.firing_rates(model, tr)
    v1, v2 = P.firing_rates(model, va)
    res = {"firing": {"layer1": PR.firing_summary(r1), "layer2": PR.firing_summary(r2)},
           "dormancy_train": PR.dormancy(r1, r2, COUNT_THR, 0.01),
           "dormancy_val": PR.dormancy(v1, v2, COUNT_THR, 0.01),
           "jaccard_train_vs_val": {str(t): {"layer1": P.jaccard(M.below(r1, t), M.below(v1, t)),
                                             "layer2": P.jaccard(M.below(r2, t), M.below(v2, t))} for t in COUNT_THR},
           "ablation": {}}
    sets = (("val", va, va.y), ("test", te, te.y))
    n1, n2 = torch.zeros_like(r1, dtype=torch.bool), torch.zeros_like(r2, dtype=torch.bool)
    for t in ABL_THR:
        d1, d2 = M.partition(r1, r2, t)
        res["ablation"][str(t)] = {"L1_only": P.ablate(model, d1, n2, sets), "L2_only": P.ablate(model, n1, d2, sets),
                                   "both": P.ablate(model, d1, d2, sets)}
    model.set_dormant(n1, n2)
    ok = [t for t in SAFE_CAND if res["ablation"][str(t)]["both"]["val"]["delta_acc_pts"] >= -MAX_VAL_DROP]
    safe = max(ok) if ok else None
    res["safe_threshold"] = safe
    if safe is not None:
        d1, d2 = M.partition(r1, r2, safe)
        res["safe_set"] = {"layer1": int(d1.sum()), "layer2": int(d2.sum()), "frac_all": (int(d1.sum()) + int(d2.sum())) / 1600,
                           "val_delta_pts": res["ablation"][str(safe)]["both"]["val"]["delta_acc_pts"],
                           "test_delta_pts": res["ablation"][str(safe)]["both"]["test"]["delta_acc_pts"]}
    return res, (r1, r2)


def width_dependence(results):
    """Low-rate share (val, < 0.01) per layer as a function of width: inherited (v2 search) vs independent."""
    out = {"inherited": {}, "independent": {}}
    for s, ps in results["per_seed"].items():
        for c in ps["search"]["candidates"]:
            out["inherited"].setdefault(f"{c['widths'][0]}x{c['widths'][1]}", []).append(
                [c["low_rate_frac"]["layer1"], c["low_rate_frac"]["layer2"], c["mean_rate"]["layer1"], c["mean_rate"]["layer2"]])
        for k, v in ps["benchmark"]["independent"].items():
            out["independent"].setdefault(k, []).append(
                [v["val"]["low_rate_frac"]["layer1"], v["val"]["low_rate_frac"]["layer2"],
                 v["val"]["mean_rate"]["layer1"], v["val"]["mean_rate"]["layer2"]])
    summ = {}
    for grp, d in out.items():
        summ[grp] = {k: {"low_rate_frac_layer1": float(np.mean([r[0] for r in v])),
                         "low_rate_frac_layer2": float(np.mean([r[1] for r in v])),
                         "mean_rate_layer1": float(np.mean([r[2] for r in v])),
                         "mean_rate_layer2": float(np.mean([r[3] for r in v])), "n_seeds": len(v)}
                     for k, v in d.items()}
    return summ


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results = json.load(open(os.path.join(RES, "results.json")))
    cfg = results["experiment"]["config"]
    data = D.load(cfg["dataset"], dev)
    tr, va, te = data.splits["train"], data.splits["val"], data.splits["test"]
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {
        "original": "vision/fmnist_original/artifacts/primary_seed{S}.pt (no LR decay)",
        "cosine": "vision/results/fmnist_supernet_v2/checkpoints/independent_seed{S}_800x800.pt (cosine LR decay)",
        "supernet": "800x800 subnet extracted from vision/results/fmnist_supernet_v2/checkpoints/supernet_seed{S}.pt"},
        "rates_measured_on": "train (50k)", "count_thresholds": COUNT_THR, "ablation_thresholds": ABL_THR,
        "safe_candidates": SAFE_CAND, "max_val_drop_pts": MAX_VAL_DROP, "per_seed": {}}
    rates = {}
    for seed in results["experiment"]["config"]["seeds"]:
        models = load_models(seed, dev, cfg)
        ps, rates[seed] = {}, {}
        for name, m in models.items():
            t0 = time.time()
            ps[name], rates[seed][name] = analyse(m, tr, va, te)
            d = ps[name]["dormancy_train"]
            print(f"seed {seed} {name:9s}: <0.01  L1 {100 * d['layer1']['frac']:.1f}%  L2 {100 * d['layer2']['frac']:.1f}%  "
                  f"safe {ps[name]['safe_threshold']}  {ps[name].get('safe_set')}  [{time.time() - t0:.0f}s]", flush=True)
        ps["jaccard_between_models"] = {}
        for a, b in (("original", "cosine"), ("original", "supernet"), ("cosine", "supernet")):
            ps["jaccard_between_models"][f"{a}~{b}"] = {
                str(t): {"layer1": P.jaccard(M.below(rates[seed][a][0], t), M.below(rates[seed][b][0], t)),
                         "layer2": P.jaccard(M.below(rates[seed][a][1], t), M.below(rates[seed][b][1], t))}
                for t in COUNT_THR}
        out["per_seed"][str(seed)] = ps
    # aggregate
    agg = {}
    for name in MODELS:
        pss = [out["per_seed"][s][name] for s in out["per_seed"]]
        agg[name] = {
            "dormant_frac_train": {str(t): {L: S.describe([p["dormancy_train"]["by_threshold"][str(t)][L]["frac"] for p in pss])
                                            for L in ("layer1", "layer2", "both")} for t in COUNT_THR},
            "mean_rate": {L: S.describe([p["firing"][L]["mean_rate"] for p in pss]) for L in ("layer1", "layer2")},
            "acc_intact": {sp: S.describe([p["ablation"]["0"]["both"][sp]["acc_intact"] for p in pss]) for sp in ("val", "test")},
            "joint_ablation_delta_pts": {str(t): {sp: S.describe([p["ablation"][str(t)]["both"][sp]["delta_acc_pts"] for p in pss])
                                                  for sp in ("val", "test")} for t in ABL_THR},
            "joint_ablation_n_silenced": {str(t): S.describe([p["ablation"][str(t)]["both"]["n_silenced_L1"] +
                                                              p["ablation"][str(t)]["both"]["n_silenced_L2"] for p in pss])
                                          for t in ABL_THR},
            "safe_threshold_per_seed": [p["safe_threshold"] for p in pss],
            "safe_set_frac": S.describe([p.get("safe_set", {}).get("frac_all", 0.0) for p in pss])}
    agg["paired_dormant_frac_lt_0.01_both_pts"] = {
        "cosine - original": S.paired([out["per_seed"][s]["cosine"]["dormancy_train"]["by_threshold"]["0.01"]["both"]["frac"] for s in out["per_seed"]],
                                      [out["per_seed"][s]["original"]["dormancy_train"]["by_threshold"]["0.01"]["both"]["frac"] for s in out["per_seed"]]),
        "supernet - cosine": S.paired([out["per_seed"][s]["supernet"]["dormancy_train"]["by_threshold"]["0.01"]["both"]["frac"] for s in out["per_seed"]],
                                      [out["per_seed"][s]["cosine"]["dormancy_train"]["by_threshold"]["0.01"]["both"]["frac"] for s in out["per_seed"]])}
    agg["width_dependence_val"] = width_dependence(results)
    out["aggregate"] = agg
    json.dump(out, open(os.path.join(RES, "dormancy_revisit.json"), "w"), indent=1)
    plots(out, rates)
    print("wrote", os.path.join(RES, "dormancy_revisit.json"))


def plots(out, rates):
    os.makedirs(os.path.join(RES, "plots"), exist_ok=True)
    colors = {"original": "#c0504d", "cosine": "#1f77b4", "supernet": "#2ca02c"}
    edges = np.logspace(-4, 0, 41)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for li, ax in enumerate(axs):
        for name in MODELS:
            r = torch.cat([rates[s][name][li].cpu() for s in rates]).numpy()
            ax.hist(np.clip(r, 1e-4, 1), bins=edges, histtype="step", lw=1.6, color=colors[name],
                    label=f"{name} ({100 * (r < 0.01).mean():.0f}% < 0.01)")
        ax.axvline(0.01, color="gray", ls="--", lw=0.8)
        ax.set_xscale("log"); ax.set_xlabel("firing rate on train (spikes / neuron / timestep; 0 clipped to 1e-4)")
        ax.set_ylabel("neurons (3 seeds pooled)"); ax.set_title(f"hidden layer {li + 1}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "plots", "dormancy_firing_rates.png"), dpi=130); plt.close(fig)

    wd = out["aggregate"]["width_dependence_val"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    widths = sorted({int(k.split("x")[0]) for k in wd["inherited"]})
    for li, (ax, fixed_lbl) in enumerate(zip(axs, ("layer 1 width (layer 2 = 800)", "layer 2 width (layer 1 = 800)"))):
        key = f"low_rate_frac_layer{li + 1}"
        ks = [f"{w}x800" if li == 0 else f"800x{w}" for w in widths]
        ax.plot(widths, [100 * wd["inherited"][k][key] for k in ks], "o-", color="#2ca02c", label="inherited (v2 supernetwork)")
        ks_sq = [f"{w}x{w}" for w in widths]
        ax.plot(widths, [100 * wd["inherited"][k][key] for k in ks_sq], "s--", color="#2ca02c", alpha=0.6,
                label="inherited, square subnets")
        ind = [(w, wd["independent"][f"{w}x{w}"][key]) for w in widths if f"{w}x{w}" in wd["independent"]]
        ax.plot([a for a, _ in ind], [100 * b for _, b in ind], "^-", color="#1f77b4", label="independent, square subnets")
        ax.set_xscale("log", base=2); ax.set_xticks(widths); ax.set_xticklabels(widths)
        ax.set_xlabel(f"width of layer {li + 1}"); ax.set_ylabel(f"layer-{li + 1} neurons < 0.01 on val (%)")
        ax.set_title(f"layer {li + 1}: low-rate share vs width ({fixed_lbl} for solid line)", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "plots", "dormancy_vs_width.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
