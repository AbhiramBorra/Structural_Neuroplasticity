"""The original Fashion-MNIST study (moved unchanged from run.py; only imports and paths were
updated). Still started from the repository root with the original commands:

    python run.py --phase 0 | 0b | 1 | 2 | all   [--seeds 0 1 2] [--force]

Writes results.json, plots/ and artifacts/ in this folder (vision/fmnist_original/).

Phase 0 : train primary SNNs, profile firing rates, confidence margins, oracle routing, kill-test.
Phase 0b: verify the Phase 0 findings; ablate dormant neurons; pick the safely removable set.
Phase 1 : freeze primary, train specialist neurons as a residual pathway, controls, tau sweep.
Phase 2 : follow-up on existing checkpoints: hard-example mining from the 50k train split
          (A) vs. uniform sampling (B) vs. the old 7k pool at the new budget (C). Not part of 'all'.
"""
import argparse, copy, json, os, time
import numpy as np
import torch

from core import profiling as P
from core.model import SNN
from vision.fmnist_original import fmnist_data as TR
from vision.fmnist_original import followup as F2
from vision.fmnist_original import phase1 as P1
from vision.fmnist_original import verify as V

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
RESULTS = os.path.join(HERE, "results.json")
PLOTS = os.path.join(HERE, "plots")
T = 25
DORMANT_THR = 0.01
ORACLE_FRACS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0]


def load_results():
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}


def save_results(r):
    json.dump(r, open(RESULTS, "w"), indent=1)


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


# =========================================================================================
# Phase 0
# =========================================================================================

def phase0(seeds, device, data, epochs):
    os.makedirs(ART, exist_ok=True)
    out = {"per_seed": {}, "config": {"arch": "784-800-800-10", "T": T, "beta": 0.9, "epochs": epochs,
                                      "batch_size": 128, "lr": 1e-3, "device": str(device)}}
    for seed in seeds:
        print(f"[phase 0] seed {seed}")
        torch.manual_seed(seed); np.random.seed(seed)
        model = SNN(T=T).to(device)
        t0 = time.time()
        hist = TR.train_primary(model, data, epochs=epochs, seed=seed)
        train_time = time.time() - t0
        torch.save(model.state_dict(), f"{ART}/primary_seed{seed}.pt")

        r1, r2 = P.firing_rates(model, data["Xtr"])
        torch.save({"rate1": r1.cpu(), "rate2": r2.cpu()}, f"{ART}/rates_seed{seed}.pt")
        both = torch.cat([r1, r2])

        res = {"train_seconds": train_time, "history": hist,
               "dormancy": {"layer1": P.dormancy_table(r1), "layer2": P.dormancy_table(r2),
                            "both": P.dormancy_table(both)}}
        for split, X, y in (("test", data["Xte"], data["yte"]), ("heldout", data["Xho"], data["yho"])):
            logits, *_ = P.run_network(model, X)
            marg, correct = P.margin(logits), logits.argmax(1) == y
            res[split] = {
                "accuracy": correct.float().mean().item(),
                "margin_correct": P.summarize(marg[correct]),
                "margin_wrong": P.summarize(marg[~correct]),
                "oracle_curve": P.oracle_curve(marg, correct, ORACLE_FRACS),
                "oracle_gain_pts_at_20pct": P.oracle_gain_at(marg, correct, 0.2),
            }
            if split == "test":
                torch.save({"margin": marg.cpu(), "correct": correct.cpu()}, f"{ART}/margins_seed{seed}.pt")
        out["per_seed"][str(seed)] = res
        d = res["dormancy"]
        print(f"    test acc {100 * res['test']['accuracy']:.2f}%  dormant(<0.01): "
              f"L1 {100 * d['layer1']['frac_rate_lt_0.01']:.1f}%  L2 {100 * d['layer2']['frac_rate_lt_0.01']:.1f}%  "
              f"oracle gain@20% (held-out) {res['heldout']['oracle_gain_pts_at_20pct']:.2f} pts")

    # Kill-test: decided on train-split firing rates and HELD-OUT margins (test is only reported).
    ps = out["per_seed"].values()
    dorm = float(np.mean([r["dormancy"]["both"]["frac_rate_lt_0.01"] for r in ps]))
    gain = float(np.mean([r["heldout"]["oracle_gain_pts_at_20pct"] for r in ps]))
    gain_test = float(np.mean([r["test"]["oracle_gain_pts_at_20pct"] for r in ps]))
    out["kill_test"] = {"dormant_frac_mean": dorm, "oracle_gain_pts_heldout_mean": gain,
                        "oracle_gain_pts_test_mean": gain_test,
                        "dormant_ok": dorm >= 0.10, "oracle_ok": gain >= 0.5,
                        "passed": dorm >= 0.10 and gain >= 0.5}
    print(f"[kill-test] dormant fraction {100 * dorm:.1f}% (need >= 10%)   "
          f"oracle gain @<=20% routed {gain:.2f} pts held-out / {gain_test:.2f} pts test (need >= 0.5)   "
          f"=> {'PASS' if out['kill_test']['passed'] else 'FAIL'}")
    results = load_results()
    results["phase0"] = out
    save_results(results)
    plot_phase0(seeds, out)
    return out


# =========================================================================================
# Phase 0b (verification + ablations) and Phase 1 (see verify.py / phase1.py)
# =========================================================================================

def phase0b(seeds, device, data):
    out = V.verify(seeds, device, data, ART)
    results = load_results()
    results["phase0_verify"] = out
    save_results(results)
    return out


def phase1(seeds, device, data, epochs, tag):
    results = load_results()
    ver = results.get("phase0_verify", {}).get("per_seed", {})
    per_seed = {}
    for seed in seeds:
        assert str(seed) in ver, "run --phase 0b first (it selects the safely removable dormant set)"
        thr = ver[str(seed)]["safe_threshold"]
        assert thr is not None, f"seed {seed}: no dormant set can be silenced within 0.5 pt validation loss"
        t0 = time.time()
        per_seed[str(seed)] = P1.phase1_seed(seed, device, data, ART, thr, epochs)
        per_seed[str(seed)]["seconds"] = time.time() - t0
    results[tag] = {"per_seed": per_seed, "aggregate": P1.aggregate(per_seed),
                    "config": {"hard_frac": P1.HARD_FRAC, "epochs": epochs, "batch_size": P1.SPEC_BS, "lr": 1e-3,
                               "n_val": TR.N_VAL, "alphas": P1.ALPHAS, "sweep_fracs": P1.SWEEP_FRACS,
                               "configs": {k: list(v) for k, v in P1.CONFIGS.items()}}}
    save_results(results)
    plot_phase1(results[tag], tag)
    return results[tag]


def phase2(seeds, device, data, epochs, tag):
    results = load_results()
    ver, p1 = results["phase0_verify"]["per_seed"], results["phase1"]["per_seed"]
    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = F2.followup_seed(seed, device, data, ART, ver[str(seed)]["safe_threshold"], epochs)
    previous = {"pool7k_hard_390steps": [p1[str(s)]["configs"]["dormant_reinit_hard"]["methods"]["gated_sel"]["acc"] for s in seeds],
                "pool7k_uniform_390steps": [p1[str(s)]["configs"]["dormant_reinit_uniform"]["methods"]["gated_sel"]["acc"] for s in seeds]}
    results = load_results()
    results[tag] = {"per_seed": per_seed, "aggregate": F2.aggregate(per_seed, previous), "previous_gated_test_acc": previous,
                    "config": {"hard_frac_train": F2.HARD_FRAC_TRAIN, "batch_size": F2.BS, "max_epochs": epochs, "lr": 1e-3,
                               "checkpoint_selection": "best validation gated accuracy (3k validation partition)"}}
    save_results(results)
    plot_phase2(results[tag], tag)
    return results[tag]


# =========================================================================================
# Plots
# =========================================================================================
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e5df",
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                         "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6})
    return plt


def plot_phase0(seeds, out):
    plt = _style()
    os.makedirs(PLOTS, exist_ok=True)
    # firing-rate histograms (first seed); rate==0 gets its own bar left of the log axis
    rates = torch.load(f"{ART}/rates_seed{seeds[0]}.pt")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    floor = 1e-4
    bins = np.logspace(np.log10(floor), 0, 41)
    for ax, key, name in zip(axes, ("rate1", "rate2"), ("Hidden layer 1", "Hidden layer 2")):
        r = rates[key].numpy()
        nz = r[r > 0]
        ax.hist(np.clip(nz, floor, None), bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
        ax.bar(floor * 0.55, (r == 0).sum(), width=floor * 0.25, color=INK2)
        ax.set_xscale("log")
        ax.axvline(DORMANT_THR, color=INK2, linestyle="--", linewidth=1)
        ax.text(DORMANT_THR * 0.9, 0.97, "dormant < 0.01", transform=ax.get_xaxis_transform(), ha="right", va="top",
                color=INK2, fontsize=9)
        ax.set_title(f"{name}: {100 * (r < DORMANT_THR).mean():.1f}% dormant, {100 * (r == 0).mean():.1f}% silent")
        ax.set_xlabel("mean firing rate (spikes / timestep); grey bar = exactly 0")
        ax.set_xlim(floor * 0.4, 1)
    axes[0].set_ylabel("neurons (of 800)")
    fig.suptitle(f"Firing-rate distribution over the 50k train split (seed {seeds[0]})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "firing_rate_hist.png"), dpi=150); plt.close(fig)

    # oracle routing curve (test), mean over seeds, thin lines per seed
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    curves = [out["per_seed"][str(s)]["test"]["oracle_curve"] for s in seeds]
    x = 100 * np.mean([[r["routed_frac"] for r in c] for c in curves], axis=0)
    ys = 100 * np.array([[r["oracle_acc"] for r in c] for c in curves])
    for y in ys:
        ax.plot(x, y, color=BLUE, linewidth=0.8, alpha=0.35)
    ax.plot(x, ys.mean(0), color=BLUE, marker="o")
    ax.axvline(20, color=INK2, linestyle="--", linewidth=1)
    i20 = ORACLE_FRACS.index(0.20)
    ax.annotate(f"20% routed: {ys.mean(0)[i20]:.1f}%  (+{ys.mean(0)[i20] - ys.mean(0)[0]:.1f} pts)",
                (x[i20], ys.mean(0)[i20]), xytext=(8, -16), textcoords="offset points", color=INK)
    ax.annotate(f"no routing: {ys.mean(0)[0]:.1f}%", (x[0], ys.mean(0)[0]), xytext=(8, -4),
                textcoords="offset points", color=INK)
    ax.set_xlabel("samples routed (lowest top-2 margin first), %")
    ax.set_ylabel("test accuracy if routed samples were all corrected, %")
    ax.set_title(f"Oracle routing upper bound (mean of {len(seeds)} seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "oracle_curve.png"), dpi=150); plt.close(fig)


def plot_phase1(res, tag="phase1"):
    plt = _style()
    os.makedirs(PLOTS, exist_ok=True)
    suffix = "" if tag == "phase1" else f"_{tag}"
    agg, per_seed = res["aggregate"]["configs"], res["per_seed"]
    seeds = list(per_seed)

    # 1. accuracy vs synaptic operations across the tau sweep (proposed method)
    sw = agg[P1.MAIN]["sweep"]
    fig, ax = plt.subplots(figsize=(8.4, 5))

    def line(xk, yk, color, label, marker="o", ls="-"):
        x = np.array([r[xk]["mean"] for r in sw]) / 1e6
        y = 100 * np.array([r[yk]["mean"] for r in sw]); e = 100 * np.array([r[yk]["std"] for r in sw])
        ax.errorbar(x, y, yerr=e, color=color, marker=marker, linestyle=ls, label=label, capsize=2, elinewidth=1)

    line("synops", "acc", BLUE, "margin routing, two full passes (as specified)")
    line("synops_cached", "acc", AQUA, "margin routing, primary spikes cached", marker="s")
    line("synops", "random_acc", ORANGE, "random routing, two full passes", marker="^", ls="--")
    for (cfg, meth), label, off in (((P1.MAIN, "primary"), "pruned primary", (8, -12)),
                                    ((P1.MAIN, "always_on"), "dormant specialist, always on", (8, 6)),
                                    (("dormant_reinit_uniform", "always_on"), "trained on all samples, always on", (8, -12)),
                                    (("newexpert_reinit_hard", "always_on"), "new expert, always on", (8, 6))):
        m = agg[cfg]["methods"][meth]
        ax.errorbar(m["synops"]["mean"] / 1e6, 100 * m["acc"]["mean"], yerr=100 * m["acc"]["std"], color=INK,
                    marker="D", capsize=2, elinewidth=1, linestyle="none")
        ax.annotate(label, (m["synops"]["mean"] / 1e6, 100 * m["acc"]["mean"]), xytext=off,
                    textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("estimated synaptic operations per sample (millions)")
    ax.set_ylabel("test accuracy, %")
    ax.set_title(f"Accuracy vs. synaptic operations, tau sweep (mean ± std, {len(seeds)} seeds)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, f"acc_vs_synops{suffix}.png"), dpi=150); plt.close(fig)

    # 2. controls: accuracy change relative to the untouched trained network of the same seed
    labels = {"dormant_reinit_hard": "Dormant, re-init, hard+easy (proposed)",
              "dormant_reinit_uniform": "Dormant, re-init, all pool samples",
              "dormant_reinit_alltrain": "Dormant, re-init, all train data",
              "dormant_untouched_hard": "Dormant, weights untouched",
              "dormant_threshold_hard": "Dormant, thresholds lowered",
              "random_reinit_hard": "Random neurons, re-init",
              "newexpert_reinit_hard": "New neurons added (same param count)"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = (("primary", "primary alone", INK2, "o"), ("always_on", "specialist always on", ORANGE, "s"),
              ("gated_sel", "specialist, margin-gated", BLUE, "D"))
    for i, cfg in enumerate(labels):
        for j, (meth, lab, col, mk) in enumerate(series):
            d = [100 * (per_seed[s]["configs"][cfg]["methods"][meth]["acc"] - per_seed[s]["original_network_acc"]["test"])
                 for s in seeds]
            ypos = i + (j - 1) * 0.22
            if np.mean(d) < -4:      # far off scale (random neurons removed from the primary): annotate instead
                ax.annotate(f"primary alone: {np.mean(d):.0f} ± {np.std(d, ddof=1) if len(d) > 1 else 0:.0f} pts (off scale)",
                            (-3.9, ypos), fontsize=8.5, color=INK2, va="center")
                continue
            ax.scatter(d, [ypos] * len(d), color=col, s=14, alpha=0.45, linewidths=0)
            ax.errorbar(np.mean(d), ypos, xerr=np.std(d, ddof=1) if len(d) > 1 else 0, color=col, marker=mk, markersize=7,
                        capsize=3, elinewidth=1.2, label=lab if i == 0 else None, markeredgecolor=SURFACE,
                        markeredgewidth=1)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-4, 3)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels.values()); ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test accuracy change vs. the untouched trained network of the same seed, points\n"
                  "(marker = mean ± std over seeds, small dots = individual seeds)")
    ax.set_title("Recycled dormant neurons vs. capacity controls")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, f"controls{suffix}.png"), dpi=150); plt.close(fig)


def plot_phase2(res, tag="followup"):
    plt = _style()
    os.makedirs(PLOTS, exist_ok=True)
    per_seed = res["per_seed"]
    seeds = list(per_seed)
    variants = (("A_train50k_hard", "A: 50k train, hard + ordinary", BLUE),
                ("B_train50k_uniform", "B: 50k train, uniform", ORANGE),
                ("C_pool7k_hard", "C: 7k pool, hard + ordinary", AQUA))
    cols = (("acc", "accuracy, specialist always on, %"), ("correction_rate", "primary errors corrected, %"),
            ("induced_error_rate", "primary-correct predictions broken, %"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for r, split in enumerate(("train", "val")):
        for c, (key, ylabel) in enumerate(cols):
            ax = axes[r, c]
            for v, label, color in variants:
                ys = 100 * np.array([[row[split][key] for row in per_seed[s]["variants"][v]["curves"]] for s in seeds])
                x = np.arange(ys.shape[1])
                for y in ys:
                    ax.plot(x, y, color=color, linewidth=0.7, alpha=0.3)
                ax.plot(x, ys.mean(0), color=color, label=label)
            if key == "acc" and split == "val":
                prim = 100 * np.mean([per_seed[s]["variants"]["A_train50k_hard"]["curves"][0]["val"]["primary_acc"] for s in seeds])
                ax.axhline(prim, color=INK2, linestyle="--", linewidth=1)
                ax.annotate("primary alone", (30, prim), xytext=(0, 4), textcoords="offset points", color=INK2,
                            fontsize=8.5, ha="right")
            ax.set_title(("Training data (each variant's own)" if split == "train" else "Validation (3k, untouched)")
                         if c == 0 else "")
            ax.set_ylabel(ylabel)
            if r == 1:
                ax.set_xlabel("epoch")
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3, fontsize=9.5)
    fig.suptitle(f"Follow-up learning curves, specialist always on (bold = mean of {len(seeds)} seeds, thin = individual seeds)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(os.path.join(PLOTS, f"{tag}_learning_curves.png"), dpi=150); plt.close(fig)

    # validation accuracy of the gated system (the checkpoint-selection criterion)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for v, label, color in variants:
        ys = 100 * np.array([[row["val_gated_acc_best_tau"] for row in per_seed[s]["variants"][v]["curves"]] for s in seeds])
        for y in ys:
            ax.plot(np.arange(ys.shape[1]), y, color=color, linewidth=0.7, alpha=0.3)
        ax.plot(np.arange(ys.shape[1]), ys.mean(0), color=color, label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy, margin-gated (best threshold), %")
    ax.set_title("Checkpoint-selection criterion per epoch")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, f"{tag}_val_gated.png"), dpi=150); plt.close(fig)


# =========================================================================================

def main(args):
    """args: parsed by run.py (phase, seeds, epochs, spec_epochs, tag, followup_epochs, force)."""
    args.seeds = args.seeds or [0, 1, 2]          # legacy pipeline: unchanged behaviour
    args.followup_epochs = args.followup_epochs or F2.MAX_EPOCHS

    device = TR.get_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    data = TR.load_data(device)

    if args.phase in ("0", "all"):
        t0 = time.time()
        phase0(args.seeds, device, data, args.epochs)
        print(f"[phase 0] done in {(time.time() - t0) / 60:.1f} min")
    if args.phase in ("0b", "all"):
        t0 = time.time()
        phase0b(args.seeds, device, data)
        print(f"[phase 0b] done in {(time.time() - t0) / 60:.1f} min")
    if args.phase in ("1", "all"):
        p0 = load_results().get("phase0")
        assert p0, "run phase 0 first"
        if not p0["kill_test"]["passed"] and not args.force:
            print("Kill-test failed: stopping before phase 1 (see results.json; use --force to override).")
            return
        t0 = time.time()
        phase1(args.seeds, device, data, args.spec_epochs, args.tag)
        print(f"[phase 1] done in {(time.time() - t0) / 60:.1f} min")
    if args.phase == "2":
        t0 = time.time()
        phase2(args.seeds, device, data, args.followup_epochs, "followup" if args.tag == "phase1" else args.tag)
        print(f"[phase 2] done in {(time.time() - t0) / 60:.1f} min")
