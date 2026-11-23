"""Original Fashion-MNIST study, Phase 1 (experiment code; the generic building blocks it
uses now live in core/specialists.py).

Phase 1: freeze the primary, train specialist neurons as a residual pathway, with controls.

Every configuration = (which neurons become the specialist, how they are initialised,
what data they are trained on). All configurations of a seed get the same number of
optimizer steps, batch size and learning rate.
"""
import copy, time
import numpy as np
import torch

from core import masks as M
from core import profiling as P
from core.model import SNN
from core.specialists import eval_split, latency_ms, metrics, predictions, setup  # noqa: F401 (used as P1.*)
from vision.fmnist_original import fmnist_data as TR

T = 25
HARD_FRAC = 0.175            # hard pool = lowest-margin 17.5% of the specialist-training pool
SPEC_BS = 64
SWEEP_FRACS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0]
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]      # residual correction strength, chosen on validation

# name: (specialist neurons, init mode, training data)
CONFIGS = {
    "dormant_reinit_hard":     ("dormant", "reinit",    "hard"),      # the proposed method
    "dormant_reinit_uniform":  ("dormant", "reinit",    "uniform"),   # all samples of the same pool, no hard focus
    "dormant_reinit_alltrain": ("dormant", "reinit",    "alltrain"),  # all 50k train + pool, no hard focus
    "dormant_untouched_hard":  ("dormant", "untouched", "hard"),      # keep the dormant neurons' trained weights
    "dormant_threshold_hard":  ("dormant", "threshold", "hard"),      # keep weights, lower thresholds
    "random_reinit_hard":      ("random",  "reinit",    "hard"),      # same number of randomly chosen neurons
    "newexpert_reinit_hard":   ("new",     "reinit",    "hard"),      # brand-new neurons, same parameter count
}
MAIN = "dormant_reinit_hard"


# ---- one seed ----------------------------------------------------------------------------

def phase1_seed(seed, device, data, art, safe_thr, epochs, log=print):
    log(f"[phase 1] seed {seed}  (dormant = rate {'== 0' if safe_thr == 0 else '< ' + str(safe_thr)})")
    base = SNN(T=T).to(device)
    base.load_state_dict(torch.load(f"{art}/primary_seed{seed}.pt", map_location=device))
    rates = torch.load(f"{art}/rates_seed{seed}.pt")
    r1, r2 = rates["rate1"].to(device), rates["rate2"].to(device)
    Xsp, ysp, Xval, yval = TR.split_heldout(data)
    Xte, yte = data["Xte"], data["yte"]
    xb = Xval[:256]                                           # fixed batch for the exact-freeze unit test
    res = {"dormant_threshold": safe_thr,
           "original_network_acc": {"val": TR.accuracy(base, Xval, yval), "test": TR.accuracy(base, Xte, yte)},
           "configs": {}}
    n_hard = int(round(HARD_FRAC * len(Xsp)))
    steps = TR.specialist_steps(n_hard, SPEC_BS, epochs)
    res["train_steps"], res["n_hard_train"] = steps, n_hard

    for name, (kind, init, regime) in CONFIGS.items():
        torch.manual_seed(seed); np.random.seed(seed)
        net, reference, d1, d2, masks, info = setup(kind, init, base, r1, r2, safe_thr, seed, Xsp, xb)

        # hard pool: this configuration's own primary margins on the specialist-training pool
        lp_sp, *_ = P.run_network(net, Xsp, dormant_on=False)
        m_sp = P.margin(lp_sp)
        tau_train = torch.kthvalue(m_sp, n_hard + 1).values.item()      # exactly n_hard samples below it
        hard_idx, easy_idx = (m_sp < tau_train).nonzero().squeeze(1).cpu(), (m_sp >= tau_train).nonzero().squeeze(1).cpu()
        if regime == "hard":
            X, y, sampler = Xsp, ysp, TR.hard_easy_sampler(hard_idx, easy_idx, SPEC_BS, seed)
        elif regime == "uniform":
            X, y, sampler = Xsp, ysp, TR.uniform_sampler(len(Xsp), SPEC_BS, seed)
        else:
            X, y = torch.cat([data["Xtr"], Xsp]), torch.cat([data["ytr"], ysp])
            sampler = TR.uniform_sampler(len(X), SPEC_BS, seed)

        fz = M.Freezer(net, masks)
        t0 = time.time()
        tr = TR.train_residual(net, fz, X, y, sampler, steps, d1, d2,
                               check=lambda m: M.test_primary_exact(m, reference, xb))
        tr["seconds"] = time.time() - t0
        assert fz.intact(), "frozen weights drifted"
        M.test_primary_exact(net, reference, Xte[:512])
        _, t1, t2, _ = P.run_network(net, Xval, dormant_on=True)
        tr["specialist_rate_after_training"] = {"L1": (t1[d1] / (len(Xval) * T)).mean().item(),
                                                "L2": (t2[d2] / (len(Xval) * T)).mean().item()}
        info.update({"tau_train": tau_train, "training": tr,
                     "primary_acc_on_hard_train_pool": (lp_sp.argmax(1) == ysp)[hard_idx.to(device)].float().mean().item()})

        va, te = eval_split(net, Xval, yval), eval_split(net, Xte, yte)
        nD1, nD2 = int(d1.sum()), int(d2.sum())
        nA1, nA2 = net.n_h1 - nD1, net.n_h2 - nD2
        costs = (*P.cost_primary(te["ps"], te["nnz"], T, nA1, nA2), *P.cost_full(te["ps"], te["nnz"], T, nA1, nA2, nD1, nD2))
        hard_te = te["margin"] < tau_train
        all_te, none_te = torch.ones_like(hard_te), torch.zeros_like(hard_te)

        def val_acc(tau, alpha):
            return (predictions(va, va["margin"] < tau, alpha) == va["y"]).float().mean().item()

        taus = [float("-inf") if f == 0 else float("inf") if f == 1 else torch.quantile(va["margin"], f).item()
                for f in SWEEP_FRACS]
        # routing threshold and correction strength chosen on validation
        # (ties -> fewer samples routed, then alpha closest to 1)
        grid = [(val_acc(tau, a), -f, -abs(a - 1), tau, a) for f, tau in zip(SWEEP_FRACS, taus) for a in ALPHAS]
        _, _, _, tau_sel, alpha_sel = max(grid)
        alpha_on = max((val_acc(float("inf"), a), -abs(a - 1), a) for a in ALPHAS)[2]
        routed_sel = te["margin"] < tau_sel

        g = torch.Generator().manual_seed(1000 + seed)

        def random_routing(frac, alpha, n_draws=20):
            k, runs = int(round(frac * len(hard_te))), []
            for _ in range(n_draws):
                routed = torch.zeros(len(hard_te), dtype=torch.bool)
                routed[torch.randperm(len(hard_te), generator=g)[:k]] = True
                runs.append(metrics(te, routed.to(device), alpha, costs, hard_te))
            return {k_: float(np.mean([r[k_] for r in runs])) for k_ in runs[0]}

        p_ok = te["lp"].argmax(1) == te["y"]
        methods = {
            "primary": metrics(te, none_te, 1.0, costs, hard_te),
            "always_on": metrics(te, all_te, 1.0, costs, hard_te),
            "always_on_alpha_sel": metrics(te, all_te, alpha_on, costs, hard_te),
            "gated_sel": metrics(te, routed_sel, alpha_sel, costs, hard_te),
            "gated_tau_train": metrics(te, hard_te, 1.0, costs, hard_te),
            "random_routing_sel": random_routing(routed_sel.float().mean().item(), alpha_sel),
            "oracle_sel": {"acc": (p_ok | routed_sel).float().mean().item(), "routed_frac": routed_sel.float().mean().item()},
        }
        # an always-on network is a single pass: no primary pass to duplicate
        for k in ("always_on", "always_on_alpha_sel"):
            methods[k]["spikes"] = methods[k]["spikes_cached"]; methods[k]["synops"] = methods[k]["synops_cached"]
        sweep = []
        for f, tau in zip(SWEEP_FRACS, taus):
            routed = te["margin"] < tau
            row = {"target_frac": f, "tau": tau, "val_acc": val_acc(tau, 1.0), **metrics(te, routed, 1.0, costs, hard_te)}
            row["random_acc"] = random_routing(row["routed_frac"], 1.0, n_draws=5)["acc"]
            row["oracle_acc"] = (p_ok | routed).float().mean().item()
            sweep.append(row)
        info.update({"selected": {"tau": tau_sel, "alpha": alpha_sel, "always_on_alpha": alpha_on,
                                  "val_acc": val_acc(tau_sel, alpha_sel), "val_acc_primary": val_acc(float("-inf"), 1.0)},
                     "hard_subset_frac_test": hard_te.float().mean().item(),
                     "latency_ms_per_sample": latency_ms(net, Xte, routed_sel),
                     "methods": methods, "sweep": sweep})
        res["configs"][name] = info
        m = methods
        log(f"    {name:24s} loss {tr['loss_first']:.3f}->{tr['loss_last']:.3f} | primary {100 * m['primary']['acc']:.2f} "
            f"| always-on {100 * m['always_on']['acc']:.2f} | gated {100 * m['gated_sel']['acc']:.2f} "
            f"(routed {100 * m['gated_sel']['routed_frac']:.0f}%, alpha {alpha_sel}, fixed {m['gated_sel']['n_fixed']}, "
            f"broke {m['gated_sel']['n_broken']}) | random-route {100 * m['random_routing_sel']['acc']:.2f}")
    return res


# ---- aggregation across seeds --------------------------------------------------------------

def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "per_seed": [float(v) for v in a]}


COMPARISONS = [  # (A, B): report acc(A) - acc(B) in points, paired by seed
    ((MAIN, "gated_sel"), (MAIN, "primary")),
    ((MAIN, "always_on"), (MAIN, "primary")),
    ((MAIN, "gated_sel"), (MAIN, "always_on")),
    ((MAIN, "gated_sel"), (MAIN, "random_routing_sel")),
    ((MAIN, "gated_sel"), ("dormant_reinit_uniform", "gated_sel")),
    ((MAIN, "always_on"), ("dormant_reinit_uniform", "always_on")),
    ((MAIN, "always_on"), ("dormant_reinit_alltrain", "always_on")),
    ((MAIN, "gated_sel"), ("dormant_untouched_hard", "gated_sel")),
    ((MAIN, "gated_sel"), ("dormant_threshold_hard", "gated_sel")),
    ((MAIN, "gated_sel"), ("random_reinit_hard", "gated_sel")),
    ((MAIN, "gated_sel"), ("newexpert_reinit_hard", "gated_sel")),
    ((MAIN, "always_on"), ("random_reinit_hard", "always_on")),
    ((MAIN, "always_on"), ("newexpert_reinit_hard", "always_on")),
    (("newexpert_reinit_hard", "gated_sel"), ("newexpert_reinit_hard", "primary")),
    (("random_reinit_hard", "gated_sel"), ("random_reinit_hard", "primary")),
]


def aggregate(per_seed):
    seeds = list(per_seed)
    first = per_seed[seeds[0]]["configs"]
    agg = {"configs": {}, "comparisons_acc_pts": {}}
    for c in first:
        agg["configs"][c] = {
            "methods": {m: {k: mean_std([per_seed[s]["configs"][c]["methods"][m][k] for s in seeds])
                            for k in first[c]["methods"][m]} for m in first[c]["methods"]},
            "sweep": [{k: (mean_std([per_seed[s]["configs"][c]["sweep"][i][k] for s in seeds]) if k != "target_frac" else row[k])
                       for k in row} for i, row in enumerate(first[c]["sweep"])],
            "latency_ms_per_sample": {k: mean_std([per_seed[s]["configs"][c]["latency_ms_per_sample"][k] for s in seeds])
                                      for k in first[c]["latency_ms_per_sample"]},
        }
    for (ca, ma), (cb, mb) in COMPARISONS:
        d = [100 * (per_seed[s]["configs"][ca]["methods"][ma]["acc"] - per_seed[s]["configs"][cb]["methods"][mb]["acc"])
             for s in seeds]
        ms = mean_std(d)
        sa = 100 * agg["configs"][ca]["methods"][ma]["acc"]["std"]
        sb = 100 * agg["configs"][cb]["methods"][mb]["acc"]["std"]
        # an improvement is only claimed if it exceeds one std of either method and of the paired difference
        ms.update({"std_A": sa, "std_B": sb, "exceeds_one_std": bool(abs(ms["mean"]) > max(sa, sb, ms["std"]))})
        agg["comparisons_acc_pts"][f"{ca}/{ma} - {cb}/{mb}"] = ms
    return agg
