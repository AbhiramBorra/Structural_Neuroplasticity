"""Follow-up (phase 2): was the specialist limited by too few hard examples, by too little
optimization, or does hard-example sampling simply not help?

Uses the existing primary checkpoints and dormant masks; the primary is never retrained.
Three recycled-neuron specialists per seed, identical in architecture, initial weights,
batch size and number of optimizer updates:

  A_train50k_hard    : 50% hard + 50% ordinary, both from the 50k primary-training split
                       (hard = lowest 20% primary top-2 margin on that split)
  B_train50k_uniform : uniform sampling from the 50k primary-training split
  C_pool7k_hard      : 50% hard + 50% ordinary from the previous 7k specialist pool
                       (same data as the earlier experiment, new training budget)

C vs. the earlier result isolates more optimization; A vs. C more data; A vs. B hard sampling.
Checkpoint (epoch), routing threshold and correction strength are chosen on the untouched 3k
validation partition only. The test set is evaluated once, on the selected checkpoint.
"""
import copy, math, time
import numpy as np
import torch
import torch.nn.functional as F

from core import masks as M
from vision.fmnist_original import phase1 as P1
from core import profiling as P
from vision.fmnist_original import fmnist_data as TR
from core.model import SNN

T = 25
HARD_FRAC_TRAIN = 0.20
BS = 256
MAX_EPOCHS = 30
VARIANTS = ("A_train50k_hard", "B_train50k_uniform", "C_pool7k_hard")


def always_on_stats(lp, lf, y):
    p_ok, ok = lp.argmax(1) == y, lf.argmax(1) == y
    return {"acc": ok.float().mean().item(), "primary_acc": p_ok.float().mean().item(),
            "correction_rate": (ok & ~p_ok).sum().item() / max(1, (~p_ok).sum().item()),
            "induced_error_rate": (~ok & p_ok).sum().item() / max(1, p_ok.sum().item())}


@torch.no_grad()
def epoch_eval(net, Xtr_eval, ytr_eval, va_lp, va_margin, Xval, yval, taus, d1, d2):
    """Learning-curve row. Train/validation only; the test set is not touched here."""
    tr_lp, *_ = P.run_network(net, Xtr_eval, dormant_on=False)
    tr_lf, *_ = P.run_network(net, Xtr_eval, dormant_on=True)
    va_lf, t1, t2, _ = P.run_network(net, Xval, dormant_on=True)
    p_pred, f_pred = va_lp.argmax(1), va_lf.argmax(1)
    gated = [(torch.where(va_margin < tau, f_pred, p_pred) == yval).float().mean().item() for tau in taus]
    denom = len(Xval) * T
    return {"train": always_on_stats(tr_lp, tr_lf, ytr_eval), "val": always_on_stats(va_lp, va_lf, yval),
            "val_gated_acc_best_tau": max(gated),
            "specialist_rate_L1": (t1[d1] / denom).mean().item(), "specialist_rate_L2": (t2[d2] / denom).mean().item()}


def train_variant(net, reference, fz, d1, d2, X, y, sampler, steps_per_epoch, epochs, Xtr_eval, ytr_eval,
                  Xval, yval, taus, xb):
    """Trains for `epochs` epochs, evaluates after each, keeps the weights of the best
    validation epoch (early stopping by checkpoint selection; every run does the same
    number of updates so the learning curves are complete and budgets are identical)."""
    opt = torch.optim.Adam(list(fz.params.values()), lr=1e-3, weight_decay=0.0)
    va_lp, *_ = P.run_network(net, Xval, dormant_on=False)       # frozen: identical at every epoch
    va_margin = P.margin(va_lp)
    curves = [{"epoch": 0, "train_loss": None,
               **epoch_eval(net, Xtr_eval, ytr_eval, va_lp, va_margin, Xval, yval, taus, d1, d2)}]
    best = {"epoch": 0, "score": curves[0]["val_gated_acc_best_tau"], "state": copy.deepcopy(net.state_dict())}
    for ep in range(1, epochs + 1):
        net.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            idx = sampler().to(X.device)
            loss = F.cross_entropy(net(X[idx], dormant_on=True), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            fz.mask_grads()
            opt.step()
            fz.reapply()
            tot += loss.item()
        # freeze assertions after every epoch
        assert fz.intact(), "frozen weights drifted"
        M.test_primary_exact(net, reference, xb)
        row = {"epoch": ep, "train_loss": tot / steps_per_epoch,
               **epoch_eval(net, Xtr_eval, ytr_eval, va_lp, va_margin, Xval, yval, taus, d1, d2)}
        curves.append(row)
        if row["val_gated_acc_best_tau"] > best["score"] + 1e-9:          # ties -> earlier epoch
            best = {"epoch": ep, "score": row["val_gated_acc_best_tau"], "state": copy.deepcopy(net.state_dict())}
    net.load_state_dict(best["state"])
    return curves, best["epoch"]


def followup_seed(seed, device, data, art, thr, epochs, log=print):
    log(f"[phase 2] seed {seed}")
    base = SNN(T=T).to(device)
    base.load_state_dict(torch.load(f"{art}/primary_seed{seed}.pt", map_location=device))   # never retrained
    rates = torch.load(f"{art}/rates_seed{seed}.pt")
    r1, r2 = rates["rate1"].to(device), rates["rate2"].to(device)
    Xtr, ytr, Xte, yte = data["Xtr"], data["ytr"], data["Xte"], data["yte"]
    Xsp, ysp, Xval, yval = TR.split_heldout(data)
    xb = Xval[:256]

    # Same protocol as before: recycled dormant neurons, Kaiming re-init, zero output weights.
    torch.manual_seed(seed); np.random.seed(seed)
    net0, reference, d1, d2, masks, info = P1.setup("dormant", "reinit", base, r1, r2, thr, seed, Xsp, xb)

    def pools(X):
        lp, *_ = P.run_network(net0, X, dormant_on=False)       # frozen primary's margins
        m = P.margin(lp)
        return m, lp

    m_tr, lp_tr = pools(Xtr)
    n_hard = int(round(HARD_FRAC_TRAIN * len(Xtr)))
    tau_hard = torch.kthvalue(m_tr, n_hard + 1).values.item()
    hard_tr, easy_tr = (m_tr < tau_hard).nonzero().squeeze(1).cpu(), (m_tr >= tau_hard).nonzero().squeeze(1).cpu()
    m_sp, _ = pools(Xsp)
    n_hard_sp = int(round(P1.HARD_FRAC * len(Xsp)))            # the earlier experiment's pool definition
    tau_sp = torch.kthvalue(m_sp, n_hard_sp + 1).values.item()
    hard_sp, easy_sp = (m_sp < tau_sp).nonzero().squeeze(1).cpu(), (m_sp >= tau_sp).nonzero().squeeze(1).cpu()

    steps_per_epoch = math.ceil(n_hard / (BS // 2))            # one pass over the 10k hard pool in variant A
    g = torch.Generator().manual_seed(7000 + seed)
    tr_eval_idx = torch.randperm(len(Xtr), generator=g)[:5000].to(device)   # fixed subset for "training accuracy"
    plans = {
        "A_train50k_hard": (Xtr, ytr, TR.hard_easy_sampler(hard_tr, easy_tr, BS, seed), Xtr[tr_eval_idx], ytr[tr_eval_idx]),
        "B_train50k_uniform": (Xtr, ytr, TR.uniform_sampler(len(Xtr), BS, seed), Xtr[tr_eval_idx], ytr[tr_eval_idx]),
        "C_pool7k_hard": (Xsp, ysp, TR.hard_easy_sampler(hard_sp, easy_sp, BS, seed), Xsp[:5000], ysp[:5000]),
    }
    res = {"n_recruited": {"L1": int(d1.sum()), "L2": int(d2.sum())}, "trainable_weights": info["trainable_weights"],
           "hard_pool_train": {"n": len(hard_tr), "margin_threshold": tau_hard,
                               "primary_acc_on_hard": (lp_tr.argmax(1) == ytr)[hard_tr.to(device)].float().mean().item(),
                               "primary_acc_on_train": (lp_tr.argmax(1) == ytr).float().mean().item(),
                               "share_of_train_errors": ((lp_tr.argmax(1) != ytr)[hard_tr.to(device)].sum()
                                                         / (lp_tr.argmax(1) != ytr).sum()).item()},
           "steps_per_epoch": steps_per_epoch, "epochs": epochs, "batch_size": BS,
           "total_updates": steps_per_epoch * epochs, "variants": {}}

    va0 = P1.eval_split(net0, Xval, yval)
    taus = [float("-inf") if f == 0 else float("inf") if f == 1 else torch.quantile(va0["margin"], f).item()
            for f in P1.SWEEP_FRACS]
    nD1, nD2 = int(d1.sum()), int(d2.sum())
    nA1, nA2 = net0.n_h1 - nD1, net0.n_h2 - nD2

    for name, (X, y, sampler, Xe, ye) in plans.items():
        torch.manual_seed(seed)
        net = copy.deepcopy(net0)                               # identical initial weights for A, B, C
        fz = M.Freezer(net, masks)
        t0 = time.time()
        curves, best_epoch = train_variant(net, reference, fz, d1, d2, X, y, sampler, steps_per_epoch, epochs,
                                           Xe, ye, Xval, yval, taus, xb)
        secs = time.time() - t0
        assert fz.intact()
        M.test_primary_exact(net, reference, Xte[:512])

        # selected checkpoint: tau and alpha on validation, then one test evaluation
        va, te = P1.eval_split(net, Xval, yval), P1.eval_split(net, Xte, yte)

        def val_acc(tau, alpha):
            return (P1.predictions(va, va["margin"] < tau, alpha) == va["y"]).float().mean().item()

        grid = [(val_acc(tau, a), -f, -abs(a - 1), tau, a) for f, tau in zip(P1.SWEEP_FRACS, taus) for a in P1.ALPHAS]
        _, _, _, tau_sel, alpha_sel = max(grid)
        costs = (*P.cost_primary(te["ps"], te["nnz"], T, nA1, nA2), *P.cost_full(te["ps"], te["nnz"], T, nA1, nA2, nD1, nD2))
        hard_te = te["margin"] < tau_sp                          # same hard-subset definition as before
        routed = te["margin"] < tau_sel
        methods = {"primary": P1.metrics(te, torch.zeros_like(routed), 1.0, costs, hard_te),
                   "always_on": P1.metrics(te, torch.ones_like(routed), 1.0, costs, hard_te),
                   "gated_sel": P1.metrics(te, routed, alpha_sel, costs, hard_te)}
        methods["always_on"]["spikes"] = methods["always_on"]["spikes_cached"]
        methods["always_on"]["synops"] = methods["always_on"]["synops_cached"]
        methods["gated_sel"]["oracle_acc_same_routing"] = ((te["lp"].argmax(1) == te["y"]) | routed).float().mean().item()
        _, t1, t2, _ = P.run_network(net, Xte, dormant_on=True)
        denom = len(Xte) * T
        res["variants"][name] = {
            "curves": curves, "best_epoch": best_epoch, "seconds": secs,
            "selected": {"tau": tau_sel, "alpha": alpha_sel, "val_acc": val_acc(tau_sel, alpha_sel),
                         "val_acc_primary": val_acc(float("-inf"), 1.0)},
            "recruited_firing_rate_test": {"L1": (t1[d1] / denom).mean().item(), "L2": (t2[d2] / denom).mean().item(),
                                           "L1_routed_only": (te["ps"]["s1D"][routed].mean() / (nD1 * T)).item() if routed.any() else 0.0,
                                           "L2_routed_only": (te["ps"]["s2D"][routed].mean() / (nD2 * T)).item() if routed.any() else 0.0},
            "methods": methods,
        }
        m = methods["gated_sel"]
        log(f"    {name:20s} best epoch {best_epoch:2d} | val {100 * val_acc(tau_sel, alpha_sel):.2f} | test primary "
            f"{100 * methods['primary']['acc']:.2f} always-on {100 * methods['always_on']['acc']:.2f} gated {100 * m['acc']:.2f} "
            f"(routed {100 * m['routed_frac']:.0f}%, alpha {alpha_sel}, fixed {m['n_fixed']}, broke {m['n_broken']}) | {secs:.0f}s")
    return res


def aggregate(per_seed, previous):
    """previous: {label: [per-seed gated test acc]} from the earlier 7k-pool experiment."""
    seeds = list(per_seed)
    ms = P1.mean_std
    agg = {"variants": {}, "comparisons_acc_pts": {}}
    for v in VARIANTS:
        agg["variants"][v] = {
            "best_epoch": ms([per_seed[s]["variants"][v]["best_epoch"] for s in seeds]),
            "recruited_rate_L1": ms([per_seed[s]["variants"][v]["recruited_firing_rate_test"]["L1"] for s in seeds]),
            "recruited_rate_L2": ms([per_seed[s]["variants"][v]["recruited_firing_rate_test"]["L2"] for s in seeds]),
            "methods": {m: {k: ms([per_seed[s]["variants"][v]["methods"][m][k] for s in seeds])
                            for k in per_seed[seeds[0]]["variants"][v]["methods"][m]}
                        for m in ("primary", "always_on", "gated_sel")}}

    def acc(v, m):
        return [100 * per_seed[s]["variants"][v]["methods"][m]["acc"] for s in seeds]

    series = {f"{v}/{m}": acc(v, m) for v in VARIANTS for m in ("always_on", "gated_sel")}
    series["primary"] = acc("A_train50k_hard", "primary")
    series.update({f"previous/{k}": [100 * x for x in vals] for k, vals in previous.items()})
    pairs = [("A_train50k_hard/gated_sel", "primary"), ("B_train50k_uniform/gated_sel", "primary"),
             ("C_pool7k_hard/gated_sel", "primary"),
             ("A_train50k_hard/gated_sel", "B_train50k_uniform/gated_sel"),          # hard-example sampling
             ("A_train50k_hard/always_on", "B_train50k_uniform/always_on"),
             ("A_train50k_hard/gated_sel", "C_pool7k_hard/gated_sel"),               # more data
             ("C_pool7k_hard/gated_sel", "previous/pool7k_hard_390steps"),           # more optimization
             ("A_train50k_hard/gated_sel", "previous/pool7k_hard_390steps"),
             ("B_train50k_uniform/gated_sel", "previous/pool7k_hard_390steps")]
    for a, b in pairs:
        d = np.array(series[a]) - np.array(series[b])
        r = ms(d)
        sa, sb = float(np.std(series[a], ddof=1)), float(np.std(series[b], ddof=1))
        r.update({"std_A": sa, "std_B": sb, "same_sign_all_seeds": bool((d > 0).all() or (d < 0).all()),
                  "exceeds_one_std": bool(abs(r["mean"]) > max(sa, sb, r["std"]))})
        agg["comparisons_acc_pts"][f"{a} - {b}"] = r
    return agg
