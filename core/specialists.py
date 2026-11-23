"""Specialist building blocks shared by every experiment (moved unchanged from the original
phase1.py): set up recycled / random / new specialist neurons on a frozen primary, and score
gated, always-on and primary-only predictions."""
import copy, time

import torch

from core import masks as M
from core import profiling as P
from core import training as TR


# ---- setup ---------------------------------------------------------------------------------

def setup(kind, init, base, rate1, rate2, thr, seed, Xprobe, xb):
    """Returns the model ready for specialist training, an untouched reference, flags, masks, info."""
    dd1, dd2 = M.partition(rate1, rate2, thr)                 # the dormant sets
    blocked = None
    if kind == "dormant":
        model, d1, d2 = copy.deepcopy(base), dd1, dd2
    elif kind == "random":                                     # matched capacity, ignores firing rate
        g = torch.Generator().manual_seed(500 + seed)
        d1, d2 = torch.zeros_like(dd1), torch.zeros_like(dd2)
        d1[torch.randperm(len(d1), generator=g)[:int(dd1.sum())]] = True
        d2[torch.randperm(len(d2), generator=g)[:int(dd2.sum())]] = True
        model = copy.deepcopy(base)
    else:                                                      # "new": append neurons to the intact network
        model, d1, d2 = M.widen(base, int(dd1.sum()), int(dd2.sum()))
        blocked = torch.cat([dd1, torch.zeros(int(dd1.sum()), dtype=torch.bool, device=dd1.device)])
    model.set_dormant(d1, d2)
    reference = copy.deepcopy(model)
    info = {"n_specialist_L1": int(d1.sum()), "n_specialist_L2": int(d2.sum()),
            "overlap_with_dormant_L1": int((d1[:len(dd1)] & dd1).sum()), "overlap_with_dormant_L2": int((d2[:len(dd2)] & dd2).sum())}

    M.sever(model, d1, d2)
    M.test_primary_exact(model, reference, xb)
    M.revive(model, d1, d2, init)
    if blocked is not None:                                    # old dormant L1 -> new L2 stays absent
        with torch.no_grad():
            model.fc2.weight[d2[:, None] & blocked[None, :]] = 0.0
    info["firing_check"] = TR.ensure_firing(model, Xprobe, d1, d2, adjust=init in ("reinit", "threshold"))
    M.test_primary_exact(model, reference, xb)
    with torch.no_grad():
        contrib = (model(xb, dormant_on=True) - model(xb, dormant_on=False)).abs().max().item()
        info["specialist_logit_contribution_at_init_max_abs"] = contrib
        if init != "untouched":
            assert contrib == 0.0, "specialist must contribute exactly zero at init"
        if kind == "new":
            info["primary_vs_original_network_max_abs_logit_diff"] = \
                (model(xb, dormant_on=False) - base(xb, dormant_on=True)).abs().max().item()
    masks = M.build_masks(model, d1, d2, blocked)
    info["trainable_weights"] = int(sum(m.sum() for m in masks.values()))
    return model, reference, d1, d2, masks, info


# ---- evaluation ----------------------------------------------------------------------------

def eval_split(model, X, y):
    """Primary-only pass and specialist-enabled pass on one split."""
    lp, _, _, _ = P.run_network(model, X, dormant_on=False)
    lf, _, _, ps = P.run_network(model, X, dormant_on=True)
    return {"y": y, "lp": lp, "lf": lf, "margin": P.margin(lp), "ps": ps, "nnz": (X > 0).sum(1).float()}


def predictions(ev, routed, alpha=1.0):
    """Routed samples: primary logits + alpha * specialist contribution. Others: primary."""
    full = (ev["lp"] + alpha * (ev["lf"] - ev["lp"])).argmax(1)
    return torch.where(routed, full, ev["lp"].argmax(1))


def metrics(ev, routed, alpha, costs, hard):
    y = ev["y"]
    p_ok = ev["lp"].argmax(1) == y                       # "originally correct" = primary correct
    ok = predictions(ev, routed, alpha) == y
    n_wrong, n_right = (~p_ok).sum().item(), p_ok.sum().item()
    fixed, broken = (ok & ~p_ok).sum().item(), (~ok & p_ok).sum().item()
    r = routed.float()
    sp_p, so_p, sp_f, so_f = costs
    return {
        "acc": ok.float().mean().item(),
        "acc_orig_wrong": fixed / n_wrong,               # = error correction rate
        "acc_orig_correct": 1 - broken / n_right,        # = 1 - induced error rate
        "error_correction_rate": fixed / n_wrong,
        "induced_error_rate": broken / n_right,
        "n_fixed": fixed, "n_broken": broken,
        "hard_acc": ok[hard].float().mean().item(),
        "routed_frac": r.mean().item(),
        "error_recall": (routed & ~p_ok).sum().item() / n_wrong,   # share of primary errors that get routed
        # two-pass exactly as specified: primary pass for all + a complete second pass for routed samples
        "spikes": (sp_p + r * sp_f).mean().item(),
        "synops": (so_p + r * so_f).mean().item(),
        # if the frozen primary's spikes are cached, routed samples only pay for the specialist
        "spikes_cached": (sp_p + r * (sp_f - sp_p)).mean().item(),
        "synops_cached": (so_p + r * (so_f - so_p)).mean().item(),
    }


@torch.no_grad()
def latency_ms(model, X, routed, bs=1000, repeats=3):
    """Wall-clock per sample of this dense simulator (not a neuromorphic-hardware estimate):
    primary pass, specialist-enabled pass, and two-pass routing (primary for all + second pass for routed)."""
    sync = torch.cuda.synchronize if X.is_cuda else (lambda: None)

    def run(Xs, on):
        for i in range(0, len(Xs), bs):
            model(Xs[i:i + bs], dormant_on=on)

    def timed(fn):
        best = float("inf")
        for _ in range(repeats):
            sync(); t0 = time.perf_counter(); fn(); sync()
            best = min(best, time.perf_counter() - t0)
        return 1000 * best / len(X)

    model.eval()
    run(X[:bs], True)                                     # warm-up
    Xr = X[routed]
    return {"primary_pass": timed(lambda: run(X, False)), "specialist_enabled_pass": timed(lambda: run(X, True)),
            "two_pass_routing": timed(lambda: (run(X, False), run(Xr, True))), "routed_frac": routed.float().mean().item()}
