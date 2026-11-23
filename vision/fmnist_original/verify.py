"""Phase 0b: verify the Phase 0 findings and test whether dormant neurons are dispensable.

Nothing here trains or modifies a network. The "safe" dormant set is chosen on the
validation split only; test numbers are reported but never used for a decision.
"""
import torch

from core import masks as M
from core import profiling as P
from vision.fmnist_original import fmnist_data as TR
from core.model import SNN

COUNT_THRS = (0, 0.001, 0.01, 0.05)
ABLATION_THRS = (0, 0.001, 0.003, 0.01, 0.02, 0.05)
SAFE_CANDIDATES = (0, 0.001, 0.003, 0.01)   # "dormant" never means more than rate < 0.01
MAX_VAL_DROP_PTS = 0.5


def verify_seed(seed, device, data, art):
    model = SNN(T=25).to(device)
    model.load_state_dict(torch.load(f"{art}/primary_seed{seed}.pt", map_location=device))
    saved = torch.load(f"{art}/rates_seed{seed}.pt")
    r1, r2 = saved["rate1"].to(device), saved["rate2"].to(device)
    Xsp, ysp, Xval, yval = TR.split_heldout(data)
    res = {}

    # 1a. aggregation: 50k samples x 25 steps, membrane state reset for every sample
    _, t1, t2, _ = P.run_network(model, data["Xtr"])
    n_events = len(data["Xtr"]) * model.T
    res["aggregation"] = {
        "samples": len(data["Xtr"]), "timesteps": model.T, "denominator": n_events,
        "recomputed_matches_saved": bool(torch.allclose(t1 / n_events, r1) and torch.allclose(t2 / n_events, r2)),
        "batched_vs_single_sample": P.check_rate_aggregation(model, data["Xtr"]),
    }

    # 1b. dormant identities: train split vs held-out split
    h1, h2 = P.firing_rates(model, data["Xho"])
    res["dormant_sets"] = {}
    for thr in COUNT_THRS:
        a1, a2, b1, b2 = M.below(r1, thr), M.below(r2, thr), M.below(h1, thr), M.below(h2, thr)
        res["dormant_sets"][str(thr)] = {
            "train_count_L1": int(a1.sum()), "train_count_L2": int(a2.sum()),
            "heldout_count_L1": int(b1.sum()), "heldout_count_L2": int(b2.sum()),
            "jaccard_L1": P.jaccard(a1, b1), "jaccard_L2": P.jaccard(a2, b2),
        }

    # 1c. how many of the baseline's errors sit in the lowest-margin 20%?
    res["error_recall_lowest_20pct"] = {}
    for name, X, y in (("val", Xval, yval), ("test", data["Xte"], data["yte"])):
        logits, *_ = P.run_network(model, X)
        marg, wrong = P.margin(logits), logits.argmax(1) != y
        routed = marg < torch.quantile(marg, 0.2)
        res["error_recall_lowest_20pct"][name] = {
            "n_errors": int(wrong.sum()), "errors_in_lowest_20pct": int((wrong & routed).sum()),
            "error_recall": ((wrong & routed).sum() / wrong.sum()).item(),
            "error_rate_inside_routed": (wrong & routed).sum().item() / routed.sum().item(),
        }

    # 2. ablations of the trained, unmodified network
    sets = (("val", Xval, yval), ("test", data["Xte"], data["yte"]))
    none1, none2 = torch.zeros_like(r1, dtype=torch.bool), torch.zeros_like(r2, dtype=torch.bool)
    res["ablation"] = {}
    for thr in ABLATION_THRS:
        d1, d2 = M.partition(r1, r2, thr)
        res["ablation"][str(thr)] = {"L1_only": P.ablate(model, d1, none2, sets),
                                     "L2_only": P.ablate(model, none1, d2, sets),
                                     "both": P.ablate(model, d1, d2, sets)}
    safe = [t for t in SAFE_CANDIDATES if res["ablation"][str(t)]["both"]["val"]["delta_acc_pts"] >= -MAX_VAL_DROP_PTS]
    res["safe_threshold"] = max(safe) if safe else None
    return res


def verify(seeds, device, data, art):
    out = {"per_seed": {}}
    for seed in seeds:
        r = verify_seed(seed, device, data, art)
        out["per_seed"][str(seed)] = r
        a = r["aggregation"]["batched_vs_single_sample"]
        print(f"[phase 0b] seed {seed}: rates recomputed == saved: {r['aggregation']['recomputed_matches_saved']}; "
              f"batched vs single-sample spike count diff {a['abs_count_diff_total']:.0f} of {a['total_spikes_single']:.0f}")
        for thr, d in r["dormant_sets"].items():
            print(f"    rate {'== 0' if thr == '0' else '< ' + thr:8s} train L1/L2 {d['train_count_L1']:3d}/{d['train_count_L2']:3d}  "
                  f"held-out {d['heldout_count_L1']:3d}/{d['heldout_count_L2']:3d}  Jaccard {d['jaccard_L1']:.3f}/{d['jaccard_L2']:.3f}")
        e = r["error_recall_lowest_20pct"]
        print(f"    lowest-margin 20% holds {100 * e['val']['error_recall']:.1f}% of val errors, "
              f"{100 * e['test']['error_recall']:.1f}% of test errors")
        print("    ablation (delta accuracy in points, val / test; max |logit change| on test):")
        for thr, a in r["ablation"].items():
            print(f"      {'== 0' if thr == '0' else '< ' + thr:8s}" + "".join(
                f"  {k}: {a[k]['val']['delta_acc_pts']:+.2f} / {a[k]['test']['delta_acc_pts']:+.2f} (max {a[k]['test']['logit_max_abs_change']:.2f}, "
                f"flips {100 * a[k]['test']['pred_flip_rate']:.1f}%)" for k in ("L1_only", "L2_only", "both")))
        print(f"    largest safe dormant set (<= {MAX_VAL_DROP_PTS} pt val loss): rate threshold {r['safe_threshold']}")
    return out
