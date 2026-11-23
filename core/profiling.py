"""Firing-rate profiling, confidence margins, oracle routing, spike / synaptic-op accounting."""
import torch

RATE_THRESHOLDS = (0.001, 0.01, 0.05)


@torch.no_grad()
def run_network(model, X, dormant_on=True, bs=1000):
    """Returns logits (N,10) and per-neuron spike counts summed over samples & time."""
    model.eval()
    logits, tot1, tot2 = [], 0, 0
    per_sample = {"s1A": [], "s1D": [], "s2A": [], "s2D": []}
    for i in range(0, len(X), bs):
        lg, c1, c2 = model(X[i:i + bs], dormant_on=dormant_on, return_spikes=True)
        logits.append(lg)
        tot1 = tot1 + c1.sum(0)
        tot2 = tot2 + c2.sum(0)
        per_sample["s1A"].append((c1 * model.keep1).sum(1))
        per_sample["s1D"].append((c1 * (1 - model.keep1)).sum(1))
        per_sample["s2A"].append((c2 * model.keep2).sum(1))
        per_sample["s2D"].append((c2 * (1 - model.keep2)).sum(1))
    per_sample = {k: torch.cat(v) for k, v in per_sample.items()}
    return torch.cat(logits), tot1, tot2, per_sample


def firing_rates(model, X):
    """Mean spikes per timestep for every hidden neuron over the dataset X."""
    _, tot1, tot2, _ = run_network(model, X, dormant_on=True)
    denom = len(X) * model.T
    return tot1 / denom, tot2 / denom


def dormancy_table(rate):
    out = {"frac_rate_eq_0": (rate == 0).float().mean().item()}
    for thr in RATE_THRESHOLDS:
        out[f"frac_rate_lt_{thr}"] = (rate < thr).float().mean().item()
    return out


def margin(logits):
    top2 = logits.topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def summarize(v):
    q = torch.quantile(v, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=v.device))
    return {"mean": v.mean().item(), "p10": q[0].item(), "p25": q[1].item(),
            "median": q[2].item(), "p75": q[3].item(), "p90": q[4].item(), "n": len(v)}


def oracle_curve(marg, correct, fracs):
    """For each routed fraction f: tau = f-quantile of the margin, route margin < tau,
    accuracy if every routed sample were then classified correctly."""
    rows = []
    for f in fracs:
        tau = torch.quantile(marg, f).item() if f > 0 else float("-inf")
        routed = marg < tau if f < 1 else torch.ones_like(correct)
        acc = (correct | routed).float().mean().item()
        rows.append({"target_frac": f, "tau": tau, "routed_frac": routed.float().mean().item(),
                     "oracle_acc": acc})
    return rows


def oracle_gain_at(marg, correct, max_frac=0.2):
    """Oracle accuracy gain (in points) when the lowest-margin `max_frac` samples are routed."""
    tau = torch.quantile(marg, max_frac)
    routed = marg < tau
    return 100 * ((correct | routed).float().mean() - correct.float().mean()).item()


# ---- cost accounting -------------------------------------------------------------------
# Synaptic operations = events x structural fan-out.
#   hidden spike of a layer-1 neuron -> fan-out into layer 2
#   hidden spike of a layer-2 neuron -> fan-out 10 (output)
#   the static analog input is counted as one event per nonzero pixel per timestep.
# Dormant->active synapses are permanently zero, so they are not counted.

def cost_primary(ps, nnz_in, T, nA1, nA2, n_out=10):
    """Pruned network: only active neurons exist."""
    spikes = ps["s1A"] + ps["s2A"]
    synops = nnz_in * T * nA1 + ps["s1A"] * nA2 + ps["s2A"] * n_out
    return spikes, synops


def cost_full(ps, nnz_in, T, nA1, nA2, nD1, nD2, n_out=10):
    """Primary + dormant neurons all switched on (one pass of the whole network)."""
    spikes = ps["s1A"] + ps["s1D"] + ps["s2A"] + ps["s2D"]
    synops = (nnz_in * T * (nA1 + nD1) + ps["s1A"] * (nA2 + nD2) + ps["s1D"] * nD2
              + (ps["s2A"] + ps["s2D"]) * n_out)
    return spikes, synops


# ---- Phase 0 verification & ablation ----------------------------------------------------

def jaccard(a, b):
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 1.0


@torch.no_grad()
def check_rate_aggregation(model, X, n=500):
    """Spike counts from batched evaluation must match one-sample-at-a-time evaluation
    (fresh membrane state per sample, no leakage across samples or batches)."""
    _, b1, b2, _ = run_network(model, X[:n], bs=250)
    _, s1, s2, _ = run_network(model, X[:n], bs=1)
    tot = (s1.sum() + s2.sum()).item()
    return {"n_samples": n, "total_spikes_single": tot, "total_spikes_batched": (b1.sum() + b2.sum()).item(),
            "max_abs_count_diff_per_neuron": max((b1 - s1).abs().max().item(), (b2 - s2).abs().max().item()),
            "abs_count_diff_total": ((b1 - s1).abs().sum() + (b2 - s2).abs().sum()).item()}


@torch.no_grad()
def ablate(model, d1, d2, sets):
    """Silence neurons d1/d2 in the *trained, unmodified* network and compare with the
    intact network on each (name, X, y) in sets. Leaves the model's keep masks set."""
    model.set_dormant(d1, d2)
    out = {"n_silenced_L1": int(d1.sum()), "n_silenced_L2": int(d2.sum())}
    for name, X, y in sets:
        base, *_ = run_network(model, X, dormant_on=True)
        abl, *_ = run_network(model, X, dormant_on=False)
        diff = (abl - base).abs()
        out[name] = {
            "acc_intact": (base.argmax(1) == y).float().mean().item(),
            "acc_ablated": (abl.argmax(1) == y).float().mean().item(),
            "delta_acc_pts": 100 * ((abl.argmax(1) == y).float().mean() - (base.argmax(1) == y).float().mean()).item(),
            "pred_flip_rate": (abl.argmax(1) != base.argmax(1)).float().mean().item(),
            "logit_mean_abs_change": diff.mean().item(),
            "logit_max_abs_change": diff.max().item(),
        }
    return out
