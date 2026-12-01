"""Architecture search over supernetwork subnets with inherited weights (validation only).

For every candidate (w1, w2) the supernetwork is evaluated as is (no fine-tuning) on the
selection split, normally validation. Reported per candidate:

    val accuracy and cross-entropy; active neurons (w1 + w2); active parameters;
    estimated synaptic operations per sample (input events x w1 + layer-1 spikes x w2 +
    layer-2 spikes x classes); spikes per sample; share of the subnet's neurons below the
    dormancy rate threshold; inference latency (batch 1, median) and throughput time per
    sample (large batch); and evaluation runtime.

`select` returns the lowest-cost candidate that meets an accuracy target and a compute budget.
`export` writes the chosen subnet as a standalone core.model.SNN checkpoint and verifies that
its logits and spikes equal the supernetwork's execution of that subnet.

Nothing in this module receives the test split; test evaluation happens later, in the
benchmark phase, for architectures that were already chosen.
"""
import json, math, os, statistics, time

import torch
import torch.nn.functional as F

from core.supernet import SuperSNN, active_params

COST_METRICS = ("synops_per_sample", "active_params", "active_neurons", "latency_ms_batch1",
                "throughput_ms_per_sample")


@torch.no_grad()
def profile_subnet(model, split, widths, bs=1000, dormant_rate=0.01):
    """Accuracy, loss, spikes and synaptic operations of one subnet (or standalone SNN when
    `model` is not a SuperSNN; then `widths` must be its hidden widths)."""
    from core.supernet import run
    model.eval()
    w1, w2 = widths
    n_out = model.n_out
    correct, loss, n = 0, 0.0, 0
    syn, spk = 0.0, 0.0
    rate1 = torch.zeros(w1, device=split.device)
    rate2 = torch.zeros(w2, device=split.device)
    for i in range(0, len(split), bs):
        x, y = split[i:i + bs], split.y[i:i + bs]
        lg, c1, c2 = run(model, x, widths, return_spikes=True)
        correct += (lg.argmax(1) == y).sum().item()
        loss += F.cross_entropy(lg, y, reduction="sum").item()
        events = (x != 0).flatten(1).sum(1).float() * (model.T if x.dim() == 2 else 1)
        syn += (events * w1 + c1.sum(1) * w2 + c2.sum(1) * n_out).sum().item()
        spk += (c1.sum(1) + c2.sum(1)).sum().item()
        rate1 += c1.sum(0); rate2 += c2.sum(0)
        n += len(y)
    rate1 /= n * model.T; rate2 /= n * model.T
    return {"widths": [w1, w2], "acc": correct / n, "ce": loss / n,
            "active_neurons": w1 + w2, "active_params": active_params(model.n_in, w1, w2, n_out),
            "synops_per_sample": syn / n, "spikes_per_sample": spk / n,
            "mean_rate": {"layer1": rate1.mean().item(), "layer2": rate2.mean().item()},
            "low_rate_frac": {"layer1": (rate1 < dormant_rate).float().mean().item(),
                              "layer2": (rate2 < dormant_rate).float().mean().item(),
                              "threshold": dormant_rate}}


@torch.no_grad()
def latency(model, split, widths, n_single=50, bs=1000, repeats=3):
    """Wall-clock of this dense simulator, not a neuromorphic-hardware estimate.
    batch1: median over `n_single` single-sample forwards. throughput: best of `repeats`
    passes over `bs` samples, per sample."""
    return latency_tensor(model, split[:max(n_single, bs)], widths, n_single, bs, repeats)


@torch.no_grad()
def latency_tensor(model, x, widths, n_single=50, bs=1000, repeats=3):
    """As `latency`, on a tensor of inputs that lives on the model's device (CPU or GPU).
    Also returns the 10th / 90th percentile of the single-sample times."""
    from core.supernet import run
    model.eval()
    from core.training import device_sync
    sync = device_sync(x.device)
    x1 = x[:n_single]
    for _ in range(3):
        run(model, x1[:1], widths)
    sync()
    times = []
    for i in range(len(x1)):
        t0 = time.perf_counter(); run(model, x1[i:i + 1], widths); sync()
        times.append(time.perf_counter() - t0)
    xb = x[:bs]
    best = float("inf")
    for _ in range(repeats):
        sync(); t0 = time.perf_counter(); run(model, xb, widths); sync()
        best = min(best, time.perf_counter() - t0)
    q = sorted(times)
    return {"latency_ms_batch1": 1000 * statistics.median(times),
            "latency_ms_batch1_p10": 1000 * q[int(0.1 * (len(q) - 1))],
            "latency_ms_batch1_p90": 1000 * q[int(0.9 * (len(q) - 1))],
            "throughput_ms_per_sample": 1000 * best / len(xb), "n_single": len(x1), "throughput_batch": len(xb)}


def search(model, split, candidates, bs=1000, dormant_rate=0.01, log=print):
    """Evaluate every candidate on `split` (validation) with inherited weights."""
    assert isinstance(model, SuperSNN)
    assert split.name != "test", "architecture search must not see the test split"
    rows = []
    t_all = time.time()
    for w in candidates:
        t0 = time.time()
        r = profile_subnet(model, split, w, bs, dormant_rate)
        r.update(latency(model, split, w))
        r["eval_seconds"] = time.time() - t0
        rows.append(r)
        log(f"    {w[0]:4d} x {w[1]:4d}  val {100 * r['acc']:.2f}%  ce {r['ce']:.4f}  synops {r['synops_per_sample'] / 1e6:.2f}M  "
            f"params {r['active_params'] / 1e3:.0f}k  lat {r['latency_ms_batch1']:.2f} ms")
    return rows, time.time() - t_all


def pareto(rows, cost="synops_per_sample"):
    """Candidates not dominated in (higher accuracy, lower cost)."""
    front = [r for r in rows if not any(o["acc"] >= r["acc"] and o[cost] <= r[cost] and
                                        (o["acc"] > r["acc"] or o[cost] < r[cost]) for o in rows)]
    return sorted(front, key=lambda r: r[cost])


def select(rows, target, budget, cost="synops_per_sample"):
    """Lowest-cost candidate with acc >= target accuracy and every budgeted metric within budget.

    target: {"val_acc": absolute or None, "max_drop_pts_from_largest": float or None}; when both
            are given the stricter (higher) threshold applies.
    budget: {metric: max value} for any of COST_METRICS (missing / None = unlimited).
    Ties on cost go to the more accurate candidate. Returns (choice or None, decision record)."""
    if cost not in COST_METRICS:
        raise ValueError(f"cost metric must be one of {COST_METRICS}")
    largest = max(rows, key=lambda r: (r["widths"][0] * r["widths"][1], r["widths"]))
    thresholds = []
    if target.get("val_acc") is not None:
        thresholds.append(float(target["val_acc"]))
    if target.get("max_drop_pts_from_largest") is not None:
        thresholds.append(largest["acc"] - target["max_drop_pts_from_largest"] / 100)
    thr = max(thresholds) if thresholds else 0.0
    budget = {k: v for k, v in (budget or {}).items() if v is not None}
    for k in budget:
        if k not in COST_METRICS:
            raise ValueError(f"unknown budget metric {k}")
    ok = [r for r in rows if r["acc"] >= thr and all(r[k] <= v for k, v in budget.items())]
    choice = min(ok, key=lambda r: (r[cost], -r["acc"])) if ok else None
    record = {"cost_metric": cost, "target": target, "acc_threshold": thr, "budget": budget,
              "largest_widths": largest["widths"], "largest_acc": largest["acc"],
              "n_candidates": len(rows), "n_feasible": len(ok),
              "selected_widths": choice["widths"] if choice else None,
              "reason": ("lowest " + cost + " among candidates meeting the target and budget") if choice
              else "no candidate meets both the accuracy target and the budget"}
    return choice, record


@torch.no_grad()
def export(model, widths, path, verify_split, n_verify=512):
    """Save the subnet as a standalone SNN checkpoint + architecture JSON and verify that the
    extracted network reproduces the supernetwork's logits and hidden spikes exactly."""
    sub = model.extract(widths)
    x = verify_split[:n_verify]
    a, a1, a2 = model(x, tuple(widths), return_spikes=True)
    b, b1, b2 = sub(x, return_spikes=True)
    check = {"n_samples": len(x), "logits_equal": bool(torch.equal(a, b)),
             "spikes_equal": bool(torch.equal(a1, b1) and torch.equal(a2, b2)),
             "max_abs_logit_diff": (a - b).abs().max().item()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(sub.state_dict(), path)
    arch = {"model": "core.model.SNN", **sub.config(), "checkpoint": os.path.basename(path), "verification": check}
    json.dump(arch, open(os.path.splitext(path)[0] + ".json", "w"), indent=1)
    if not (check["logits_equal"] and check["spikes_equal"]):
        raise AssertionError(f"extracted subnet {widths} does not reproduce the supernetwork: {check}")
    return sub, arch


def rank_correlation(a, b):
    """Spearman rho and Kendall tau-b between two score lists (ties handled by average ranks)."""
    n = len(a)
    if n < 2:
        return {"n": n, "spearman": float("nan"), "kendall_tau_b": float("nan")}

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    rho = cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
    conc = disc = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif da * db > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ta) * (conc + disc + tb))
    tau = (conc - disc) / denom if denom > 0 else float("nan")
    return {"n": n, "spearman": rho, "kendall_tau_b": tau, "concordant": conc, "discordant": disc}
