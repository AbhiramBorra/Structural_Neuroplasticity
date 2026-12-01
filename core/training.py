"""Shared training utilities: device selection, accuracy, batch samplers, the residual
(specialist) training loop, and the firing check after revival. Modality-agnostic: X can be a
tensor or a core.data.Split."""
import math
import torch
import torch.nn.functional as F
from core.profiling import run_network


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_sync(device):
    """A function that waits until queued GPU work on `device` has finished (CUDA or Apple MPS);
    a no-op on CPU. Needed for wall-clock timing, because GPU kernels run asynchronously."""
    kind = torch.device(device).type
    if kind == "cuda":
        return torch.cuda.synchronize
    if kind == "mps":
        return torch.mps.synchronize
    return lambda: None


@torch.no_grad()
def accuracy(model, X, y, dormant_on=True):
    logits, *_ = run_network(model, X, dormant_on=dormant_on)
    return (logits.argmax(1) == y).float().mean().item()


# ---- batch samplers for the residual phase ---------------------------------------------

def hard_easy_sampler(hard_idx, easy_idx, bs, seed):
    """Each batch: bs/2 hard samples (cycled in shuffled epochs) + bs/2 random easy samples."""
    g = torch.Generator().manual_seed(seed)
    half = bs // 2
    state = {"perm": torch.randperm(len(hard_idx), generator=g), "pos": 0}

    def sample():
        if state["pos"] >= len(hard_idx):
            state["perm"], state["pos"] = torch.randperm(len(hard_idx), generator=g), 0
        h = hard_idx[state["perm"][state["pos"]:state["pos"] + half]]
        state["pos"] += half
        e = easy_idx[torch.randint(len(easy_idx), (len(h),), generator=g)]
        return torch.cat([h, e])
    return sample


def uniform_sampler(n, bs, seed):
    g = torch.Generator().manual_seed(seed)
    return lambda: torch.randint(n, (bs,), generator=g)


def specialist_steps(n_hard, bs, epochs):
    """One epoch = one pass over the hard pool at bs/2 hard samples per batch."""
    return epochs * math.ceil(n_hard / (bs // 2))


def group_grad_norms(model, d1, d2):
    return {
        "into_dormant_L1 (fc1 rows)": model.fc1.weight.grad[d1].norm().item(),
        "into_dormant_L2 (fc2 rows)": model.fc2.weight.grad[d2].norm().item(),
        "dormant_L2_to_output (fc3 cols)": model.fc3.weight.grad[:, d2].norm().item(),
    }


def train_residual(model, freezer, X, y, sampler, steps, d1, d2, lr=1e-3, check=None, check_every=50):
    """Train only the unmasked (dormant) weights. Logits = frozen primary + dormant contribution;
    cross-entropy on the sum. No weight decay; grads masked before the Adam step and the
    frozen weights restored after it."""
    opt = torch.optim.Adam(list(freezer.params.values()), lr=lr, weight_decay=0.0)
    grad_log, losses, n_checks = {}, [], 0
    model.train()
    for step in range(steps):
        idx = sampler().to(X.device)
        loss = F.cross_entropy(model(X[idx], dormant_on=True), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        freezer.mask_grads()
        if step in (0, 5, steps - 1):
            grad_log[f"step_{step}"] = group_grad_norms(model, d1, d2)
        opt.step()
        freezer.reapply()
        losses.append(loss.item())
        if check is not None and (step % check_every == 0 or step == steps - 1):
            check(model)          # asserts the primary's logits/spikes are still bit-identical
            n_checks += 1
    k = max(1, steps // 10)
    return {"grad_norms": grad_log, "loss_first": sum(losses[:k]) / k, "loss_last": sum(losses[-k:]) / k,
            "steps": steps, "primary_stability_checks_passed": n_checks}


@torch.no_grad()
def ensure_firing(model, X, d1, d2, min_rate=0.01, min_frac=0.5, max_halvings=6, adjust=True):
    """After revival: check dormant neurons fire. If fewer than `min_frac` of a layer's
    dormant neurons reach `min_rate`, halve their threshold (and say so) and re-check."""
    log = []
    if not adjust:
        max_halvings = 0          # only measure
    for attempt in range(max_halvings + 1):
        _, t1, t2, _ = run_network(model, X, dormant_on=True)
        denom = len(X) * model.T
        entry = {"attempt": attempt}
        ok = True
        for name, tot, d, lif in (("L1", t1, d1, model.lif1), ("L2", t2, d2, model.lif2)):
            if d.sum() == 0:
                continue
            r = tot[d] / denom
            frac = (r >= min_rate).float().mean().item()
            entry[name] = {"mean_rate": r.mean().item(), "frac_firing": frac,
                           "threshold": lif.threshold[d].mean().item()}
            if frac < min_frac:
                ok = False
                if attempt < max_halvings:
                    lif.threshold[d] *= 0.5
                    entry[name]["action"] = "threshold halved"
        log.append(entry)
        if ok:
            break
    return log
