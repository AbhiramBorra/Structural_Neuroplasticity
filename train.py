"""Data loading and training loops (primary network, residual specialist)."""
import math
import torch
import torch.nn.functional as F
from torchvision import datasets

from profiling import run_network

SPLIT_SEED = 1234  # the 50k/10k split is the same for every model seed
N_VAL = 3000       # held-out samples reserved for validation (never trained on)


def split_heldout(data):
    """Held-out 10k -> 7k specialist-training pool + 3k validation set."""
    Xho, yho = data["Xho"], data["yho"]
    return Xho[:-N_VAL], yho[:-N_VAL], Xho[-N_VAL:], yho[-N_VAL:]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data(device, root="data"):
    """Fashion-MNIST as flat [0,1] tensors on the device: 50k train / 10k held-out / 10k test."""
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    X = tr.data.float().div(255).flatten(1)
    y = tr.targets.clone()
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SPLIT_SEED))
    tr_idx, ho_idx = perm[:50000], perm[50000:]
    d = {
        "Xtr": X[tr_idx], "ytr": y[tr_idx],
        "Xho": X[ho_idx], "yho": y[ho_idx],
        "Xte": te.data.float().div(255).flatten(1), "yte": te.targets.clone(),
    }
    return {k: v.to(device) for k, v in d.items()}


@torch.no_grad()
def accuracy(model, X, y, dormant_on=True):
    logits, *_ = run_network(model, X, dormant_on=dormant_on)
    return (logits.argmax(1) == y).float().mean().item()


def train_primary(model, data, epochs=10, bs=128, lr=1e-3, seed=0, log=print):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    X, y = data["Xtr"], data["ytr"]
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g).to(X.device)
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        ho = accuracy(model, data["Xho"], data["yho"])
        history.append({"epoch": ep + 1, "train_loss": tot / len(X), "heldout_acc": ho})
        log(f"    epoch {ep + 1:2d}  loss {tot / len(X):.4f}  held-out acc {100 * ho:.2f}%")
    return history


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
