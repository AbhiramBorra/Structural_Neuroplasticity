"""Fashion-MNIST data loading and primary training exactly as in the original study
(moved unchanged from train.py). Re-exports the shared training utilities so the original
experiment code can keep calling them as TR.<name>."""
import os

import torch
import torch.nn.functional as F
from torchvision import datasets

from core.data import REPO
from core.training import (accuracy, ensure_firing, get_device, group_grad_norms, hard_easy_sampler,  # noqa: F401
                           specialist_steps, train_residual, uniform_sampler)

SPLIT_SEED = 1234  # the 50k/10k split is the same for every model seed
N_VAL = 3000       # held-out samples reserved for validation (never trained on)


def split_heldout(data):
    """Held-out 10k -> 7k specialist-training pool + 3k validation set."""
    Xho, yho = data["Xho"], data["yho"]
    return Xho[:-N_VAL], yho[:-N_VAL], Xho[-N_VAL:], yho[-N_VAL:]


def load_data(device, root=os.path.join(REPO, "data")):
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
