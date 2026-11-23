"""Vision adapter: Fashion-MNIST (static image input), split identical to the original study."""
import os

import numpy as np
import torch

from core.data import REPO, Dataset, Split, finish, resolve

MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifests")   # versioned with the code

FMNIST_SPLIT_SEED = 1234      # identical to the original study (vision/fmnist_original/fmnist_data.py)
FMNIST_N_VAL = 3000


# ---- Fashion-MNIST (static image) ------------------------------------------------------------

def fashion_mnist(device, root=os.path.join(REPO, "data"), timesteps=25, manifest=True, **_):
    """Exactly the original split: the 60k official train set permuted with seed 1234 ->
    50k train / 7k specialist pool / 3k validation; 10k official test. Pixels in [0, 1]."""
    from torchvision import datasets
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    X = tr.data.float().div(255).flatten(1)
    y = tr.targets.clone()
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(FMNIST_SPLIT_SEED))
    tr_idx, ho_idx = perm[:50000], perm[50000:]
    pool_idx, val_idx = ho_idx[:-FMNIST_N_VAL], ho_idx[-FMNIST_N_VAL:]
    Xte, yte = te.data.float().div(255).flatten(1), te.targets.clone()
    sp = {name: Split(name, X[idx].to(device), y[idx], idx, device)
          for name, idx in (("train", tr_idx), ("pool", pool_idx), ("val", val_idx))}
    sp["test"] = Split("test", Xte.to(device), yte, torch.arange(len(Xte)), device)
    ds = Dataset("fashion_mnist", "image", "static", 784, 10, timesteps, list(tr.classes), sp,
                 {"source": "torchvision.datasets.FashionMNIST", "split_seed": FMNIST_SPLIT_SEED,
                  "ids": "row index in the official train (train/pool/val) or test (test) file",
                  "preprocessing": "pixels / 255, flattened 28x28"})
    return finish(ds, MANIFEST_DIR, manifest)
