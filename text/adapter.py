"""Text adapter: AG News, one frozen sentence embedding per article (static input)."""
import hashlib, os

import numpy as np
import torch

from core.data import REPO, Dataset, Split, finish, resolve

MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifests")   # versioned with the code


# ---- AG News (static text: frozen sentence embeddings) ---------------------------------------

def _embed_ag_news(root, model_name, batch_size, device):
    path = os.path.join(root, "ag_news", f"emb_{model_name.replace('/', '__')}.pt")
    if os.path.exists(path):
        return torch.load(path), path
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    raw = load_dataset("fancyzhx/ag_news", cache_dir=os.path.join(root, "hf_cache"))
    enc = SentenceTransformer(model_name, device=str(device), cache_folder=os.path.join(root, "hf_cache"))
    out = {"model": model_name, "class_names": raw["train"].features["label"].names}
    for split in ("train", "test"):
        texts = raw[split]["text"]
        emb = enc.encode(texts, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=True,
                         normalize_embeddings=False)
        out[split] = {"X": emb.float().cpu(), "y": torch.tensor(raw[split]["label"]),
                      "text_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    return out, path


def ag_news(device, root=os.path.join(REPO, "data"), timesteps=25, embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            val_size=10000, split_seed=1234, normalize="standardize", max_train=None, embed_batch_size=256,
            manifest=True, **_):
    """AG News (4 classes). Each article -> one frozen sentence embedding (static input,
    repeated over T like an image). Validation = `val_size` articles drawn from the official
    train set with `split_seed`; test = the official test set. Standardization statistics
    come from the training split only."""
    emb, path = _embed_ag_news(root, embedding_model, embed_batch_size, device)
    Xall, yall = emb["train"]["X"], emb["train"]["y"]
    perm = torch.randperm(len(Xall), generator=torch.Generator().manual_seed(split_seed))
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    if max_train:
        tr_idx = tr_idx[:max_train]
    Xte, yte = emb["test"]["X"], emb["test"]["y"]
    stats = {}
    if normalize == "standardize":
        # all-MiniLM-L6-v2 has 3 numerically constant output dimensions (std ~1e-33..1e-8);
        # they are set to exactly 0 instead of being blown up by the standardization.
        mu, sd = Xall[tr_idx].mean(0), Xall[tr_idx].std(0)
        const = sd < 1e-6
        sd = sd.clamp_min(1e-6)
        f = lambda Z: ((Z - mu) / sd).masked_fill(const, 0.0)
        stats = {"mean_sha256": hashlib.sha256(mu.numpy().tobytes()).hexdigest(),
                 "constant_features_zeroed": const.nonzero().flatten().tolist()}
    elif normalize in (None, "none"):
        f = lambda Z: Z
    else:
        raise ValueError(normalize)
    sp = {"train": Split("train", f(Xall[tr_idx]).to(device), yall[tr_idx], tr_idx, device),
          "val": Split("val", f(Xall[val_idx]).to(device), yall[val_idx], val_idx, device),
          "test": Split("test", f(Xte).to(device), yte, torch.arange(len(Xte)), device)}
    ds = Dataset("ag_news" + (f"_max{max_train}" if max_train else ""), "text", "static", Xall.shape[1], 4,
                 timesteps, list(emb["class_names"]), sp,
                 {"source": "HF datasets fancyzhx/ag_news", "embedding_model": embedding_model,
                  "embedding_cache": path, "split_seed": split_seed,
                  "embedding_sha256": hashlib.sha256(Xall.numpy().tobytes()).hexdigest(), "val_size": val_size, "max_train": max_train,
                  "normalize": normalize, **stats,
                  "text_sha256": {k: emb[k]["text_sha256"] for k in ("train", "test")},
                  "ids": "row index in the official train (train/val) or test (test) file"})
    return finish(ds, MANIFEST_DIR, manifest)
