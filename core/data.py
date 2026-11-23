"""Common dataset interface for the shared SNN framework, plus adapters.

Every adapter returns a `Dataset`:
  name, modality, input_type ("static" | "temporal"), n_features, n_classes, timesteps,
  input_shape  per-sample model input: (F,) for static, (T, F) for temporal
  class_names, splits {"train", "val", "test", ...: Split}, manifest (split IDs + provenance)

A `Split` behaves like the tensors the original code indexed: len(split), split[i:j],
split[index_tensor] and split[bool_mask] return float32 batches on the compute device,
shaped [B, F] (static) or [B, T, F] (temporal). `split.y` holds labels, `split.ids` the
sample IDs (row numbers in the source's official train / test file). Large datasets keep
their storage compact (e.g. uint8 spike counts) and convert per batch.

Split manifests: the IDs of every split are written to `<modality>/manifests/<name>.json` (in the repo)
together with a SHA-256 per split. If a manifest already exists, a rebuilt split must
match it exactly or loading fails, so splits cannot drift silently between machines.

Adapters live with their modality and are found by name through `ADAPTERS`:
  fashion_mnist  vision/adapter.py  static image; reproduces the original 50k/7k/3k/10k split
  ag_news        text/adapter.py    static text: frozen sentence embeddings
  shd            audio/adapter.py   temporal audio: Spiking Heidelberg Digits as binned spikes
  synthetic      this file          static or temporal, for tests
A config may also name any adapter directly as "package.module:function".
"""
import hashlib, importlib, json, os
from dataclasses import dataclass, field

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve(path):
    """Relative paths (data roots, output folders) are taken relative to the repository root,
    so commands work from any working directory."""
    return path if os.path.isabs(path) else os.path.join(REPO, path)


# ---- containers ---------------------------------------------------------------------------

class Split:
    def __init__(self, name, X, y, ids, device):
        assert len(X) == len(y) == len(ids)
        self.name, self.X, self.ids = name, X, ids.cpu().long()
        self.y = y.to(device).long()
        self.device = torch.device(device)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, key):
        if isinstance(key, torch.Tensor):
            key = key.to(self.X.device)
        return self.X[key].to(self.device, torch.float32)

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    def subset(self, idx, name=None):
        idx = torch.as_tensor(idx).long()
        return Split(name or f"{self.name}_subset", self.X[idx.to(self.X.device)], self.y[idx.to(self.y.device)],
                     self.ids[idx.cpu()], self.device)

    def batches(self, batch_size, shuffle=False, generator=None):
        """Yields (x, y, idx). x: [B, F] or [B, T, F] float32 on the device."""
        order = torch.randperm(len(self), generator=generator) if shuffle else torch.arange(len(self))
        for i in range(0, len(self), batch_size):
            idx = order[i:i + batch_size]
            yield self[idx], self.y[idx.to(self.y.device)], idx

    def input_events(self, timesteps, batch_size=1000):
        """Input events per sample over the whole presentation: nonzero features x T for a
        static input (each nonzero value is delivered at every timestep, as in the original
        synaptic-operation count), nonzero entries for a temporal input."""
        out = []
        for i in range(0, len(self), batch_size):
            x = self[i:i + batch_size]
            out.append((x != 0).flatten(1).sum(1).float() * (timesteps if x.dim() == 2 else 1))
        return torch.cat(out)


@dataclass
class Dataset:
    name: str
    modality: str
    input_type: str
    n_features: int
    n_classes: int
    timesteps: int
    class_names: list
    splits: dict
    manifest: dict = field(default_factory=dict)

    @property
    def input_shape(self):
        return (self.n_features,) if self.input_type == "static" else (self.timesteps, self.n_features)

    def describe(self):
        return {"name": self.name, "modality": self.modality, "input_type": self.input_type,
                "n_features": self.n_features, "n_classes": self.n_classes, "timesteps": self.timesteps,
                "input_shape": list(self.input_shape), "class_names": list(self.class_names),
                "split_sizes": {k: len(v) for k, v in self.splits.items()},
                "manifest_sha256": self.manifest.get("sha256")}


# ---- manifests ------------------------------------------------------------------------------

def _ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def finish(ds, manifest_dir, check=True):
    """Build the manifest, then write it to `manifest_dir/<name>.json` or, if that file
    exists, verify the rebuilt splits against it."""
    splits = {}
    for k, s in ds.splits.items():
        counts = torch.bincount(s.y.cpu(), minlength=ds.n_classes).tolist()
        splits[k] = {"n": len(s), "ids_sha256": _ids_sha(s.ids), "class_counts": counts,
                     "ids": s.ids.tolist()}
    body = {"dataset": ds.name, "modality": ds.modality, "input_type": ds.input_type,
            "n_features": ds.n_features, "n_classes": ds.n_classes, "timesteps": ds.timesteps,
            "class_names": list(ds.class_names), "provenance": ds.manifest, "splits": splits}
    digest = hashlib.sha256(json.dumps({k: v["ids_sha256"] for k, v in splits.items()}, sort_keys=True)
                            .encode()).hexdigest()
    body["sha256"] = digest
    path = os.path.join(manifest_dir, f"{ds.name}.json") if (check and manifest_dir) else None
    if path and os.path.exists(path):
        stored = json.load(open(path))
        for k, v in splits.items():
            if k not in stored["splits"] or stored["splits"][k]["ids_sha256"] != v["ids_sha256"]:
                raise RuntimeError(f"split '{k}' of {ds.name} does not match the stored manifest {path}")
    elif path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(body, open(path, "w"))
    ds.manifest = {k: v for k, v in body.items() if k != "splits"}
    ds.manifest["splits"] = {k: {kk: vv for kk, vv in v.items() if kk != "ids"} for k, v in splits.items()}
    ds.manifest["manifest_path"] = path
    return ds


# ---- synthetic (tests) -------------------------------------------------------------------------

def synthetic(device, input_type="static", n_features=20, n_classes=4, timesteps=8, n_train=600, n_val=200,
              n_test=200, seed=0, root=None, manifest=False, **_):
    """Class-structured random data. Static: Gaussian clusters, non-negative. Temporal:
    class-specific spike-rate patterns whose informative channels switch halfway through the
    sequence, so time order matters."""
    g = torch.Generator().manual_seed(seed)
    n = n_train + n_val + n_test
    y = torch.randint(n_classes, (n,), generator=g)
    if input_type == "static":
        centers = torch.rand(n_classes, n_features, generator=g) * 2
        X = (centers[y] + 1.0 * torch.randn(n, n_features, generator=g)).clamp_min(0)
    else:
        early = torch.rand(n_classes, n_features, generator=g) * 0.6
        late = torch.rand(n_classes, n_features, generator=g) * 0.6
        rate = torch.cat([early[y][:, None].expand(n, timesteps // 2, n_features),
                          late[y][:, None].expand(n, timesteps - timesteps // 2, n_features)], 1)
        X = (torch.rand(n, timesteps, n_features, generator=g) < rate).to(torch.uint8)
    ids = torch.arange(n)
    cuts = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}
    sp = {k: Split(k, X[v].to(device), y[v], v, device) for k, v in cuts.items()}
    manifest = False
    ds = Dataset(f"synthetic_{input_type}", "synthetic", input_type, n_features, n_classes, timesteps,
                 [f"class_{i}" for i in range(n_classes)], sp, {"source": "synthetic", "seed": seed})
    return finish(ds, None, False)


ADAPTERS = {"fashion_mnist": "vision.adapter:fashion_mnist", "ag_news": "text.adapter:ag_news",
            "shd": "audio.adapter:shd", "synthetic": "core.data:synthetic"}


def get_adapter(name):
    mod, fn = ADAPTERS.get(name, name).split(":")
    return getattr(importlib.import_module(mod), fn)


def load(cfg, device):
    """cfg: the "dataset" block of an experiment config. `root` is resolved against the repo."""
    cfg = dict(cfg)
    if "root" in cfg:
        cfg["root"] = resolve(cfg["root"])
    return get_adapter(cfg.pop("name"))(device, **cfg)
