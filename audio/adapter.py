"""Audio adapter: Spiking Heidelberg Digits as time-binned spike trains (temporal input)."""
import gzip, os, shutil

import numpy as np
import torch

from core.data import REPO, Dataset, Split, finish, resolve

MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifests")   # versioned with the code


# ---- Spiking Heidelberg Digits (temporal audio) ---------------------------------------------

def _shd_file(root, split):
    h5 = os.path.join(root, "shd", f"shd_{split}.h5")
    if not os.path.exists(h5):
        gz = h5 + ".gz"
        if not os.path.exists(gz):
            raise FileNotFoundError(f"{gz} missing: download shd_{split}.h5.gz from https://zenkelab.org/datasets/ "
                                    f"into {os.path.dirname(gz)} (see AUDIO_HANDOFF.md)")
        with gzip.open(gz, "rb") as fi, open(h5, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return h5


def _bin_spikes(times, units, T, t_max, n_units, binary):
    """List of spike-time / unit arrays -> uint8 [N, T, n_units]; returns dropped-spike count."""
    N = len(times)
    out = np.zeros((N, T, n_units), dtype=np.uint8)
    dropped = 0
    for i in range(N):
        t, u = np.asarray(times[i]), np.asarray(units[i]).astype(np.int64)
        keep = t < t_max
        dropped += int((~keep).sum())
        b = np.floor(t[keep] / t_max * T).astype(np.int64)
        counts = np.bincount(b * n_units + u[keep], minlength=T * n_units).reshape(T, n_units)
        out[i] = (counts > 0) if binary else np.minimum(counts, 255)
    return out, dropped


def shd(device, root=os.path.join(REPO, "data"), timesteps=100, t_max=1.4, binary=True, val_frac=0.15, val_mode="random",
        val_speakers=None, split_seed=1234, storage="auto", manifest=True, **_):
    """Spiking Heidelberg Digits: 700 input channels, 20 classes (digits 0-9 in English and
    German). Spike times in [0, t_max) are binned into `timesteps` frames (binary by default),
    giving temporal input [B, T, 700] in time order. Validation comes from the official train
    file: `val_mode="random"` takes a class-stratified `val_frac` with `split_seed`;
    `val_mode="speaker"` holds out `val_speakers` entirely. Note: most of the official test
    set (speakers 4 and 5) comes from speakers absent from the training file."""
    import h5py
    n_units = 700
    arrays, meta = {}, {}
    for split in ("train", "test"):
        with h5py.File(_shd_file(root, split), "r") as f:
            X, dropped = _bin_spikes(f["spikes/times"][:], f["spikes/units"][:], timesteps, t_max, n_units, binary)
            arrays[split] = (torch.from_numpy(X), torch.from_numpy(f["labels"][:].astype(np.int64)),
                             torch.from_numpy(f["extra/speaker"][:].astype(np.int64)))
            meta[split] = {"dropped_spikes": dropped}
            names = [k.decode() for k in f["extra/keys"][:]]
    Xa, ya, spk = arrays["train"]
    g = torch.Generator().manual_seed(split_seed)
    if val_mode == "random":
        val_idx = []
        for c in range(20):
            idx = (ya == c).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)]
            val_idx.append(idx[:int(round(val_frac * len(idx)))])
        val_idx = torch.cat(val_idx).sort().values
    elif val_mode == "speaker":
        val_idx = torch.isin(spk, torch.tensor(val_speakers)).nonzero().squeeze(1)
    else:
        raise ValueError(val_mode)
    is_val = torch.zeros(len(ya), dtype=torch.bool); is_val[val_idx] = True
    tr_idx = (~is_val).nonzero().squeeze(1)
    Xt, yt, _ = arrays["test"]
    total = (Xa.numel() + Xt.numel())
    on_device = storage == "device" or (storage == "auto" and torch.device(device).type == "cuda"
                                        and total < 2 * 1024 ** 3)
    sdev = device if on_device else "cpu"
    sp = {"train": Split("train", Xa[tr_idx].to(sdev), ya[tr_idx], tr_idx, device),
          "val": Split("val", Xa[val_idx].to(sdev), ya[val_idx], val_idx, device),
          "test": Split("test", Xt.to(sdev), yt, torch.arange(len(yt)), device)}
    tag = f"shd_T{timesteps}_tmax{t_max}_{'bin' if binary else 'count'}_{val_mode}"
    ds = Dataset(tag, "audio", "temporal", n_units, 20, timesteps, names, sp,
                 {"source": "https://zenkelab.org/datasets/ (shd_train.h5.gz, shd_test.h5.gz)",
                  "t_max_s": t_max, "bin_ms": 1000 * t_max / timesteps, "binary": binary,
                  "val_mode": val_mode, "val_frac": val_frac, "val_speakers": val_speakers,
                  "split_seed": split_seed, "storage": str(sdev), **{f"{k}_dropped_spikes": v["dropped_spikes"]
                                                                       for k, v in meta.items()},
                  "train_speakers": sorted(set(spk[tr_idx].tolist())),
                  "val_speakers_present": sorted(set(spk[val_idx].tolist())),
                  "test_speakers": sorted(set(arrays["test"][2].tolist())),
                  "ids": "row index in the official shd_train.h5 (train/val) or shd_test.h5 (test)"})
    return finish(ds, MANIFEST_DIR, manifest)
