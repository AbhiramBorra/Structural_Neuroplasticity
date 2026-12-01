"""Dataset adapters (shapes, labels, splits, manifests) and tiny end-to-end runs of the shared
protocol on all three real modalities, aggregated into one table.

Each test is skipped if its data is not prepared:
  Fashion-MNIST  data/FashionMNIST (downloaded automatically by torchvision)
  AG News        data/ag_news/emb_*.pt (python -c "from text.adapter import ag_news; ag_news('cuda')")
  SHD            data/shd/shd_{train,test}.h5.gz from https://zenkelab.org/datasets/
"""
import glob, json, os

import numpy as np
import pytest
import torch

from audio.adapter import shd
from core import protocol
from core import schema as S
from text.adapter import ag_news
from vision.adapter import fashion_mnist

from conftest import ROOT

DATA = os.path.join(ROOT, "data")
HAS_FMNIST = os.path.isdir(os.path.join(DATA, "FashionMNIST"))
HAS_AGNEWS = bool(glob.glob(os.path.join(DATA, "ag_news", "emb_*.pt")))
HAS_SHD = all(os.path.exists(os.path.join(DATA, "shd", f"shd_{s}.h5")) or
              os.path.exists(os.path.join(DATA, "shd", f"shd_{s}.h5.gz")) for s in ("train", "test"))
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

pytestmark = pytest.mark.data


def _common_checks(ds):
    sp = ds.splits
    for k in ("train", "val", "test"):
        assert k in sp
        s = sp[k]
        x = s[:7]
        assert x.dtype == torch.float32 and x.device.type == torch.device(DEV).type
        assert tuple(x.shape[1:]) == ds.input_shape
        assert s.y.min() >= 0 and s.y.max() < ds.n_classes
        xb, yb, idx = next(s.batches(5, shuffle=True, generator=torch.Generator().manual_seed(0)))
        assert tuple(xb.shape) == (5, *ds.input_shape) and torch.equal(xb, s[idx]) and torch.equal(yb, s.y[idx.to(s.y.device)])
    # validation never overlaps training (same source file), test is a different source file
    assert not set(sp["train"].ids.tolist()) & set(sp["val"].ids.tolist())
    assert len(ds.class_names) == ds.n_classes
    m = ds.manifest
    assert m["sha256"] and os.path.exists(m["manifest_path"])
    stored = json.load(open(m["manifest_path"]))
    for k, v in stored["splits"].items():
        assert v["n"] == len(sp[k]) and v["ids"] == sp[k].ids.tolist()
        assert v["class_counts"] == torch.bincount(sp[k].y.cpu(), minlength=ds.n_classes).tolist()


@pytest.mark.skipif(not HAS_FMNIST, reason="Fashion-MNIST not downloaded")
def test_fashion_mnist_adapter():
    ds = fashion_mnist(DEV, root=DATA)
    _common_checks(ds)
    assert (ds.modality, ds.input_type, ds.n_features, ds.n_classes, ds.timesteps) == ("image", "static", 784, 10, 25)
    assert {k: len(v) for k, v in ds.splits.items()} == {"train": 50000, "pool": 7000, "val": 3000, "test": 10000}
    x = ds.splits["train"][:1000]
    assert x.min() >= 0 and x.max() <= 1
    assert fashion_mnist(DEV, root=DATA).manifest["sha256"] == ds.manifest["sha256"]      # reproducible


@pytest.mark.skipif(not HAS_AGNEWS, reason="AG News embeddings not prepared")
def test_ag_news_adapter():
    ds = ag_news(DEV, root=DATA)
    _common_checks(ds)
    assert (ds.modality, ds.input_type, ds.n_features, ds.n_classes, ds.timesteps) == ("text", "static", 384, 4, 25)
    assert {k: len(v) for k, v in ds.splits.items()} == {"train": 110000, "val": 10000, "test": 7600}
    assert ds.class_names == ["World", "Sports", "Business", "Sci/Tech"]
    assert torch.bincount(ds.splits["test"].y.cpu()).tolist() == [1900] * 4          # official test set
    tr = ds.splits["train"].X
    const = torch.tensor(ds.manifest["provenance"]["constant_features_zeroed"], dtype=torch.long)
    assert const.tolist() == [127, 223, 319]                                          # dead MiniLM dimensions
    live = torch.ones(384, dtype=torch.bool); live[const] = False
    assert tr.mean(0).abs().max() < 1e-3 and (tr.std(0)[live.to(tr.device)] - 1).abs().max() < 1e-2   # train stats
    assert (tr[:, const.to(tr.device)] == 0).all()
    assert ag_news(DEV, root=DATA).manifest["sha256"] == ds.manifest["sha256"]


@pytest.mark.skipif(not HAS_SHD, reason="SHD files not downloaded")
def test_shd_adapter():
    import h5py
    ds = shd(DEV, root=DATA)
    _common_checks(ds)
    assert (ds.modality, ds.input_type, ds.n_features, ds.n_classes, ds.timesteps) == ("audio", "temporal", 700, 20, 100)
    n = {k: len(v) for k, v in ds.splits.items()}
    assert n["train"] + n["val"] == 8156 and n["test"] == 2264 and abs(n["val"] - 0.15 * 8156) < 25
    assert ds.class_names[:3] == ["zero", "one", "two"] and ds.class_names[11] == "eins"
    x = ds.splits["test"][:50]
    assert set(torch.unique(x).tolist()) <= {0.0, 1.0}                                 # binary spike frames
    # time order and channel mapping against the raw file: first spike of test sample 3
    with h5py.File(os.path.join(DATA, "shd", "shd_test.h5"), "r") as f:
        t, u, lab = f["spikes/times"][3], f["spikes/units"][3], int(f["labels"][3])
        tb = np.floor(t / 1.4 * 100).astype(int)
        raw = np.zeros((100, 700), dtype=bool); raw[tb, u] = True
    assert torch.equal(ds.splits["test"][3:4][0].cpu().bool(), torch.from_numpy(raw))
    assert int(ds.splits["test"].y[3]) == lab
    first = int(np.floor(t.min() / 1.4 * 100))
    assert x[3, :first].sum() == 0 and x[3, first].sum() > 0
    assert ds.manifest["provenance" if "provenance" in ds.manifest else "test_speakers"] is not None
    assert shd(DEV, root=DATA).manifest["sha256"] == ds.manifest["sha256"]


# ---- tiny end-to-end runs on the real data, then one cross-modality table --------------------------------

TINY = {"seeds": [0, 1], "enforce_stop_conditions": False,
        "primary": {"epochs": 1}, "specialist": {"epochs": 1, "curve_subset": 300, "probe_subset": 300,
                                                 "random_routing_draws": 2},
        "kill_test": {"min_dormant_frac": 0.0, "min_oracle_gain_pts": 0.0}, "stop": {"min_seeds_with_safe_set": 1},
        "dormancy": {"max_val_drop_pts": 100.0}}


def _tiny(config, tmp, subsample):
    cfg = json.load(open(os.path.join(ROOT, config)))
    cfg = protocol._merge(cfg, TINY)
    cfg["experiment"] += "_tiny"
    cfg["output_root"] = str(tmp)
    cfg["dataset"]["subsample"] = subsample
    return protocol.main(None, "all", device=DEV, cfg_override=cfg, log=lambda *a: None)


@pytest.mark.skipif(not (HAS_FMNIST and HAS_AGNEWS and HAS_SHD), reason="needs all three datasets")
def test_tiny_runs_all_modalities_aggregate(tmp_path):
    runs = [_tiny("vision/configs/fmnist_v2.json", tmp_path, {"train": 3000, "val": 1000, "test": 1000}),
            _tiny("text/configs/agnews_minilm.json", tmp_path, {"train": 3000, "val": 1000, "test": 1000}),
            _tiny("audio/configs/shd_T100.json", tmp_path, {"train": 1500, "val": 500, "test": 500})]
    for r in runs:
        assert S.validate(r) == [], r["experiment"]["name"]
        assert r["status"]["phases_completed"] == ["0", "0b", "1"]
        assert any("specialists" in ps for ps in r["per_seed"].values())
    rows, table = S.cross_modal(runs)
    assert [w["modality"] for w in rows] == ["image", "text", "audio"]
    assert [w["input_type"] for w in rows] == ["static", "static", "temporal"]
    open(os.path.join(tmp_path, "cross_modal.md"), "w", encoding="utf-8").write(table)
    print(table)


# ---- tiny supernetwork runs on the text and audio configs (modality independence) ------------------------

@pytest.mark.skipif(not (HAS_AGNEWS and HAS_SHD), reason="needs AG News embeddings and SHD")
@pytest.mark.parametrize("config,sub", [("text/configs/agnews_supernet.json", {"train": 2000, "val": 600, "test": 600}),
                                        ("audio/configs/shd_supernet.json", {"train": 800, "val": 300, "test": 300})])
def test_tiny_supernet_runs(tmp_path, config, sub):
    from core import supernet_protocol as SP
    cfg = json.load(open(os.path.join(ROOT, config)))
    cfg.update({"experiment": cfg["experiment"] + "_tiny", "output_root": str(tmp_path), "seeds": [0]})
    cfg["dataset"]["subsample"] = sub
    cfg["supernet"].update({"epochs": 1, "widths1": [128, 800], "widths2": [128, 800]})
    cfg["benchmark"] = {"inherited": [[128, 128], "selected"], "independent": [[128, 128], [800, 800]],
                        "reference_checkpoints": {}}
    cfg["timing"] = None                                   # the timing phase is covered in test_supernet.py
    r = SP.main(None, "all", device=DEV, cfg_override=cfg, log=lambda *a: None)
    assert SP.validate(r) == [] and r["status"]["phases_completed"] == ["train", "search", "benchmark"]
    ps = r["per_seed"]["0"]
    assert len(ps["search"]["candidates"]) == 4
    if ps["search"]["selection"]["selected_widths"]:
        assert ps["search"]["export"]["verification"]["logits_equal"]
