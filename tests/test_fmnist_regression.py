"""Fashion-MNIST regression: the refactor must not change any existing behaviour or result.

1. Bit-identical outputs, original code vs. refactored code (tests/regression_probe.py run in
   two subprocesses on CPU): data splits, checkpoint loading, logits, hidden spike counts,
   per-sample spike counts, firing rates, dormant masks, weight masks, ablations, the
   setup of every specialist variant, three specialist training steps, metrics and costs.
2. The new Fashion-MNIST adapter returns exactly the original split tensors.
3. results.json and every plot are unchanged relative to the original commit.
4. Recomputing stored numbers from the checkpoints with the refactored code (GPU, the
   device that produced them) gives exactly the values in results.json.

Needs: git history containing LEGACY_COMMIT, artifacts/*.pt, data/FashionMNIST.
"""
import io, json, math, os, subprocess, sys, tempfile, zipfile

import pytest
import torch

from conftest import LEGACY_COMMIT, ROOT, git_blob, have_git_commit

ORIG = os.path.join(ROOT, "vision", "fmnist_original")      # the original study's folder now
ART = os.path.join(ORIG, "artifacts")

pytestmark = [pytest.mark.regression,
              pytest.mark.skipif(not have_git_commit(), reason=f"git commit {LEGACY_COMMIT} not available"),
              pytest.mark.skipif(not os.path.exists(os.path.join(ART, "primary_seed0.pt")),
                                 reason="Fashion-MNIST checkpoints (artifacts/) not available")]

LEGACY_CODE = ("model.py", "masks.py", "profiling.py", "train.py", "phase1.py")


def _equal(a, b, path="out"):
    """Recursive exact comparison; returns a list of mismatching paths."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        ok = isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype \
            and a.shape == b.shape and torch.equal(a, b)
        return [] if ok else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys {sorted(set(a) ^ set(b))}"]
        return [m for k in a for m in _equal(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f"{path}: length"]
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in _equal(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


@pytest.fixture(scope="module")
def probes(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("regression")
    legacy = tmp / "legacy_code"
    legacy.mkdir()
    archive = subprocess.check_output(["git", "archive", "--format=zip", LEGACY_COMMIT, *LEGACY_CODE], cwd=ROOT)
    zipfile.ZipFile(io.BytesIO(archive)).extractall(legacy)
    outs = {}
    for name, code, layout in (("legacy", str(legacy), "flat"), ("refactored", ROOT, "package")):
        out = tmp / f"{name}.pt"
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "regression_probe.py"), "--code-dir", code,
                        "--layout", layout, "--artifacts", ART, "--data", os.path.join(ROOT, "data"),
                        "--out", str(out)], check=True, cwd=str(tmp))
        outs[name] = torch.load(out, weights_only=False)
    return outs


def test_bit_identical_to_original_code(probes):
    a, b = probes["legacy"], probes["refactored"]
    a.pop("code_dir"); b.pop("code_dir")
    mism = _equal(a, b)
    assert not mism, f"{len(mism)} mismatches, first: {mism[:10]}"
    # the comparator does detect differences (two different seeds must not compare equal)
    assert len(_equal(a["seed0"], a["seed1"])) > 10
    # the probe really exercised the code paths it claims to
    s = b["seed0"]
    assert s["setup_dormant_reinit"]["train"]["primary_stability_checks_passed"] == 3
    assert s["dormant"][0].sum() > 0 and s["run_network_on=False"]["logits"].shape == (4000, 10)


def test_fmnist_adapter_matches_original_split():
    from vision.adapter import fashion_mnist
    from vision.fmnist_original import fmnist_data as TR
    old = TR.load_data("cpu", root=os.path.join(ROOT, "data"))
    ds = fashion_mnist("cpu", root=os.path.join(ROOT, "data"))
    sp = ds.splits
    assert torch.equal(sp["train"].X, old["Xtr"]) and torch.equal(sp["train"].y, old["ytr"])
    assert torch.equal(torch.cat([sp["pool"].X, sp["val"].X]), old["Xho"])
    assert torch.equal(torch.cat([sp["pool"].y, sp["val"].y]), old["yho"])
    Xsp, ysp, Xval, yval = TR.split_heldout(old)
    assert torch.equal(sp["val"].X, Xval) and torch.equal(sp["pool"].X, Xsp)
    assert torch.equal(sp["test"].X, old["Xte"]) and torch.equal(sp["test"].y, old["yte"])
    # Split indexing returns the same tensors the original code indexed
    idx = torch.tensor([5, 0, 49999])
    assert torch.equal(sp["train"][idx], old["Xtr"][idx]) and torch.equal(sp["train"][10:20], old["Xtr"][10:20])
    assert ds.input_type == "static" and ds.input_shape == (784,) and ds.n_classes == 10 and ds.timesteps == 25


def test_results_and_plots_unchanged():
    """The original study's files moved to vision/fmnist_original/; their contents must equal
    the blobs at their old paths in the original commit."""
    assert json.loads(git_blob("results.json")) == json.load(open(os.path.join(ORIG, "results.json")))
    pngs = [p for p in subprocess.check_output(["git", "ls-tree", "--name-only", LEGACY_COMMIT, "plots/"], cwd=ROOT,
                                               text=True).split() if p.endswith(".png")]
    assert len(pngs) == 7
    for p in pngs:
        with open(os.path.join(ORIG, p), "rb") as f:
            assert f.read() == git_blob(p), f"{p} changed"
    for p in ("artifacts/primary_seed0.pt", "artifacts/rates_seed1.pt", "artifacts/margins_seed2.pt"):
        with open(os.path.join(ORIG, p), "rb") as f:
            assert f.read() == git_blob(p), f"{p} changed"
    report = open(os.path.join(ORIG, "REPORT.md"), "rb").read().replace(b"\r\n", b"\n")
    assert report == git_blob("REPORT.md").replace(b"\r\n", b"\n"), "REPORT.md changed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="stored numbers were produced on CUDA")
def test_stored_numbers_reproduced():
    """Recompute stored, deterministic numbers with the refactored code on the GPU."""
    from core import masks as M, profiling as P
    from core.model import SNN
    from vision.fmnist_original import fmnist_data as TR
    res = json.load(open(os.path.join(ORIG, "results.json")))
    dev = torch.device("cuda")
    data = TR.load_data(dev, root=os.path.join(ROOT, "data"))
    Xsp, ysp, Xval, yval = TR.split_heldout(data)
    for s in ("0", "1", "2"):
        base = SNN(T=25).to(dev)
        base.load_state_dict(torch.load(os.path.join(ART, f"primary_seed{s}.pt"), map_location=dev))
        p0 = res["phase0"]["per_seed"][s]
        logits, *_ = P.run_network(base, data["Xte"])
        assert (logits.argmax(1) == data["yte"]).float().mean().item() == p0["test"]["accuracy"]
        corr = logits.argmax(1) == data["yte"]
        assert P.summarize(P.margin(logits)[corr]) == p0["test"]["margin_correct"]
        assert TR.accuracy(base, data["Xho"], data["yho"]) == p0["heldout"]["accuracy"]
        rates = torch.load(os.path.join(ART, f"rates_seed{s}.pt"))
        r1, r2 = rates["rate1"].to(dev), rates["rate2"].to(dev)
        assert P.dormancy_table(r1) == p0["dormancy"]["layer1"] and P.dormancy_table(r2) == p0["dormancy"]["layer2"]
        v = res["phase0_verify"]["per_seed"][s]
        for thr in ("0", "0.001", "0.01", "0.05"):
            a1, a2 = M.below(r1, float(thr)), M.below(r2, float(thr))
            assert (int(a1.sum()), int(a2.sum())) == (v["dormant_sets"][thr]["train_count_L1"],
                                                      v["dormant_sets"][thr]["train_count_L2"])
        d1, d2 = M.partition(r1, r2, 0.01)
        abl = P.ablate(base, d1, d2, (("val", Xval, yval), ("test", data["Xte"], data["yte"])))
        assert abl == v["ablation"]["0.01"]["both"]
        p1 = res["phase1"]["per_seed"][s]
        assert p1["original_network_acc"] == {"val": TR.accuracy(base, Xval, yval),
                                              "test": TR.accuracy(base, data["Xte"], data["yte"])}
        # pruned-primary accuracy behind every Phase 1 and follow-up comparison
        pruned = TR.accuracy(base, data["Xte"], data["yte"], dormant_on=False)
        assert pruned == p1["configs"]["dormant_reinit_hard"]["methods"]["primary"]["acc"]
        assert pruned == res["followup"]["per_seed"][s]["variants"]["A_train50k_hard"]["methods"]["primary"]["acc"]


def test_original_pipeline_regenerates_identical_plots(tmp_path):
    """The relocated original pipeline (vision/fmnist_original/pipeline.py) redraws every plot
    of the current code from the stored results, byte for byte. (acc_vs_synops_v1_original_spec.png
    came from an earlier version of the plotting code and is only checked for preservation.)"""
    import filecmp
    from vision.fmnist_original import pipeline as PL
    plots = PL.PLOTS
    try:
        PL.PLOTS = str(tmp_path)
        res = json.load(open(PL.RESULTS))
        PL.plot_phase0([0, 1, 2], res["phase0"])
        PL.plot_phase1(res["phase1"], "phase1")
        PL.plot_phase2(res["followup"], "followup")
    finally:
        PL.PLOTS = plots
    made = sorted(os.listdir(tmp_path))
    assert len(made) == 6
    for f in made:
        assert filecmp.cmp(tmp_path / f, os.path.join(ORIG, "plots", f), shallow=False), f"{f} differs"
