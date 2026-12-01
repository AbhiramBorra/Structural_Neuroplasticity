"""Weight-sharing supernetwork: equivalence, extraction, state isolation, BPTT, sandwich
training bookkeeping, search / selection logic, no test-split leakage, end-to-end protocol.
Synthetic data on CPU (about a minute)."""
import copy, json, math, os

import pytest
import torch
import torch.nn.functional as F

from core import data as D
from core import search as SR
from core import supernet_protocol as SP
from core.model import SNN
from core.supernet import SandwichSampler, SuperSNN, active_params, candidate_grid, train_supernet

from conftest import ROOT

torch.set_num_threads(4)


def _sup(T=6, F_in=12, H=(32, 24), seed=0):
    torch.manual_seed(seed)
    s = SuperSNN(F_in, 3, H, 0.9, T)
    with torch.no_grad():
        s.fc1.weight.mul_(3)
    return s


def _inputs(T=6, F_in=12, B=40):
    g = torch.Generator().manual_seed(1)
    return {"static": torch.rand(B, F_in, generator=g),
            "temporal": (torch.rand(B, T, F_in, generator=g) < 0.4).float()}


@pytest.mark.parametrize("kind", ["static", "temporal"])
def test_largest_subnet_equals_standalone_snn(kind):
    torch.manual_seed(0)
    net = SNN(n_in=12, n_out=3, T=6, n_h1=32, n_h2=24)
    with torch.no_grad():
        net.fc1.weight.mul_(3)
    sup = SuperSNN.from_snn(net)
    x = _inputs()[kind]
    a, a1, a2 = net(x, return_spikes=True)
    b, b1, b2 = sup(x, return_spikes=True)
    assert torch.equal(a, b) and torch.equal(a1, b1) and torch.equal(a2, b2)
    assert a1.sum() > 0


@pytest.mark.parametrize("kind", ["static", "temporal"])
@pytest.mark.parametrize("w", [(8, 8), (16, 24), (32, 4), (1, 1), (32, 24)])
def test_extracted_subnet_matches_supernet(kind, w):
    sup = _sup()
    x = _inputs()[kind]
    sub = sup.extract(w)
    assert (sub.n_h1, sub.n_h2) == w and sum(p.numel() for n, p in sub.named_parameters() if n.startswith("fc")) \
        == active_params(12, *w, 3)
    a, a1, a2 = sup(x, w, return_spikes=True)
    b, b1, b2 = sub(x, return_spikes=True)
    assert torch.equal(a, b) and torch.equal(a1, b1) and torch.equal(a2, b2)
    assert a1.shape == (40, w[0]) and a2.shape == (40, w[1])


def test_subnet_uses_only_its_weight_slices():
    sup = _sup()
    x = _inputs()["static"]
    ref = sup(x, (8, 8)).detach().clone()
    with torch.no_grad():
        sup.fc1.weight[8:] = 99.0; sup.fc2.weight[8:] = 99.0; sup.fc2.weight[:, 8:] = 99.0
        sup.fc3.weight[:, 8:] = 99.0; sup.fc1.bias[8:] = 99.0; sup.fc2.bias[8:] = 99.0
    assert torch.equal(sup(x, (8, 8)), ref)
    with pytest.raises(ValueError):
        sup(x, (33, 8))


def test_membrane_state_independent_across_subnets_and_samples():
    sup = _sup()
    for x in _inputs().values():
        alone = sup(x, (8, 16)).detach().clone()
        sup(x, (32, 24)); sup(x[:3], (16, 8))                  # other subnets run in between
        assert torch.equal(sup(x, (8, 16)), alone)
        singles = torch.cat([sup(x[i:i + 1], (8, 16)) for i in range(len(x))])
        assert torch.allclose(singles, alone, atol=1e-5)


def test_bptt_reaches_early_timesteps_and_only_the_slice():
    sup = _sup(T=8)
    x = (torch.rand(16, 8, 12, generator=torch.Generator().manual_seed(2)) < 0.4).float().requires_grad_(True)
    y = torch.randint(3, (16,), generator=torch.Generator().manual_seed(3))
    F.cross_entropy(sup(x, (16, 8)), y).backward()
    assert x.grad[:, 0].abs().sum() > 0, "no gradient through time to the first input frame"
    g1, g2, g3 = sup.fc1.weight.grad, sup.fc2.weight.grad, sup.fc3.weight.grad
    assert g1[:16].abs().sum() > 0 and g1[16:].abs().sum() == 0
    assert g2[:8, :16].abs().sum() > 0 and g2[8:].abs().sum() == 0 and g2[:, 16:].abs().sum() == 0
    assert g3[:, :8].abs().sum() > 0 and g3[:, 8:].abs().sum() == 0
    # the standalone SNN gets the same BPTT gradient for the same subnet
    sub = sup.extract((16, 8))
    x2 = x.detach().clone().requires_grad_(True)
    F.cross_entropy(sub(x2), y).backward()
    assert torch.allclose(x2.grad, x.grad, atol=1e-6)
    assert torch.allclose(sub.fc1.weight.grad, g1[:16], atol=1e-6)


def test_sandwich_sampler():
    s = SandwichSampler([8, 16, 32], [4, 24], n_random=3, seed=0)
    draws = [s() for _ in range(50)]
    assert all(d[0] == (32, 24) and d[1] == (8, 4) and len(d) == 5 for d in draws)
    rnd = {w for d in draws for w in d[2:]}
    assert rnd <= set(candidate_grid([8, 16, 32], [4, 24])) and len(rnd) == 6
    assert [s2() for s2 in [SandwichSampler([8, 16, 32], [4, 24], 3, 7)]] == \
           [s2() for s2 in [SandwichSampler([8, 16, 32], [4, 24], 3, 7)]]


def test_sandwich_step_averages_subnet_gradients():
    """One training step's update direction = mean of the individual subnet gradients."""
    sup = _sup()
    x, y = _inputs()["static"], torch.randint(3, (40,), generator=torch.Generator().manual_seed(4))
    subnets = [(32, 24), (8, 4), (16, 8), (16, 24)]
    grads = []
    for w in subnets:
        sup.zero_grad()
        F.cross_entropy(sup(x, w), y).backward()
        grads.append(sup.fc2.weight.grad.clone())
    sup.zero_grad()
    for w in subnets:
        (F.cross_entropy(sup(x, w), y) / len(subnets)).backward()
    assert torch.allclose(sup.fc2.weight.grad, torch.stack(grads).mean(0), atol=1e-6)


def test_train_supernet_counts_passes():
    ds = D.synthetic("cpu", input_type="temporal", n_features=12, timesteps=6, n_train=200, n_val=60, n_test=60)
    sup = SuperSNN(12, 4, (16, 16), 0.9, 6)
    cfg = {"epochs": 2, "batch_size": 50, "lr": 3e-3, "lr_schedule": "cosine", "widths1": [4, 8, 16],
           "widths2": [4, 16], "n_random": 2}
    res = train_supernet(sup, ds.splits["train"], ds.splits["val"], cfg, seed=0, log=lambda *a: None)
    steps = 2 * math.ceil(200 / 50)
    assert res["optimizer_steps"] == steps
    assert res["subnet_forward_passes"] == res["subnet_backward_passes"] == steps * 4
    assert sum(res["passes_per_subnet"].values()) == steps * 4
    assert res["passes_per_subnet"]["16x16"] >= steps and res["passes_per_subnet"]["4x4"] >= steps
    assert len(res["history"]) == 2 and set(res["history"][0]["val"]) == {"16x16", "4x4"}


def _rows():
    mk = lambda w, acc, syn: {"widths": list(w), "acc": acc, "synops_per_sample": syn,
                              "active_params": active_params(10, *w, 2), "active_neurons": sum(w),
                              "latency_ms_batch1": 1.0, "throughput_ms_per_sample": 0.01}
    return [mk((8, 8), 0.80, 100), mk((8, 16), 0.86, 150), mk((16, 8), 0.86, 140), mk((16, 16), 0.88, 300),
            mk((32, 32), 0.90, 900), mk((32, 8), 0.84, 500)]


def test_select_lowest_cost_meeting_target_and_budget():
    rows = _rows()
    c, rec = SR.select(rows, {"max_drop_pts_from_largest": 4.0}, {}, "synops_per_sample")
    assert c["widths"] == [16, 8] and abs(rec["acc_threshold"] - 0.86) < 1e-12           # cheaper of the two at 0.86
    c, _ = SR.select(rows, {"val_acc": 0.87}, {}, "synops_per_sample")
    assert c["widths"] == [16, 16]
    c, _ = SR.select(rows, {"val_acc": 0.87, "max_drop_pts_from_largest": 1.0}, {}, "synops_per_sample")
    assert c["widths"] == [32, 32]                                                         # stricter threshold wins
    c, rec = SR.select(rows, {"val_acc": 0.89}, {"synops_per_sample": 500}, "synops_per_sample")
    assert c is None and rec["n_feasible"] == 0 and rec["selected_widths"] is None
    c, _ = SR.select(rows, {"val_acc": 0.80}, {}, "active_params")
    assert c["widths"] == [8, 8]
    front = [r["widths"] for r in SR.pareto(rows)]
    assert front == [[8, 8], [16, 8], [16, 16], [32, 32]]
    with pytest.raises(ValueError):
        SR.select(rows, {"val_acc": 0.8}, {"watts": 3}, "synops_per_sample")


def test_rank_correlation():
    r = SR.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40])
    assert r["spearman"] == pytest.approx(1) and r["kendall_tau_b"] == pytest.approx(1)
    r = SR.rank_correlation([1, 2, 3, 4], [4, 3, 2, 1])
    assert r["spearman"] == pytest.approx(-1) and r["kendall_tau_b"] == pytest.approx(-1)
    r = SR.rank_correlation([1, 2, 3], [1, 3, 2])
    assert r["kendall_tau_b"] == pytest.approx(1 / 3)


def test_search_refuses_test_split():
    ds = D.synthetic("cpu", n_train=60, n_val=30, n_test=30)
    sup = SuperSNN(20, 4, (8, 8), 0.9, 8)
    with pytest.raises(AssertionError):
        SR.search(sup, ds.splits["test"], [(8, 8)], log=lambda *a: None)


def test_export_writes_verified_checkpoint(tmp_path):
    ds = D.synthetic("cpu", input_type="temporal", n_features=12, timesteps=6, n_train=60, n_val=60, n_test=30)
    sup = _sup()
    sub, arch = SR.export(sup, (16, 8), str(tmp_path / "sub.pt"), ds.splits["val"])
    assert arch["verification"]["logits_equal"] and arch["verification"]["spikes_equal"]
    re = SNN(n_in=12, n_out=3, T=6, n_h1=16, n_h2=8)
    re.load_state_dict(torch.load(tmp_path / "sub.pt"))
    x = ds.splits["val"][:20]
    assert torch.equal(re(x), sup(x, (16, 8)))
    assert json.load(open(tmp_path / "sub.json"))["hidden"] == [16, 8]


@pytest.mark.parametrize("input_type", ["static", "temporal"])
def test_supernet_protocol_end_to_end(tmp_path, input_type):
    cfg = json.load(open(os.path.join(ROOT, "tests", "configs", "smoke_supernet.json")))
    cfg["output_root"] = str(tmp_path)
    cfg["dataset"]["input_type"] = input_type
    r = SP.main(None, "all", device="cpu", cfg_override=cfg, log=lambda *a: None)
    assert SP.validate(r) == []
    assert r["status"]["phases_completed"] == ["train", "search", "benchmark"]
    for s, ps in r["per_seed"].items():
        assert ps["train"]["subnet_forward_passes"] == ps["train"]["optimizer_steps"] * 4
        assert len(ps["search"]["candidates"]) == 9 and ps["search"]["split"] == "val"
        sel = ps["search"]["selection"]["selected_widths"]
        if sel:
            assert ps["search"]["export"]["verification"]["logits_equal"]
            assert f"{sel[0]}x{sel[1]}" in ps["benchmark"]["independent"]
        b = ps["benchmark"]
        assert len(b["independent"]) >= 3 and b["ranking"]["n"] == len(b["independent"])
        assert b["cost"]["estimated_independent_full_grid_seconds"] is not None
    saved = json.load(open(os.path.join(tmp_path, "smoke_supernet", "results.json")))
    assert SP.validate(saved) == [] and saved["aggregate"]["benchmark"]["ranking"]["kendall_tau_b"]["n"] == 2


# ---- v2 additions: test-split guard, preregistration hash, ranking subsets, timing phase ----------------

def _smoke_cfg(tmp_path):
    cfg = json.load(open(os.path.join(ROOT, "tests", "configs", "smoke_supernet.json")))
    cfg.update({"output_root": str(tmp_path), "seeds": [0]})
    cfg["dataset"].update({"n_train": 200, "n_val": 80, "n_test": 80})
    cfg["supernet"]["epochs"] = 1
    return cfg


def test_benchmark_refused_before_search(tmp_path):
    cfg = _smoke_cfg(tmp_path)
    SP.main(None, "train", cfg_override=cfg, log=lambda *a: None)
    with pytest.raises(RuntimeError, match="search phase must be complete"):
        SP.main(None, "benchmark", cfg_override=cfg, log=lambda *a: None)


def test_preregistration_subsets_inference_and_timing(tmp_path):
    import hashlib
    pre = tmp_path / "PREREG.md"
    pre.write_bytes(b"fixed rules\n")
    cfg = _smoke_cfg(tmp_path)
    cfg["preregistration"] = str(pre)
    cfg["benchmark"]["ranking_subsets"] = {"two": [[8, 8], [32, 32]], "three": [[8, 8], [16, 16], [32, 32]]}
    cfg["benchmark"]["inference_timing"] = {"n_single": 5, "batch": 40, "repeats": 1, "cpu": True, "cpu_batch": 20}
    cfg["timing"] = {"train_steps": 2, "repeats": 2, "inference": {"n_single": 5, "batch": 40, "repeats": 1, "cpu": True,
                                                                  "cpu_batch": 20}}
    r = SP.main(None, "all", cfg_override=cfg, log=lambda *a: None)
    assert SP.validate(r) == [] and r["status"]["phases_completed"] == ["train", "search", "benchmark", "timing"]
    assert r["experiment"]["preregistration"]["sha256"] == hashlib.sha256(b"fixed rules\n").hexdigest()
    b = r["per_seed"]["0"]["benchmark"]
    assert b["ranking_subsets"]["three"]["architectures"] == ["8x8", "16x16", "32x32"]
    assert b["ranking_subsets"]["three"]["n"] == 3
    assert all("cpu" in v and v["cpu"]["latency_ms_batch1"] > 0 for v in b["inference"].values())
    assert "system_load" in b and "system_load" in r["per_seed"]["0"]["train"]
    t = r["timing"]
    assert t["sandwich_step"]["median_s"] > 0 and len(t["standalone_step"]) == 3
    d = t["derived"]
    assert d["independent_full_grid_n"] == 9 and d["supernet_plus_search_seconds_est"] > 0


def test_device_sync_covers_cuda_mps_and_cpu():
    """Timing must wait for GPU work on Apple MPS as well as CUDA (MPS runs asynchronously too)."""
    from core.training import device_sync
    assert device_sync("cuda") is torch.cuda.synchronize
    assert device_sync("mps") is torch.mps.synchronize
    device_sync("cpu")()  # no-op, must not raise
