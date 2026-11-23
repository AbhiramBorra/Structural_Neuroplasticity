"""Framework tests on synthetic data (CPU, no downloads, about a minute).

- static and temporal forward passes: shapes, time-axis handling, state resets
- frozen-primary invariance during specialist training (static and temporal)
- the full shared protocol (phases 0, 0b, 1) on tiny static and temporal data,
  schema validation, and aggregation of several experiments into one table
"""
import copy, json, os

import numpy as np
import pytest
import torch

from core import data as D
from core import masks as M
from core import profiling as P
from core import protocol
from core import schema as S
from core import specialists as P1
from core import training as TR
from core.model import SNN

from conftest import ROOT

torch.set_num_threads(4)


def tiny(T=6, F=12, seed=0, **kw):
    torch.manual_seed(seed)
    return SNN(n_in=F, n_out=3, T=T, n_h1=16, n_h2=12, **kw)


# ---- model: static / temporal / time axis / resets ---------------------------------------------------

def test_static_and_temporal_shapes():
    m = tiny()
    lg, c1, c2 = m(torch.rand(5, 12), return_spikes=True)
    assert lg.shape == (5, 3) and c1.shape == (5, 16) and c2.shape == (5, 12)
    lg, c1, c2 = m(torch.rand(5, 6, 12), return_spikes=True)
    assert lg.shape == (5, 3) and c1.shape == (5, 16) and c2.shape == (5, 12)
    assert c1.max() <= 6 and c2.max() <= 6                      # at most one spike per timestep
    with pytest.raises(ValueError):
        m(torch.rand(5, 7, 12))                                 # wrong number of timesteps
    with pytest.raises(ValueError):
        m(torch.rand(5, 6, 12, 1))


def test_static_equals_temporal_repeated():
    """A static input is the special case of a temporal input that repeats every frame."""
    m = tiny()
    with torch.no_grad():
        m.fc1.weight.mul_(4)
    x = torch.rand(64, 12)
    a, a1, a2 = m(x, return_spikes=True)
    b, b1, b2 = m(x[:, None].expand(64, 6, 12).contiguous(), return_spikes=True)
    assert torch.allclose(a, b, atol=1e-5)
    assert (a1 != b1).float().mean() < 1e-3 and (a2 != b2).float().mean() < 1e-3
    assert a1.sum() > 0


def _l1_spikes_per_step(m, x):
    steps = []
    h = m.lif1.register_forward_hook(lambda mod, inp, out: steps.append(out[0].detach().clone()))
    with torch.no_grad():
        m(x)
    h.remove()
    return torch.stack(steps, 1)            # (B, T, H1)


def test_time_axis_is_axis_one_and_order_matters():
    m = tiny(T=8)
    with torch.no_grad():
        m.fc1.bias.zero_(); m.fc1.weight.abs_().mul_(10)
    x = torch.zeros(4, 8, 12)
    x[:, 5] = 1.0                                               # input only at timestep 5
    s = _l1_spikes_per_step(m, x)
    assert s[:, :5].sum() == 0, "spikes before the only input frame: time axis mixed up"
    assert s[:, 5].sum() > 0, "no response at the input frame"
    m2 = tiny(T=8, seed=1)
    with torch.no_grad():
        m2.fc1.weight.mul_(3)
    y = (torch.rand(16, 8, 12, generator=torch.Generator().manual_seed(0)) < 0.3).float()
    s2 = _l1_spikes_per_step(m2, y)
    assert 0 < s2.mean() < 0.9, "test needs a non-saturated network"
    assert not torch.allclose(m2(y), m2(y.flip(1))), "reversing time should change the output"


def test_state_resets_between_calls_and_samples():
    m = tiny(T=8)
    with torch.no_grad():
        m.fc1.weight.mul_(4)
    for x in (torch.rand(10, 12), (torch.rand(10, 8, 12) < 0.4).float()):
        a, a1, a2 = m(x, return_spikes=True)
        b, b1, b2 = m(x, return_spikes=True)                   # no state carried over between calls
        assert torch.equal(a, b) and torch.equal(a1, b1)
        singles = [m(x[i:i + 1], return_spikes=True) for i in range(len(x))]   # nor between samples
        assert torch.allclose(a, torch.cat([s[0] for s in singles]), atol=1e-5)
        assert torch.equal(a1, torch.cat([s[1] for s in singles])) and torch.equal(a2, torch.cat([s[2] for s in singles]))
        # a different batch-mate does not change a sample's output
        other = x.clone(); other[1:] = 1 - other[1:]
        assert torch.allclose(m(other)[0], a[0], atol=1e-5)


def test_checkpoint_keys_unchanged():
    keys = set(SNN().state_dict())
    assert keys == set(SNN(n_in=10, n_out=3, T=5, n_h1=7, n_h2=9).state_dict())   # structure independent of sizes
    ckpt = os.path.join(ROOT, "vision", "fmnist_original", "artifacts", "primary_seed0.pt")
    if os.path.exists(ckpt):
        assert keys == set(torch.load(ckpt, map_location="cpu"))           # original checkpoints load as-is


# ---- frozen-primary invariance -------------------------------------------------------------------------

@pytest.mark.parametrize("layers", ["both", "layer2_only"])
@pytest.mark.parametrize("input_type", ["static", "temporal"])
@pytest.mark.parametrize("kind", ["dormant", "new"])
def test_frozen_primary_invariance(input_type, kind, layers):
    """layer2_only: no dormant layer-1 neurons, as in the AG News pilot."""
    ds = D.synthetic("cpu", input_type=input_type, n_features=20, timesteps=8, n_train=300, n_val=100, n_test=100)
    tr, va = ds.splits["train"], ds.splits["val"]
    torch.manual_seed(0)
    base = SNN.from_config(20, 4, (32, 32), 0.9, 8)
    opt = torch.optim.Adam(base.parameters(), 3e-3)
    for x, y, _ in tr.batches(64, shuffle=True, generator=torch.Generator().manual_seed(0)):
        loss = torch.nn.functional.cross_entropy(base(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    r1, r2 = P.firing_rates(base, tr)
    thr = float(torch.quantile(torch.cat([r1, r2]), 0.3)) + 1e-9            # force a 30% "dormant" set
    if layers == "layer2_only":
        r1 = torch.ones_like(r1)
    torch.manual_seed(0)
    net, ref, d1, d2, masks, info = P1.setup(kind, "reinit", base, r1, r2, thr, 0, tr, va[:50])
    assert d2.any() and (d1.any() if layers == "both" else not d1.any())
    before = net(va[:50], dormant_on=False).detach().clone()
    fz = M.Freezer(net, masks)
    n_hard = 60
    m = P.margin(P.run_network(net, tr, dormant_on=False)[0])
    tau = torch.kthvalue(m, n_hard + 1).values.item()
    sampler = TR.hard_easy_sampler((m < tau).nonzero().squeeze(1), (m >= tau).nonzero().squeeze(1), 32, 0)
    out = TR.train_residual(net, fz, tr, tr.y, sampler, 6, d1, d2,
                            check=lambda mm: M.test_primary_exact(mm, ref, va[:50]), check_every=1)
    assert out["primary_stability_checks_passed"] == 6
    assert fz.intact()
    assert torch.equal(net(va[:50], dormant_on=False), before)
    # the specialist did learn something: its weights moved and it now changes the logits
    assert not torch.equal(net(va[:50], dormant_on=True), net(va[:50], dormant_on=False))
    # gradients reach the specialist but not the primary
    net.zero_grad()
    torch.nn.functional.cross_entropy(net(tr[:64]), tr.y[:64]).backward()
    fz.mask_grads()
    assert net.fc3.weight.grad[:, d2].abs().sum() > 0
    assert net.fc1.weight.grad[d1].abs().sum() > 0 if d1.any() else net.fc2.weight.grad[d2].abs().sum() > 0
    assert net.fc1.weight.grad[~d1].abs().sum() == 0 and net.fc3.weight.grad[:, ~d2].abs().sum() == 0
    assert (net.fc2.weight[~d2][:, d1] == 0).all(), "dormant -> active synapses must stay zero"


# ---- protocol end to end, schema, aggregation ---------------------------------------------------------

def _smoke_cfg(name, tmp):
    cfg = json.load(open(os.path.join(ROOT, "tests", "configs", f"smoke_{name}.json")))
    cfg["output_root"] = str(tmp)
    return cfg


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("protocol")
    return {k: protocol.main(None, "all", device="cpu", cfg_override=_smoke_cfg(k, tmp), log=lambda *a: None)
            for k in ("static", "temporal")}, tmp


@pytest.mark.parametrize("kind", ["static", "temporal"])
def test_protocol_end_to_end(smoke_results, kind):
    results, tmp = smoke_results
    r = results[kind]
    assert S.validate(r) == []
    assert r["status"]["phases_completed"] == ["0", "0b", "1"]
    assert r["experiment"]["dataset"]["input_type"] == kind
    for s, ps in r["per_seed"].items():
        assert set(ps["specialists"]) == {"recycled_hard", "recycled_uniform", "new_hard", "new_uniform"}
        budgets = {json.dumps(sp["budget"], sort_keys=True) for sp in ps["specialists"].values()}
        assert len(budgets) == 1, "all specialists of a seed must have the same training budget"
        params = {c: sp["params"]["specialist_trainable"] for c, sp in ps["specialists"].items()}
        assert params["recycled_hard"] == params["new_hard"], "new-neuron control must match parameter count"
        for sp in ps["specialists"].values():
            assert sp["freeze_checks_passed"] == sp["budget"]["epochs"] + 1
            assert len(sp["curves"]) == sp["budget"]["epochs"] + 1
            t = sp["test"]
            assert t["primary"]["n_corrected"] == 0 and t["primary"]["routing_frac"] == 0
            assert t["always_on"]["routing_frac"] == 1.0
    saved = json.load(open(os.path.join(tmp, f"smoke_{kind}", "results.json")))
    assert S.validate(saved) == []
    for p in ("firing_rate_hist.png", "comparisons.png", "learning_curves.png"):
        assert os.path.exists(os.path.join(tmp, f"smoke_{kind}", "plots", p))


def test_schema_aggregates_experiments(smoke_results):
    results, _ = smoke_results
    a, b = results["static"], copy.deepcopy(results["temporal"])
    rows, table = S.cross_modal([a, b])
    assert [r["input_type"] for r in rows] == ["static", "temporal"]
    assert "C2_recycled_vs_new" in rows[0]["comparisons"]
    broken = copy.deepcopy(a)
    del broken["per_seed"]["0"]["specialists"]["recycled_hard"]["test"]["gated"]["n_damaged"]
    with pytest.raises(ValueError):
        S.cross_modal([broken])


def test_stop_condition_and_override(tmp_path):
    cfg = _smoke_cfg("static", tmp_path)
    cfg["enforce_stop_conditions"] = True
    cfg["kill_test"] = {"min_dormant_frac": 0.99, "min_oracle_gain_pts": 0.0}
    cfg["seeds"] = [0]
    r = protocol.main(None, "all", device="cpu", cfg_override=cfg, log=lambda *a: None)
    assert r["status"]["stopped"]["condition"] == "kill_test_failed"
    assert r["status"]["phases_completed"] == ["0"] and "specialists" not in r["per_seed"]["0"]
    with pytest.raises(SystemExit):
        protocol.main(None, "0b", device="cpu", cfg_override=cfg, log=lambda *a: None)
    r = protocol.main(None, "0b", device="cpu", cfg_override=cfg, force=True, log=lambda *a: None)
    assert "verify" in r["per_seed"]["0"] and r["status"]["overrides"]


def test_paired_statistics():
    c = S.paired([0.80, 0.81, 0.82, 0.83, 0.84], [0.79, 0.80, 0.81, 0.82, 0.83])
    assert c["n"] == 5 and abs(c["mean"] - 1.0) < 1e-9 and c["n_positive"] == 5
    assert abs(c["sign_flip_p"] - 2 / 32) < 1e-12                  # smallest attainable with 5 seeds
    assert S.classify(c, 0.25) in ("supported", "inconclusive")
    z = S.paired([0.8] * 5, [0.8] * 5)
    assert z["mean"] == 0 and S.classify(z, 0.25) == "equivalent"
    neg = S.paired([0.70, 0.71, 0.69, 0.70, 0.705], [0.80, 0.81, 0.79, 0.80, 0.80])
    assert S.classify(neg, 0.25) == "contradicted"
    mixed = S.paired([0.80, 0.78, 0.82, 0.79, 0.81], [0.79, 0.80, 0.80, 0.80, 0.80])
    assert S.classify(mixed, 0.25) == "inconclusive"
