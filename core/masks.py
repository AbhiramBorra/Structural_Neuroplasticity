"""Active/dormant partition, exact freezing of the primary, and (re)activating the specialist neurons.

Throughout, "specialist neurons" are flagged by boolean vectors d1 (hidden layer 1) and d2
(hidden layer 2). They are the dormant neurons in the main method, a random subset in the
random-neuron control, and freshly appended neurons in the new-expert control.
"""
import torch
import torch.nn as nn

from core.model import SNN


def below(rate, thr):
    """Neurons with firing rate below thr (thr == 0 means exactly silent)."""
    return rate <= 0 if thr == 0 else rate < thr


def partition(rate1, rate2, thr=0.01):
    return below(rate1, thr), below(rate2, thr)


def build_masks(model, d1, d2, blocked1=None):
    """Boolean masks, True = trainable. Linear weights are [to, from].

    Trainable: every weight INTO a specialist neuron (incl. its bias), and weights FROM
    layer-2 specialist neurons to the output. Specialist->specialist (fc2[d2, d1]) is covered
    by "into a specialist neuron". Specialist->active (fc2[~d2, d1]) is frozen (at zero, see
    sever()). The output bias belongs to the primary.
    blocked1: optional layer-1 neurons whose synapses onto specialist neurons stay frozen
    (used by the new-expert control to keep its parameter count matched).
    """
    m = {
        "fc1.weight": d1[:, None].expand_as(model.fc1.weight).clone(),
        "fc1.bias": d1.clone(),
        "fc2.weight": d2[:, None].expand_as(model.fc2.weight).clone(),
        "fc2.bias": d2.clone(),
        "fc3.weight": d2[None, :].expand_as(model.fc3.weight).clone(),
        "fc3.bias": torch.zeros_like(model.fc3.bias, dtype=torch.bool),
    }
    if blocked1 is not None:
        m["fc2.weight"][:, blocked1] = False
    return m


@torch.no_grad()
def sever(model, d1, d2):
    """Zero all specialist -> active weights (they stay zero: they are frozen by the masks)."""
    model.fc2.weight[(~d2)[:, None] & d1[None, :]] = 0.0


@torch.no_grad()
def revive(model, d1, d2, mode="reinit"):
    """Prepare the specialist neurons for training.

    reinit    : Kaiming re-init of all weights into specialist neurons, biases 0, and zero
                their weights to the output. Specialist(L1)->specialist(L2) weights count as
                *incoming* weights of the L2 neurons and get Kaiming init; the specialist's
                logit contribution is still exactly zero at init because fc3[:, d2] = 0.
    untouched : keep every trained weight of the specialist neurons as it is.
    threshold : keep incoming weights, zero the weights to the output (thresholds are then
                lowered by train.ensure_firing until the neurons fire).
    Specialist->active weights are zero in every mode (sever).
    """
    if mode == "reinit":
        for fc, d in ((model.fc1, d1), (model.fc2, d2)):
            fresh = torch.empty_like(fc.weight)
            nn.init.kaiming_normal_(fresh, nonlinearity="relu")
            fc.weight[d] = fresh[d]
            fc.bias[d] = 0.0
    if mode in ("reinit", "threshold"):
        model.fc3.weight[:, d2] = 0.0
    sever(model, d1, d2)


@torch.no_grad()
def widen(base, n_new1, n_new2):
    """New-expert control: append n_new1 / n_new2 brand-new neurons to the hidden layers of
    the untouched trained network. Returns the wide model and the flags of the new neurons.
    New weights start at zero; revive(..., 'reinit') initialises them."""
    H1, H2 = base.n_h1, base.n_h2
    wide = SNN(n_in=base.n_in, n_out=base.n_out, beta=base.beta, T=base.T,
               n_h1=H1 + n_new1, n_h2=H2 + n_new2).to(base.fc1.weight.device)
    for p in wide.parameters():
        p.zero_()
    wide.fc1.weight[:H1] = base.fc1.weight; wide.fc1.bias[:H1] = base.fc1.bias
    wide.fc2.weight[:H2, :H1] = base.fc2.weight; wide.fc2.bias[:H2] = base.fc2.bias
    wide.fc3.weight[:, :H2] = base.fc3.weight; wide.fc3.bias.copy_(base.fc3.bias)
    dev = base.fc1.weight.device
    d1 = torch.zeros(H1 + n_new1, dtype=torch.bool, device=dev); d1[H1:] = True
    d2 = torch.zeros(H2 + n_new2, dtype=torch.bool, device=dev); d2[H2:] = True
    return wide, d1, d2


class Freezer:
    """Keeps every non-trainable weight bit-identical to its value at construction."""

    def __init__(self, model, masks):
        self.params = {n: p for n, p in model.named_parameters() if n in masks}
        assert set(self.params) == set(masks), "every parameter needs a mask"
        self.masks = masks
        self.frozen = {n: p.detach().clone() for n, p in self.params.items()}

    def mask_grads(self):
        """Call before optimizer.step(): zero grads of frozen weights so Adam's
        moment estimates for them stay exactly zero (no momentum drift)."""
        for n, p in self.params.items():
            if p.grad is not None:
                p.grad.mul_(self.masks[n])

    @torch.no_grad()
    def reapply(self):
        """Call after optimizer.step(): restore frozen entries from the snapshot."""
        for n, p in self.params.items():
            p.copy_(torch.where(self.masks[n], p, self.frozen[n]))

    def intact(self):
        return all(torch.equal(p.detach()[~self.masks[n]], self.frozen[n][~self.masks[n]])
                   for n, p in self.params.items())


@torch.no_grad()
def test_primary_exact(model, reference, x):
    """Unit test. `reference` is a copy of the trained network taken before any reallocation,
    with the same neurons flagged as specialist.

    1. With specialist spikes forced to zero, logits == the reference network's logits
       (same neurons silenced), bit for bit.
    2. With specialist neurons ON, the ACTIVE neurons' spike counts are identical to the
       reference (specialist activity cannot leak into the primary).
    """
    was_training = model.training
    model.eval(); reference.eval()
    ref_logits, r1, r2 = reference(x, dormant_on=False, return_spikes=True)
    logits, _, _ = model(x, dormant_on=False, return_spikes=True)
    assert torch.equal(logits, ref_logits), "primary logits changed!"
    _, c1, c2 = model(x, dormant_on=True, return_spikes=True)
    assert torch.equal(c1 * model.keep1, r1) and torch.equal(c2 * model.keep2, r2), \
        "specialist activity leaked into active neurons!"
    model.train(was_training)
    return True
