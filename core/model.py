"""Two-hidden-layer fully connected SNN (snnTorch LIF neurons), modality-agnostic.

Default sizes are the original Fashion-MNIST network (784-800-800-10, T = 25, beta = 0.9);
input width, hidden widths, output classes, beta and T are all configurable.

Inputs
  static   [B, F]     presented unchanged at every one of the T timesteps (the original
                      Fashion-MNIST protocol; this code path is unchanged from it).
  temporal [B, T, F]  one input frame per timestep, in time order (axis 1 is time).
Membrane state is created at zero inside every forward call, so every sample (sequence) in
every batch starts from rest and nothing carries over between calls or between samples.

Output layer is a non-spiking leaky integrator (snn.Leaky with no reset); the logits are
the output membrane averaged over the T timesteps. Because that readout is linear in the
hidden spikes, "primary logits + contribution of the dormant neurons" is exactly what the
network computes when dormant neurons are switched on.

Parameter / buffer names are unchanged, so the original checkpoints load as they are.
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SNN(nn.Module):
    def __init__(self, n_in=784, n_hidden=800, n_out=10, beta=0.9, T=25, n_h1=None, n_h2=None):
        super().__init__()
        self.T = T
        n_h1, n_h2 = n_h1 or n_hidden, n_h2 or n_hidden   # layers may differ in width (new-expert control)
        self.n_in, self.n_out, self.beta = n_in, n_out, beta
        self.n_h1, self.n_h2 = n_h1, n_h2
        self.fc1 = nn.Linear(n_in, n_h1)
        self.fc2 = nn.Linear(n_h1, n_h2)
        self.fc3 = nn.Linear(n_h2, n_out)
        grad = surrogate.fast_sigmoid()
        # Per-neuron thresholds (all 1.0) so revived neurons can be lowered individually.
        self.lif1 = snn.Leaky(beta=beta, threshold=torch.ones(n_h1), spike_grad=grad)
        self.lif2 = snn.Leaky(beta=beta, threshold=torch.ones(n_h2), spike_grad=grad)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=grad, reset_mechanism="none")
        # keep masks: 1 for ACTIVE neurons, 0 for DORMANT. Only used when dormant_on=False.
        self.register_buffer("keep1", torch.ones(n_h1))
        self.register_buffer("keep2", torch.ones(n_h2))

    @classmethod
    def from_config(cls, n_in, n_out, hidden=(800, 800), beta=0.9, T=25):
        return cls(n_in=n_in, n_out=n_out, beta=beta, T=T, n_h1=hidden[0], n_h2=hidden[1])

    def config(self):
        return {"n_in": self.n_in, "n_out": self.n_out, "hidden": [self.n_h1, self.n_h2],
                "beta": self.beta, "T": self.T}

    def set_dormant(self, dormant1, dormant2):
        self.keep1.copy_((~dormant1).float())
        self.keep2.copy_((~dormant2).float())

    def forward(self, x, dormant_on=True, return_spikes=False):
        """x: static (B, F) or temporal (B, T, F).

        dormant_on=False forces the output spikes of dormant neurons to zero
        (primary-only / pruned network).
        Returns logits, and optionally per-sample per-neuron spike counts
        (B, H) for both hidden layers (summed over time, after masking).
        """
        if x.dim() == 2:
            temporal = False
            cur1 = self.fc1(x)  # static input -> identical current each step
            cur0 = cur1
        elif x.dim() == 3:
            if x.shape[1] != self.T:
                raise ValueError(f"temporal input has {x.shape[1]} timesteps, model expects T={self.T}")
            temporal = True
            cur_seq = self.fc1(x)  # (B, T, H1): one input current per timestep, time order kept
            cur0 = cur_seq[:, 0]
        else:
            raise ValueError(f"expected input of shape (B, F) or (B, T, F), got {tuple(x.shape)}")
        # Membrane state starts at zero for every forward call, i.e. for every sample.
        mem1 = torch.zeros_like(cur0)
        mem2 = torch.zeros(x.shape[0], self.n_h2, device=x.device)
        mem3 = torch.zeros(x.shape[0], self.fc3.out_features, device=x.device)
        out = torch.zeros_like(mem3)
        c1 = torch.zeros_like(cur0) if return_spikes else None
        c2 = torch.zeros_like(mem2) if return_spikes else None
        for t in range(self.T):
            spk1, mem1 = self.lif1(cur_seq[:, t] if temporal else cur1, mem1)
            if not dormant_on:
                spk1 = spk1 * self.keep1
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            if not dormant_on:
                spk2 = spk2 * self.keep2
            _, mem3 = self.lif_out(self.fc3(spk2), mem3)
            out = out + mem3
            if return_spikes:
                c1 += spk1.detach()
                c2 += spk2.detach()
        logits = out / self.T
        return (logits, c1, c2) if return_spikes else logits
