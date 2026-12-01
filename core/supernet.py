"""Weight-sharing two-hidden-layer LIF supernetwork and sandwich-rule training.

A subnetwork is a pair of hidden widths (w1, w2). It uses the first w1 neurons of hidden
layer 1 and the first w2 neurons of hidden layer 2 of the maximum-width network
(shared weight slices):

    layer 1   fc1.weight[:w1, :],    fc1.bias[:w1]
    layer 2   fc2.weight[:w2, :w1],  fc2.bias[:w2]
    readout   fc3.weight[:, :w2],    fc3.bias

The neuron dynamics are exactly those of core.model.SNN (snnTorch Leaky, beta, threshold 1,
fast-sigmoid surrogate, subtractive reset; non-spiking leaky readout averaged over T), so
`extract(widths)` returns a standalone SNN whose logits equal the supernetwork's execution of
that subnet. Every forward call creates fresh zero membrane states sized to the subnet, so
subnets never share state, within a training step or across steps.

Sandwich rule (Yu & Huang, "Universally Slimmable Networks"): each training step runs the
largest subnet, the smallest subnet and `n_random` uniformly sampled subnets on the same
batch. Each subnet's loss is divided by the number of subnets and back-propagated
separately (BPTT through all T timesteps with the surrogate gradient), so the accumulated
gradient is the average of the subnet gradients. One optimizer step follows.
"""
import itertools, math, time

import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate

from core.model import SNN


class SuperSNN(nn.Module):
    def __init__(self, n_in, n_out, max_hidden=(800, 800), beta=0.9, T=25):
        super().__init__()
        self.n_in, self.n_out, self.beta, self.T = n_in, n_out, beta, T
        self.max_hidden = tuple(max_hidden)
        H1, H2 = self.max_hidden
        self.fc1 = nn.Linear(n_in, H1)
        self.fc2 = nn.Linear(H1, H2)
        self.fc3 = nn.Linear(H2, n_out)
        grad = surrogate.fast_sigmoid()
        # Scalar threshold 1.0 (= SNN's per-neuron thresholds of 1.0), valid for any width.
        self.lif1 = snn.Leaky(beta=beta, threshold=1.0, spike_grad=grad)
        self.lif2 = snn.Leaky(beta=beta, threshold=1.0, spike_grad=grad)
        self.lif_out = snn.Leaky(beta=beta, spike_grad=grad, reset_mechanism="none")

    def config(self):
        return {"n_in": self.n_in, "n_out": self.n_out, "max_hidden": list(self.max_hidden),
                "beta": self.beta, "T": self.T}

    def check(self, widths):
        w1, w2 = int(widths[0]), int(widths[1])
        if not (1 <= w1 <= self.max_hidden[0] and 1 <= w2 <= self.max_hidden[1]):
            raise ValueError(f"widths {widths} outside 1..{self.max_hidden}")
        return w1, w2

    def slices(self, widths):
        """Shared weight slices of one subnet (views of the supernetwork parameters)."""
        w1, w2 = self.check(widths)
        return (self.fc1.weight[:w1], self.fc1.bias[:w1],
                self.fc2.weight[:w2, :w1].contiguous(), self.fc2.bias[:w2],
                self.fc3.weight[:, :w2].contiguous(), self.fc3.bias)

    def forward(self, x, widths=None, return_spikes=False):
        """x: static (B, F) or temporal (B, T, F). Same computation as core.model.SNN.forward
        (with all neurons active) on the subnet's weight slices."""
        W1, b1, W2, b2, W3, b3 = self.slices(widths or self.max_hidden)
        if x.dim() == 2:
            temporal = False
            cur1 = F.linear(x, W1, b1)
            cur0 = cur1
        elif x.dim() == 3:
            if x.shape[1] != self.T:
                raise ValueError(f"temporal input has {x.shape[1]} timesteps, model expects T={self.T}")
            temporal = True
            cur_seq = F.linear(x, W1, b1)
            cur0 = cur_seq[:, 0]
        else:
            raise ValueError(f"expected input of shape (B, F) or (B, T, F), got {tuple(x.shape)}")
        # fresh membrane state for every call: subnets and samples never share state
        mem1 = torch.zeros_like(cur0)
        mem2 = torch.zeros(x.shape[0], W2.shape[0], device=x.device)
        mem3 = torch.zeros(x.shape[0], self.n_out, device=x.device)
        out = torch.zeros_like(mem3)
        c1 = torch.zeros_like(cur0) if return_spikes else None
        c2 = torch.zeros_like(mem2) if return_spikes else None
        for t in range(self.T):
            spk1, mem1 = self.lif1(cur_seq[:, t] if temporal else cur1, mem1)
            spk2, mem2 = self.lif2(F.linear(spk1, W2, b2), mem2)
            _, mem3 = self.lif_out(F.linear(spk2, W3, b3), mem3)
            out = out + mem3
            if return_spikes:
                c1 += spk1.detach()
                c2 += spk2.detach()
        logits = out / self.T
        return (logits, c1, c2) if return_spikes else logits

    @torch.no_grad()
    def extract(self, widths):
        """Standalone core.model.SNN holding a copy of the subnet's weights."""
        w1, w2 = self.check(widths)
        W1, b1, W2, b2, W3, b3 = self.slices((w1, w2))
        net = SNN(n_in=self.n_in, n_out=self.n_out, beta=self.beta, T=self.T, n_h1=w1, n_h2=w2)
        net = net.to(self.fc1.weight.device)
        for p, v in ((net.fc1.weight, W1), (net.fc1.bias, b1), (net.fc2.weight, W2), (net.fc2.bias, b2),
                     (net.fc3.weight, W3), (net.fc3.bias, b3)):
            p.copy_(v)
        return net

    @classmethod
    @torch.no_grad()
    def from_snn(cls, snn_model):
        """Supernetwork whose maximum-width subnet is `snn_model` (used for equivalence tests)."""
        c = snn_model.config()
        sup = cls(c["n_in"], c["n_out"], c["hidden"], c["beta"], c["T"]).to(snn_model.fc1.weight.device)
        for n in ("fc1", "fc2", "fc3"):
            getattr(sup, n).weight.copy_(getattr(snn_model, n).weight)
            getattr(sup, n).bias.copy_(getattr(snn_model, n).bias)
        return sup


def active_params(n_in, w1, w2, n_out):
    """Weights + biases of a subnet."""
    return n_in * w1 + w1 + w1 * w2 + w2 + w2 * n_out + n_out


def candidate_grid(widths1, widths2):
    return [(int(a), int(b)) for a, b in itertools.product(sorted(widths1), sorted(widths2))]


class SandwichSampler:
    """Largest, smallest, and `n_random` subnets drawn uniformly (each layer independently)
    from the candidate widths, with a seeded generator."""

    def __init__(self, widths1, widths2, n_random, seed):
        self.w1, self.w2 = sorted(widths1), sorted(widths2)
        self.n_random = n_random
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self):
        subnets = [(self.w1[-1], self.w2[-1]), (self.w1[0], self.w2[0])]
        for _ in range(self.n_random):
            i = int(torch.randint(len(self.w1), (1,), generator=self.g))
            j = int(torch.randint(len(self.w2), (1,), generator=self.g))
            subnets.append((self.w1[i], self.w2[j]))
        return subnets


def run(model, x, widths=None, return_spikes=False):
    """Forward pass of a supernetwork subnet (widths) or of a standalone SNN (widths ignored)."""
    if isinstance(model, SuperSNN):
        return model(x, widths, return_spikes=return_spikes)
    return model(x, return_spikes=return_spikes)


@torch.no_grad()
def evaluate(model, split, widths=None, bs=1000):
    """Accuracy and mean cross-entropy of one subnet (or standalone SNN) on a split."""
    model.eval()
    correct, loss, n = 0, 0.0, 0
    for i in range(0, len(split), bs):
        x, y = split[i:i + bs], split.y[i:i + bs]
        lg = run(model, x, widths)
        correct += (lg.argmax(1) == y).sum().item()
        loss += F.cross_entropy(lg, y, reduction="sum").item()
        n += len(y)
    return {"acc": correct / n, "ce": loss / n}


def train_supernet(model, train, val, cfg, seed, log=print, monitor=None):
    """Sandwich-rule training. cfg: {"epochs", "batch_size", "lr", "lr_schedule",
    "widths1", "widths2", "n_random"}. Returns a log with per-epoch validation accuracy of
    the monitored subnets and the exact number of subnet forward / backward passes."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    steps_total = cfg["epochs"] * math.ceil(len(train) / cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_total) if cfg["lr_schedule"] == "cosine" else None
    sampler = SandwichSampler(cfg["widths1"], cfg["widths2"], cfg["n_random"], seed=10_000 + seed)
    g = torch.Generator().manual_seed(seed)
    monitor = monitor or [(max(cfg["widths1"]), max(cfg["widths2"])), (min(cfg["widths1"]), min(cfg["widths2"]))]
    counts, n_fwd, n_bwd, n_steps = {}, 0, 0, 0
    history = []
    t_start = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in train.batches(cfg["batch_size"], shuffle=True, generator=g):
            subnets = sampler()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for w in subnets:
                loss = F.cross_entropy(model(x, w), y) / len(subnets)   # average over subnets
                loss.backward()                                         # BPTT, graph freed per subnet
                n_fwd += 1; n_bwd += 1
                key = f"{w[0]}x{w[1]}"
                counts[key] = counts.get(key, 0) + 1
                step_loss += loss.item()
            opt.step()
            if sched:
                sched.step()
            n_steps += 1
            tot += step_loss; nb += 1
        row = {"epoch": ep + 1, "train_loss_avg_over_subnets": tot / nb, "lr_end": opt.param_groups[0]["lr"],
               "elapsed_s": time.time() - t_start,
               "val": {f"{w[0]}x{w[1]}": evaluate(model, val, w) for w in monitor}}
        history.append(row)
        log(f"    epoch {ep + 1:2d}  loss {row['train_loss_avg_over_subnets']:.4f}  val " +
            "  ".join(f"{k} {100 * v['acc']:.2f}%" for k, v in row["val"].items()) + f"  [{row['elapsed_s']:.0f}s]")
    return {"history": history, "optimizer_steps": n_steps, "subnet_forward_passes": n_fwd,
            "subnet_backward_passes": n_bwd, "passes_per_subnet": counts,
            "subnets_per_step": 2 + cfg["n_random"], "train_seconds": time.time() - t_start}


def train_standalone(model, train, val, cfg, seed, log=print):
    """Independent training of one subnet architecture from scratch with the same optimizer,
    schedule, batch size, epochs and data order as the supernetwork (one subnet per step)."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    steps_total = cfg["epochs"] * math.ceil(len(train) / cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_total) if cfg["lr_schedule"] == "cosine" else None
    g = torch.Generator().manual_seed(seed)
    history, t_start = [], time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in train.batches(cfg["batch_size"], shuffle=True, generator=g):
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            tot += loss.item(); nb += 1
        history.append({"epoch": ep + 1, "train_loss": tot / nb, "elapsed_s": time.time() - t_start})
    return {"history": history, "train_seconds": time.time() - t_start}
