# Weight-sharing supernetwork on Fashion-MNIST: validation report

Config `vision/configs/fmnist_supernet.json`; results in `vision/results/fmnist_supernet_v1/`
(`results.json`, `plots/supernet_acc_vs_synops.png`, `exports/`, `logs/`). Protocol: the
"Supernetwork protocol" section of `PROTOCOL.md`. 3 seeds, RTX 3060. Every number below
is mean ± std over the 3 seeds unless stated otherwise.

## Summary

- **The pipeline works as specified.**
  - With the original checkpoints' weights loaded, the largest subnet gives exactly the
    same logits and spikes as those checkpoints.
  - Every exported subnet reproduces its supernetwork execution exactly.
  - Each seed ran exactly 4 subnet passes per optimizer step.
  - Search and selection used validation only; test accuracy appears only in the benchmark.
- **Fashion-MNIST barely needs width.** All 36 subnets, from 128×128 to 800×800, land within
  0.8 points of each other on validation (88.8%–89.6%). Every seed selected the smallest
  candidate, **128×128**. Trained independently, it reaches 88.24 ± 0.23% test, against
  89.20 ± 0.15% for an independent 800×800, with **6.8× fewer synaptic operations and 10.8×
  fewer parameters**.
- **The selection sits at the edge of the search space**, so the true minimum width may be
  below 128. The grid would need to extend downward to find it.
- **The search-efficiency criterion is not met.** Inherited-weight rankings agree poorly
  with independent training (Kendall τ = 0.00, 0.67, 0.33; the pre-registered bar is ≥ 0.5
  on every seed). The cause is that the candidates are nearly tied: their accuracy
  differences are about the size of validation noise. The supernetwork is cheap
  (training + search ≈ 3 independent trainings, against an estimated ≈ 13 for all 36
  candidates), but **we do not claim search efficiency**.
- **Weight sharing costs a little at large widths only:** +0.45 ± 0.13 test points for
  800×800 (independent minus inherited; 95% CI 0.12 to 0.78) and about 0 for 128×128.
- **Side finding:** the original study's network was under-trained. The same architecture,
  seed, epochs and data order with cosine learning-rate decay reach 89.20 ± 0.15% test,
  against 86.61 ± 0.92% for the original (no decay).

## Setup

| | |
|---|---|
| Data | Same split as the original study: 50,000 train, 3,000 val, 10,000 test (the 7k pool is unused) |
| Supernetwork | 784-[≤800]-[≤800]-10 LIF, T = 25, beta 0.9. Candidates {128, 256, 384, 512, 640, 800}² = 36. |
| Training | Sandwich rule: largest + smallest + 2 random subnets per step; loss ÷ 4 per subnet, then one Adam step (1e-3, cosine decay), batch 128, 10 epochs |
| Search | 36 subnets with inherited weights on val. Target = within 1 point of the largest subnet's val accuracy. Cost = synaptic operations. No budget. |
| Independent controls | 128², 256², 512², 800² (and the selected widths, here 128²) from scratch, with the same optimizer, schedule, epochs, data order and seed |
| Reference | The original study's full-width checkpoints (`vision/fmnist_original/artifacts/primary_seed*.pt`) |

## Training bookkeeping

| Seed | Optimizer steps | Subnet forward / backward passes | Largest val after 10 epochs | Smallest val after 10 epochs | Time |
|---|---|---|---|---|---|
| 0 | 3,910 | 15,640 / 15,640 | 89.07% | 88.63% | 14.5 min |
| 1 | 3,910 | 15,640 / 15,640 | 89.50% | 88.60% | 12.0 min |
| 2 | 3,910 | 15,640 / 15,640 | 89.73% | 89.20% | 10.8 min |

## Search and selection (validation only)

| Seed | Largest val | Threshold | Selected | Selected val | Synaptic ops | Export check |
|---|---|---|---|---|---|---|
| 0 | 89.07% | 88.07% | 128×128 | 88.63% | 1.36M | logits and spikes identical |
| 1 | 89.50% | 88.50% | 128×128 | 88.60% | 1.37M | identical |
| 2 | 89.73% | 88.73% | 128×128 | 89.20% | 1.36M | identical |

The search took 50 s per seed.

**Latency does not separate the candidates on this simulator.** Batch-1 latency is about
23 ms for every width, and throughput is about 0.022 ms per sample. Step time is set by
the number of operations launched (25 timesteps × a few small kernels), not by width. A
neuromorphic or sparse implementation would behave differently; synaptic operations are the
meaningful cost here.

## Benchmark

| Widths | Inherited val | Independent val | Inherited test | Independent test | Synaptic ops | Parameters |
|---|---|---|---|---|---|---|
| 128×128 (selected) | 88.81 ± 0.34 | 88.84 ± 0.19 | 88.24 ± 0.05 | 88.24 ± 0.23 | 1.36M | 118k |
| 256×256 | 89.20 ± 0.09 | 89.14 ± 0.12 | 88.57 ± 0.06 | 88.71 ± 0.23 | 2.80M | 269k |
| 512×512 | 89.33 ± 0.17 | 89.61 ± 0.05 | 88.69 ± 0.11 | 89.04 ± 0.21 | 5.83M | 670k |
| 800×800 | 89.43 ± 0.34 | 89.73 ± 0.30 | 88.75 ± 0.02 | 89.20 ± 0.15 | 9.30M | 1,277k |
| Original full-width SNN (no LR decay) | — | 86.70 ± 1.59 | — | 86.61 ± 0.92 | 9.79M | 1,277k |

**Weight-sharing penalty** (independent minus inherited, test points, paired by seed):

| Widths | Mean ± std | Per seed | 95% CI |
|---|---|---|---|
| 128×128 | −0.00 ± 0.23 | +0.20, +0.04, −0.25 | [−0.57, +0.56] |
| 256×256 | +0.14 ± 0.18 | +0.35, +0.05, +0.02 | [−0.31, +0.59] |
| 512×512 | +0.35 ± 0.14 | +0.37, +0.20, +0.48 | [−0.00, +0.70] |
| 800×800 | +0.45 ± 0.13 | +0.60, +0.40, +0.35 | [+0.12, +0.78] |

Only for 800×800 does the interval exclude zero. The supernetwork's largest subnet is
slightly under-trained relative to a standalone network: it shares its updates with
smaller subnets.

**Ranking quality** (inherited vs independent val accuracy over the 4 independently trained
widths):

| Seed | Kendall τ | Spearman ρ | Meets τ ≥ 0.5? |
|---|---|---|---|
| 0 | 0.00 | 0.20 | No |
| 1 | 0.67 | 0.80 | Yes |
| 2 | 0.33 | 0.60 | No |

The independent accuracies themselves span only 88.8%–89.7% on val, and the val set is 3,000
samples (one standard error ≈ 0.57 points at 89%). With four near-tied architectures,
neither method can rank them reliably. This is a limit of the task and the val size, not a
bug, but it does mean the pre-registered efficiency criterion fails.

## Compute cost

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Supernetwork training | 869 s | 718 s | 650 s | 746 s |
| Search (36 candidates) | 50 s | 50 s | 50 s | 50 s |
| Mean independent training (5 runs, measured) | 243 s | 426 s | 185 s | 285 s |
| Supernetwork + search, in independent trainings | 3.8 | 1.8 | 3.8 | 3.1 |
| Independent training of all 36, extrapolated (estimate) | 8,560 s | 15,643 s | 6,635 s | 10,279 s |

**Timings are contaminated by background load.** Other applications (Spotify, the Epic Games
launcher, Armoury Crate, an Xbox app) were running, and CPU load was about 69% during part of
the benchmark. Because this simulator is limited by CPU kernel launches, identical
independent trainings took between 159 s and 777 s.

The clean runs (about 160–200 s each) put the full grid at about 6,500 s, against about
700 s for supernetwork + search: roughly 9×. Either way the supernetwork is cheaper, but the
efficiency claim also needs the ranking criterion, which failed. Re-measuring on an idle
machine would tighten the cost numbers.

## Surplus capacity

Inside a subnet, the share of neurons firing below 0.01 spikes/timestep on val (seed 0) grows
with width:

| Subnet | Layer 1 below 0.01 | Layer 2 below 0.01 |
|---|---|---|
| 128×128 | 20% | 2% |
| 128×800 | 20% | 69% |

The extra layer-2 width is almost all near-silent. This matches the dormancy study
(`fmnist_original/REPORT.md`: 61% of the 800-800 network below 0.01). Two independent
methods, width search and firing rates, point to most of the 800×800 capacity being surplus
on Fashion-MNIST.

## What passed, what did not

| Check | Result |
|---|---|
| Largest subnet ≡ original SNN given its weights (logits and spikes; CPU and GPU) | Passed |
| Extracted subnet ≡ supernetwork execution, every export | Passed (3/3; plus tests over static and temporal inputs) |
| Subnet pass counts logged; 4 per step | Passed (15,640 per seed) |
| Search and selection on validation only; test refused by the search code | Passed |
| Largest-subnet gap vs. independent ≤ 1 val point | Passed (1.00, 0.13, −0.23) |
| Kendall τ ≥ 0.5 on every seed | **Failed** (0.00, 0.67, 0.33) |
| Search efficiency claim | **Not made** (ranking criterion failed) |

## Recommendations (your decision before the teammates run)

1. **Extend the grid below 128** (e.g. {16, 32, 64, 128, 256, 512, 800}) if the goal is to
   find the minimum width. On Fashion-MNIST, 128 is already within the target on every seed.
2. **Use a larger selection set** for ranking checks. For example, use the 7k pool + 3k val
   as a 10k selection split; this is only legitimate because the pool has never been used
   for training here. On tasks where candidates are near-tied, 3,000 samples cannot rank
   them.
3. **Re-time the cost comparison on an idle machine** if the cost numbers will be reported.
4. Teammates should expect a different picture. AG News and SHD may show a wider accuracy
   spread across widths, which would make the ranking check meaningful. The handoffs keep
   the same grid and rule, for comparability, unless you change them.

None of these were applied: the configs and the run above are exactly as pre-specified.
