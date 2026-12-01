# SHD (audio): dormancy findings and exploratory supernetwork search

Prisha Bhattacharyya (written with Claude), 2026-11-30. Branch `prisha-audio`.

This report answers two requests:

1. **Go through the existing SHD results** (Part 1, run by Lucas on 5 seeds, `lucas-text` branch,
   `audio/results/shd_T100_v1/`) and explain why low-firing neurons seem more important on SHD.
2. **Run one exploratory SHD supernetwork architecture search** with the framework on `main`
   (Part 2 protocol, one seed). Results: `audio/results/shd_supernet_pilot/`.

Everything in section 2 is **one seed**. It is a pilot, not the 3-seed `shd_supernet_v1` result,
and no claim in it is final.

## Summary

- **Low-firing neurons matter more on SHD for two reasons.** Part of it is units: the
  dormancy threshold is in spikes per *timestep*, and SHD has T = 100 against T = 25 for the
  static datasets, so "rate < 0.01" means "< 1 spike per sample" on SHD but "< 0.25" on text.
  The rest is real: SHD has no separate population of silent neurons. Its firing rates form a
  continuum, and neurons that fire 0.1–1 times per sample carry information (silencing those
  below 1 spike/sample costs 2.6 validation points, against about 0.1 on AG News).
- **SHD needs a mid-sized network.** The search selected **384×384**: about 40% of the
  synaptic operations of 800×800. Trained independently it reaches **76.99% test**,
  0.31 points below 800×800 (77.30%). Fashion-MNIST selected the smallest candidate on its grid.
- **Narrow layer 2 hurts more than narrow layer 1**, against the preregistered prediction.
  64×800 beats 800×64 on validation (90.53% vs 88.90% independent) at a quarter of the synaptic
  operations. Across the grid, swapping widths between layers costs more when layer 2 is the
  narrow one in 11 of 15 mirrored pairs.
- **The weight-sharing shortcut ranked architectures correctly on this seed** (Kendall τ = 1.0,
  6 architectures) and cost about 4.5 independent trainings, against an estimated 36 for the
  full grid. Fashion-MNIST failed the ranking check (τ = 0.00, 0.67, 0.33).
- **The exact selection is fragile.** The same seed on an Apple-silicon Mac selected 256×512
  instead of 384×384: the two sit within a few tenths of a point of the cut-off, and small
  numerical differences between GPUs decide which one passes. The layer and ranking results
  held on both machines.
- **Wall-clock speed did not depend on width** on the shared RTX 3090, so the server timing
  results say nothing about efficiency. Synaptic operations do. (On the Mac, smaller was faster.)

## 1. Part 1: why low-firing neurons matter more on SHD

Source: `audio/results/shd_T100_v1/results.json` and `text/results/agnews_minilm_v1/results.json`
(`lucas-text` branch), 5 seeds each. Numbers are means over seeds; the ablation silences every
neuron below the firing-rate threshold and measures the change in accuracy.

### 1.1 The threshold means different things on different datasets

| Neurons silenced | SHD (T = 100), val change | AG News (T = 25), val change |
|---|---|---|
| fire < ~0.25–0.3 spikes/sample | −0.29 pts (rate < 0.003) | −0.12 pts (rate < 0.01) |
| fire < ~1–1.25 spikes/sample | −2.61 pts (rate < 0.01) | −0.13 pts (rate < 0.05) |
| never fire (rate = 0) | 0.00 | 0.00 |

Compared at equal spikes per sample, part of the gap disappears. What remains is a large
difference at about one spike per sample.

### 1.2 SHD has a continuum, not a dormant population

Mean neuron counts per firing-rate band (out of 800 per layer):

| Band (spikes/timestep) | SHD L1 | SHD L2 | AG News L1 | AG News L2 |
|---|---|---|---|---|
| exactly 0 | 203 | 89 | 0 | 335 |
| (0, 0.001) | 30 | 15 | 0 | 185 |
| [0.001, 0.003) | 24 | 11 | 0 | 17 |
| [0.003, 0.01) | 45 | 27 | 0 | 22 |
| [0.01, 0.02) | 30 | 35 | 0 | 15 |
| [0.02, 0.05) | 79 | 116 | 0 | 19 |

On AG News, the low-firing neurons are a separate group that is essentially off (520 layer-2
neurons below 0.001, then almost nothing). On SHD the distribution continues smoothly from
silent to active, and about 100 neurons per layer fire between 0.1 and 1 times per sample.
A neuron that fires once per sample, at a particular moment, can still be a useful detector of a
brief sound event; averaging over 100 timesteps makes it look dormant.

### 1.3 Layer 1 carries most of the cost, and more so on training speakers

| Silenced at rate < 0.01 | Val change | Test change |
|---|---|---|
| Layer 1 only (303 neurons) | −1.78 | −0.98 |
| Layer 2 only (143 neurons) | −0.73 | +0.02 |
| Both (446 neurons) | −2.61 | −1.20 |

Validation comes from the 10 training speakers; 81% of the test set comes from two speakers
never seen in training. The low-firing neurons matter about twice as much on validation as on
test, which suggests some of them encode speaker-specific detail. This is an inference from
aggregate numbers only (see 1.5).

### 1.4 What did not work in Part 1

- **Recycling dormant neurons gave no measurable benefit.** C1–C4 were inconclusive, C5 and C6
  equivalent; every effect was within ±0.1 points.
- **The confidence gate does not transfer to new speakers.** The 20% least-confident
  predictions contain 83% of validation errors but only 47% of test errors (AG News: 71% and
  69%). An oracle router could gain about 11 test points; the real gain was about 0.1.
- **Some specialists never improved on their starting point:** the best `new_uniform`
  checkpoint was epoch 0 in 2 of 5 seeds.

### 1.5 Open

Confirming the explanation in 1.2 needs per-neuron firing broken down by time and by class or
speaker. That needs Lucas's primary checkpoints (`audio/results/shd_T100_v1/checkpoints/`),
which were not committed.

## 2. Part 2 pilot: supernetwork architecture search (1 seed)

### 2.1 Setup

| | |
|---|---|
| Config | `audio/configs/shd_supernet_pilot.json`: identical to `shd_supernet.json` except seeds = [0] and data stored on the GPU |
| Preregistration | `audio/supernet_pilot_PREREGISTRATION.md`, SHA-256 `dfb3bb9d…f43868`, written before training |
| Data | SHD, T = 100 binary frames of 14 ms; splits match the repository manifest (6,931 / 1,225 / 2,264) |
| Network | 700-[≤800]-[≤800]-20 LIF; widths {64, 128, 256, 384, 512, 800} per layer (36 subnets) |
| Training | Sandwich rule (largest + smallest + 2 random), Adam 1e-3, cosine, batch 128, 40 epochs |
| Selection | Lowest synaptic operations within 2.0 points of the largest subnet's validation accuracy |
| Hardware | NVIDIA RTX 3090 (UCSC `nlp-gpu-01`, shared), torch 2.15.0+cu132; commit `a62b779` with the preregistration copied in uncommitted (`git_dirty: true`) |

A second run of the same seed on an Apple-silicon Mac (`mps`) is a cross-check, reported in
section 2.8 only; all other numbers are from the RTX 3090 run.

### 2.2 Search

The largest subnet reached 93.22% validation with inherited weights, so the threshold was
91.22%. Ten subnets met it; the cheapest by synaptic operations was **384×384** (91.35%).

| | 384×384 (selected) | 800×800 |
|---|---|---|
| Synaptic ops / sample (val) | 4.01M (40%) | 10.15M |
| Parameters | 425k (35%) | 1,218k |
| Inherited val | 91.35% | 93.22% |
| Independent val | 93.22% | 94.20% |
| Independent test | **76.99%** | **77.30%** |

The feasible set was 256×800, 384×384, 384×512, 384×800, 512×384, 512×512, 512×800, 800×384,
800×512 and 800×800. The smallest subnet (64×64) reached only 77.88%, about 15 points below the
largest. On Fashion-MNIST all 36 subnets were within 0.8 points. SHD uses its width.

The preregistered prediction was "noticeably smaller than 800×800 but not the smallest": the
selection is consistent with it.

### 2.3 Layer 1 vs layer 2

Benchmark (trained independently, and with inherited weights):

| | Independent val | Independent test | Inherited val | Synaptic ops |
|---|---|---|---|---|
| 64×800 (narrow layer 1) | **90.53%** | **74.34%** | **87.35%** | **1.18M** |
| 800×64 (narrow layer 2) | 88.90% | 74.20% | 85.47% | 4.87M |

Across all 15 mirrored pairs in the search (a×b against b×a, inherited weights), the pair with
the narrow layer 2 was less accurate in 11, tied in 1, and more accurate in 3 (64×128,
384×256, 800×512). In every pair, the narrow-layer-1 version used fewer synaptic operations,
because layer 1 receives all 700 input channels.

This **contradicts the second half of the preregistered prediction** ("narrowing layer 1 will
cost more accuracy than narrowing layer 2"). The independent-training difference (1.6 points)
is about one standard error on this validation set, so one seed does not settle it; the
consistency across the grid makes it worth testing on 3 seeds.

How this fits Part 1: silencing the rarely-firing neurons of a trained 800-wide layer 1 hurts,
but a network *trained* with a narrow layer 1 does well. Those neurons seem to be used when they
exist, not needed when they do not.

### 2.4 Dormancy grows with width

Fraction of neurons below 0.01 spikes/timestep (inherited weights, other layer at 800):

| Width | 64 | 128 | 256 | 384 | 512 | 800 |
|---|---|---|---|---|---|---|
| Layer 1 | 3% | 10% | 15% | 20% | 26% | 33% |
| Layer 2 | 0% | 1% | 7% | 10% | 11% | 17% |

The wider the layer, the larger the low-firing fraction, which fits the idea that dormancy
reflects spare width. One exception: the independently trained 64×800 still has 27% of its
64 layer-1 neurons below 0.01, so narrow layers trained from scratch can also leave neurons
nearly silent.

### 2.5 Is the weight-sharing shortcut trustworthy?

**Ranking.** Inherited and independent validation accuracy put the six benchmark architectures
in the same order (800² > 384² > 256² > 64×800 > 800×64 > 64²): Kendall τ-b = 1.0, Spearman ρ =
1.0. This meets the τ ≥ 0.5 bar on this seed; with six architectures it is a coarse check.

**Penalty** (independent minus inherited, points):

| | 64² | 256² | 384² | 800² | 64×800 | 800×64 |
|---|---|---|---|---|---|---|
| Val | +3.67 | +2.12 | +1.88 | +0.98 | +3.18 | +3.43 |
| Test | +1.46 | +0.71 | +1.77 | +1.19 | −1.59 | +4.77 |

Small and asymmetric subnets pay the most on validation, as on Fashion-MNIST, but the penalty is
larger here at every width (Fashion-MNIST: about 0 for 128×128, +0.45 for 800×800). Because the
selection rule compares inherited accuracies, it is somewhat conservative: independently trained,
the selected 384×384 is within 1 point of 800×800 on validation.

**Cost.** Supernetwork training plus search took 1,512 s, the time of about 4.5 independent
trainings. Training all 36 subnets independently is estimated at 12,149 s (linear fit, not a
measurement), so the shortcut is about 8× cheaper on this seed.

Both conditions for a search-efficiency claim (lower cost and τ ≥ 0.5) are met **on this one
seed**. The protocol requires them on every seed, so no claim is made until the 3-seed run.

### 2.6 Validation–test gap (unseen speakers)

| | 64² | 256² | 384² | 800² | 64×800 | 800×64 |
|---|---|---|---|---|---|---|
| Independent val − test (pts) | 10.6 | 15.7 | 16.2 | 16.9 | 16.2 | 14.7 |

Small subnets do **not** lose more on test than large ones; the smallest has the smallest gap.
Selecting on validation therefore does not appear to favour architectures that generalise
worse to new speakers.

### 2.7 What did not work

- **Wall-clock timing is uninformative.** Every width took about 155 ms per training step and
  about 80 ms per batch-1 GPU inference (CPU: 41 ms for 64×64, 56 ms for 800×800). The
  100-step simulation loop, not width, sets the speed on this GPU, and the server was shared
  (other users' jobs on four GPUs; CPU load up to 50%). The recorded GPU utilisation is 0
  throughout, which means the monitor could not read it, not that the GPU was idle.
- **No Part 1 reference.** `dormancy_protocol_primary` was skipped because Lucas's checkpoints
  are not in the repository.
- **One seed.** All differences above are single measurements without confidence intervals.

### 2.8 Cross-check: the same seed on an Apple-silicon Mac

Same code, config, data and seed, run on a MacBook GPU (`mps`, from the run log). Numerical
differences between GPUs change results by tenths of a point.

| | RTX 3090 | Mac (`mps`) |
|---|---|---|
| Largest subnet, inherited val | 93.22% | 93.55% |
| Cut-off (largest − 2.0) | 91.22% | 91.55% |
| 384×384 inherited val | 91.35% (passes) | 91.43% (misses) |
| 256×512 inherited val | 91.02% (misses) | 91.67% (passes) |
| **Selected** | **384×384** (4.01M synops, 40%) | **256×512** (3.40M synops, 34%) |
| Selected, independent val / test | 93.22% / 76.99% | 92.65% / 75.62% |
| 800×800 independent val / test | 94.20% / 77.30% | 93.96% / 77.21% |
| 64×800 vs 800×64, independent val | 90.53% vs 88.90% | 90.86% vs 89.39% |
| Mirrored pairs where narrow layer 2 is worse | 11 of 15 | 14 of 15 |
| Kendall τ (6 architectures) | 1.0 | 1.0 |
| Penalty at 64² / 800² (val) | +3.67 / +0.98 | +3.42 / +0.41 |

What this shows:

- **The selected widths are not stable** when candidates sit near the cut-off: a few tenths of a
  point, within validation noise (one standard error ≈ 0.8 points at 92%), decide between
  neighbouring subnets. Report the selection together with the feasible set and the Pareto
  front, and expect the 3 seeds to disagree on the exact widths.
- **The qualitative findings held on both machines:** a mid-sized subnet with 34–40% of the
  largest subnet's synaptic operations; narrow layer 2 worse than narrow layer 1 at fewer
  synaptic operations; perfect inherited-vs-independent ranking.
- **Timing depends on the hardware.** On the Mac, step time grows with width (64×64: 122 ms,
  800×800: 601 ms per training step; sandwich step 1.76 s), so smaller subnets are faster there.
  On the RTX 3090 every width took about 155 ms. The Mac was also busy (CPU load mean 45%).

## 3. Comparison with Fashion-MNIST (`vision/SUPERNET_REPORT.md`)

| | Fashion-MNIST (3 seeds) | SHD pilot (1 seed) |
|---|---|---|
| Spread of 36 subnets on val | within 0.8 pts | 77.9% to 93.6% (15.7 pts) |
| Selected | 128×128 every seed (grid edge) | 384×384 (mid-grid; 256×512 on the Mac) |
| Independent test, selected vs 800² | 88.24 vs 89.20 | 76.99 vs 77.30 |
| Kendall τ | 0.00, 0.67, 0.33 (fails) | 1.0 (passes) |
| Penalty at 800² (val) | +0.45 | +0.98 |

Fashion-MNIST barely uses its width, so its subnets are nearly tied and their ranking is
noise. SHD's subnets differ by up to 15 points, which makes the ranking easy to recover.

## 4. Next steps

1. Run the official 3-seed `shd_supernet_v1` (about 3 h on one RTX 3090), after filling in
   `audio/supernet_PREREGISTRATION.md`. Test the layer-1 vs layer-2 result on all seeds.
2. Get Lucas's Part 1 checkpoints, to (a) include the Part 1 primary as the benchmark reference
   and (b) test the explanation in 1.2 with per-neuron, per-timestep and per-speaker firing.
3. For the 3-seed run, report the feasible set and Pareto front for each seed next to the
   selected widths (section 2.8).

## Reproducing

```bash
CUDA_VISIBLE_DEVICES=<free gpu> python run.py --config audio/configs/shd_supernet_pilot.json --phase all
```

Data setup and checks: `audio/AUDIO_HANDOFF.md`, Setup. On an Apple-silicon Mac, run
`scripts/mac_shd_smoke.py` first.
