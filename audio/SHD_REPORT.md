# SHD (audio): dormancy findings and supernetwork architecture search

Prisha Bhattacharyya (written with Claude), 2026-11-30. Branch `prisha-audio`.

This report answers two requests:

1. **Go through the existing SHD results** (Part 1, run by Lucas on 5 seeds, `lucas-text` branch,
   `audio/results/shd_T100_v1/`) and explain why low-firing neurons seem more important on SHD.
2. **Run the SHD supernetwork architecture search** with the framework on `main` (Part 2):
   a 1-seed exploratory pilot (`audio/results/shd_supernet_pilot/`), then the official 3-seed
   run (`audio/results/shd_supernet_v1/`).

## Summary

- **Low-firing neurons matter more on SHD for two reasons.** Part of it is units: the
  dormancy threshold is in spikes per *timestep*, and SHD has T = 100 against T = 25 for the
  static datasets, so "rate < 0.01" means "< 1 spike per sample" on SHD but "< 0.25" on text.
  The rest is real: SHD has no separate population of silent neurons. Its firing rates form a
  continuum, and neurons that fire 0.1–1 times per sample carry information (silencing those
  below 1 spike/sample costs 2.6 validation points, against about 0.1 on AG News).
- **SHD needs a mid-sized network.** Each of the 3 seeds selected a different mid-grid subnet
  (384×384, 256×800, 384×512) with **40–44% of the synaptic operations** of 800×800. Trained
  independently, the selected subnet is **0.50 test points below 800×800** (95% CI −0.94 to
  −0.06). Fashion-MNIST selected the smallest candidate on every seed.
- **The weight-sharing search is reliable and cheap on SHD.** Inherited weights ranked the six
  benchmark architectures in exactly the independent order on every seed (Kendall τ = 1.0,
  1.0, 1.0; bar ≥ 0.5), and supernetwork + search cost about 4.5 independent trainings against
  an estimated 36 for the full grid. Both preregistered conditions for a **search-efficiency
  claim are met** (Fashion-MNIST failed the ranking condition).
- **Narrow layer 2 hurts more than narrow layer 1, but only clearly with inherited weights.**
  With inherited weights, 64×800 beats 800×64 by 1.66 validation points (95% CI 0.89 to 2.43),
  and the narrow-layer-2 version is worse in 34 of 45 mirrored pairs. Trained independently, the
  difference is 1.20 points on validation (CI −0.18 to 2.58) and 0.16 on test (CI −2.69 to 3.02):
  same direction, not significant. Narrow layer 1 always costs far fewer synaptic operations.
- **The exact selected widths are not stable.** Seeds, and even GPUs for the same seed, pick
  different neighbours near the 2-point cut-off. The size range is stable; the exact widths are
  not.
- **Wall-clock speed did not depend on width** on the shared RTX 3090 (about 157 ms per
  training step at every width), so efficiency is reported in synaptic operations.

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

## 2. Part 2: supernetwork architecture search

### 2.1 Setup

| | |
|---|---|
| Config | `audio/configs/shd_supernet.json` (unchanged from `main`), seeds 0, 1, 2 |
| Preregistration | `audio/supernet_PREREGISTRATION.md`, SHA-256 `b1b2d9a0…3b72e9c`, committed before training (`git_dirty: false`). It was written after the 1-seed pilot (2.8); no config setting was changed after the pilot |
| Data | SHD, T = 100 binary frames of 14 ms; splits match the repository manifest (6,931 / 1,225 / 2,264); 81% of test from 2 unseen speakers |
| Network | 700-[≤800]-[≤800]-20 LIF; widths {64, 128, 256, 384, 512, 800} per layer (36 subnets) |
| Training | Sandwich rule (largest + smallest + 2 random), Adam 1e-3, cosine, batch 128, 40 epochs (= Part 1 primary epochs) |
| Selection | Lowest synaptic operations within 2.0 points of the largest subnet's inherited validation accuracy |
| Hardware | NVIDIA RTX 3090 (UCSC `nlp-gpu-01`, shared), torch 2.15.0+cu132, commit `977c934`, clean working tree |
| Status | All phases complete; no warnings; every exported subnet reproduces the supernetwork's logits and spikes exactly |

`dormancy_protocol_primary` (the Part 1 network) was not available as a reference: Lucas's
checkpoints are not in the repository.

### 2.2 Search: selected widths per seed

| Seed | Largest inherited val | Cut-off | Feasible | Selected | Synops vs 800² | Params vs 800² | Neurons |
|---|---|---|---|---|---|---|---|
| 0 | 93.22% | 91.22% | 10 | **384×384** | 40% | 35% | 768 / 1,600 |
| 1 | 93.88% | 91.88% | 7 | **256×800** | 43% | 33% | 1,056 / 1,600 |
| 2 | 93.47% | 91.47% | 8 | **384×512** | 44% | 39% | 896 / 1,600 |

The 36 subnets span 14–16 validation points on every seed (64×64 at 77.9–79.5%); on
Fashion-MNIST they spanned 0.8 points. SHD uses its width, and the selection always lands in the
middle of the grid. The surplus capacity at the preregistered target is therefore 56–60% of the
synaptic operations and 61–67% of the parameters of 800×800, but the exact widths differ by seed.
Every feasible set is made of subnets with at least 256 neurons in each layer and at least 384 in
one of them.

The accuracy/cost plot for each seed is in `audio/results/shd_supernet_v1/plots/`.

### 2.3 Benchmark: independent training (mean ± SD over 3 seeds)

| | Independent val | Independent test | Inherited val | Inherited test | Synops (val) |
|---|---|---|---|---|---|
| 64×64 | 81.69 ± 0.31 | 73.41 ± 2.24 | 78.83 ± 0.85 | 70.19 ± 1.34 | 0.45M |
| 256×256 | 92.16 ± 0.59 | 75.09 ± 0.61 | 89.01 ± 0.46 | 74.48 ± 0.70 | 2.31M |
| 800×800 | 94.26 ± 0.25 | 76.68 ± 0.55 | 93.52 ± 0.33 | 75.81 ± 0.40 | 9.83M |
| 64×800 | 91.10 ± 0.50 | 75.35 ± 0.96 | 86.67 ± 0.59 | 75.43 ± 0.68 | 1.20M |
| 800×64 | 89.90 ± 0.98 | 75.19 ± 1.15 | 85.01 ± 0.49 | 71.33 ± 1.70 | 4.84M |

Selected subnet against 800×800, trained independently (paired by seed):

| Seed | Selected | Test (selected / 800²) | Difference |
|---|---|---|---|
| 0 | 384×384 | 76.99 / 77.30 | −0.31 |
| 1 | 256×800 | 75.84 / 76.50 | −0.66 |
| 2 | 384×512 | 75.71 / 76.24 | −0.53 |
| Mean | | | **−0.50 (95% CI −0.94 to −0.06)** |

The selected subnet costs about half a test point for 56–60% fewer synaptic operations. The
difference is small but consistent (all three seeds negative).

### 2.4 Is the weight-sharing search trustworthy?

**Ranking.** Kendall τ-b = **1.0, 1.0, 1.0** and Spearman ρ = 1.0 on every seed: inherited
and independent validation accuracy put the six architectures in the same order each time. The
preregistered bar is τ ≥ 0.5 on every seed. With six architectures per seed this is a coarse
check, and it is easy on SHD because the architectures differ by several points; on
Fashion-MNIST they were nearly tied and τ was 0.00, 0.67, 0.33.

**Cost.** Supernetwork training + search: 1,535 s per seed on average, the time of **4.4–4.5
independent trainings**. Training all 36 candidates independently is estimated at 12,350–12,610 s
per seed (linear fit on measured trainings, an estimate), so the search is about **8× cheaper**.

Both conditions in `PROTOCOL.md` hold on every seed, so **search efficiency is claimed for SHD**,
with the caveat that the ranking check covers only six architectures.

**Warnings.** None. The largest inherited subnet is 0.98, 0.65 and 0.57 points below the
independently trained 800×800 on validation, inside the 1-point warning limit.

**Weight-sharing penalty** (independent minus inherited, points, paired by seed):

| | Val: mean [per seed] | Val 95% CI | Test: mean [per seed] |
|---|---|---|---|
| 64×64 | +2.86 [3.67, 2.37, 2.53] | 1.09 to 4.63 | +3.22 [1.46, 6.10, 2.12] |
| 256×256 | +3.16 [2.12, 4.16, 3.18] | 0.62 to 5.69 | +0.60 [0.71, 1.06, 0.04] |
| 800×800 | +0.73 [0.98, 0.65, 0.57] | 0.20 to 1.27 | +0.87 [1.19, 1.15, 0.27] |
| 64×800 | +4.44 [3.18, 5.06, 5.06] | 1.74 to 7.13 | −0.07 [−1.59, 1.59, −0.22] |
| 800×64 | +4.90 [3.43, 5.80, 5.47] | 1.71 to 8.09 | +3.86 [4.77, 3.05, 3.75] |

Every validation interval excludes zero: inherited weights understate every architecture, most of
all the small and asymmetric ones (3–5 points), as on Fashion-MNIST but larger (Fashion-MNIST:
about 0 for 128×128, +0.45 for 800×800). Because the cut-off is computed from inherited
accuracies, the rule is conservative: the selected subnets are within 0.5–1.0 points of
800×800 on validation once trained independently.

### 2.5 Layer 1 vs layer 2

Paired by seed, 64×800 minus 800×64 (points):

| | Seed 0 | Seed 1 | Seed 2 | Mean | 95% CI |
|---|---|---|---|---|---|
| Inherited, val | +1.88 | +1.31 | +1.80 | **+1.66** | 0.89 to 2.43 |
| Independent, val | +1.63 | +0.57 | +1.39 | +1.20 | −0.18 to 2.58 |
| Independent, test | +0.13 | +1.33 | −0.97 | +0.16 | −2.69 to 3.02 |

Across all 15 mirrored width pairs (a×b against b×a) and 3 seeds, the narrow-layer-2 version
had lower inherited validation accuracy in **34 of 45** pairs (6 ties, 5 the other way), and the
narrow-layer-1 version always used fewer synaptic operations (layer 1 receives all 700 input
channels): 64×800 uses 1.20M against 4.84M for 800×64.

Against the preregistered expectation ("narrow layer 2 costs more accuracy than narrow layer 1"):
**supported with inherited weights; same direction but not significant when trained
independently; no difference on test.** Three seeds cannot resolve a 1-point effect with this
seed-to-seed spread.

How this fits Part 1: silencing the rarely-firing neurons of a trained 800-wide layer 1 hurts,
but a network trained with only 64 layer-1 neurons does about as well as one with 64 layer-2
neurons, at a quarter of the synaptic operations. The low-firing layer-1 neurons appear to be
used when they exist, not required when they do not.

### 2.6 Dormancy grows with width

Fraction of neurons below 0.01 spikes/timestep, inherited weights, other layer at 800, mean of
3 seeds:

| Width | 64 | 128 | 256 | 384 | 512 | 800 |
|---|---|---|---|---|---|---|
| Layer 1 | 9% | 13% | 18% | 24% | 28% | 35% |
| Layer 2 | 0% | 1% | 7% | 10% | 13% | 18% |

The wider the layer, the larger the low-firing fraction, consistent with dormancy reflecting
spare width. Independently trained narrow layers are not free of it: the 64-wide layer 1 of an
independent 64×800 has 19–27% of its neurons below 0.01.

### 2.7 Validation–test gap (unseen speakers)

| | 64² | 256² | 800² | 64×800 | 800×64 |
|---|---|---|---|---|---|
| Independent val − test, mean (pts) | 8.3 | 17.1 | 17.6 | 15.7 | 14.7 |

Small subnets do **not** lose more on test than large ones; 64×64 has the smallest gap. Selecting
on validation does not appear to favour architectures that generalise worse to new speakers, so
the surplus-capacity estimate is not inflated by the speaker shift.

### 2.8 Pilot and hardware cross-check

Before the official run, a 1-seed pilot (`audio/configs/shd_supernet_pilot.json`, its own
preregistration, results in `audio/results/shd_supernet_pilot/`) ran the same protocol on the
same server. **Seed 0 of the official run reproduces it exactly** (same selection, same
accuracies to two decimals), so the runs are deterministic on this machine.

The same pilot seed was also run on an Apple-silicon MacBook (`mps`, from the run log):

| | RTX 3090 | Mac (`mps`) |
|---|---|---|
| Largest subnet, inherited val | 93.22% | 93.55% |
| Cut-off | 91.22% | 91.55% |
| 384×384 inherited val | 91.35% (passes) | 91.43% (misses) |
| 256×512 inherited val | 91.02% (misses) | 91.67% (passes) |
| **Selected** | **384×384** (40% synops) | **256×512** (34% synops) |
| 64×800 vs 800×64, independent val | 90.53% vs 88.90% | 90.86% vs 89.39% |
| Mirrored pairs, narrow layer 2 worse | 11 of 15 | 14 of 15 |
| Kendall τ | 1.0 | 1.0 |

Numerical differences between GPUs move accuracies by tenths of a point, enough to change which
neighbour passes the cut-off (one standard error on 1,225 validation samples is about 0.8 points
at 92%). This, together with the three different selections across seeds, is why the report
gives the size range and the feasible set rather than one "right" architecture.

### 2.9 What did not work, and caveats

- **Wall-clock timing is uninformative on this GPU.** Every width took 156–162 ms per training
  step and 82–84 ms per batch-1 GPU inference; CPU batch-1 inference ranged from 42 ms (64×64)
  to 60 ms (800×800). The 100-step simulation loop, not width, sets the speed. The server was
  shared (another user's jobs on four GPUs; mean CPU load 11% during timing), and the recorded
  GPU utilisation is 0 throughout, which means the monitor could not read it. On the Mac, step
  time did grow with width (64×64: 122 ms, 800×800: 601 ms).
- **No Part 1 reference network** (checkpoints not in the repository).
- **The ranking check is coarse** (six architectures per seed), and the layer comparison is
  underpowered with three seeds.

## 3. Comparison with Fashion-MNIST (`vision/SUPERNET_REPORT.md`)

| | Fashion-MNIST (3 seeds) | SHD (3 seeds) |
|---|---|---|
| Spread of 36 subnets on val | within 0.8 pts | 14–16 pts |
| Selected | 128×128 every seed (grid edge) | 384×384, 256×800, 384×512 (mid-grid) |
| Selected vs 800², independent test | 88.24 vs 89.20 | −0.50 pts on average (CI −0.94 to −0.06) |
| Kendall τ per seed | 0.00, 0.67, 0.33 (fails) | 1.0, 1.0, 1.0 (passes) |
| Search-efficiency claim | not made | made |
| Penalty at 800² (val) | +0.45 | +0.73 |

Fashion-MNIST barely uses its width, so its subnets are nearly tied and their ranking is noise.
SHD's subnets differ by up to 16 points, which makes the ranking easy to recover and the search
useful. Synaptic-operation counts are not compared across modalities (temporal input counts each
input spike once).

## 4. Next steps

1. Get Lucas's Part 1 checkpoints, to (a) add the Part 1 primary as the benchmark reference and
   (b) test the explanation in 1.2 with per-neuron, per-timestep and per-speaker firing.
2. If the layer-1 vs layer-2 question matters, train more independent seeds of 64×800 and 800×64
   only (about 6 minutes each on the RTX 3090); five more seeds would shrink the 95% interval to about a third of its current width.
3. Measure wall-clock efficiency on dedicated hardware if it is needed; synaptic operations are
   the reliable cost measure here.

## Reproducing

```bash
CUDA_VISIBLE_DEVICES=<free gpu> python run.py --config audio/configs/shd_supernet.json --phase all
```

Data setup and checks: `audio/AUDIO_HANDOFF.md`, Setup. On an Apple-silicon Mac, run
`scripts/mac_shd_smoke.py` first.
