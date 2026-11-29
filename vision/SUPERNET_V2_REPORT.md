# Fashion-MNIST supernetwork v2: report and comparison with v1

- **Config:** `vision/configs/fmnist_supernet_v2.json`.
- **Rules:** fixed in `vision/supernet_v2/PREREGISTRATION.md` before training. Its SHA-256
  (`c43349ea…`) was recorded in `results.json` at 03:13 UTC, four and a half minutes after the
  file was saved and before the first training step.
- **Results:** `vision/results/fmnist_supernet_v2/`:
  - `results.json`;
  - `dormancy_revisit.json`;
  - `comparison_v1_v2.json`;
  - `plots/`;
  - `exports/`;
  - `logs/`.
- **v1 is unchanged:** `vision/results/fmnist_supernet_v1/` and `vision/SUPERNET_REPORT.md`,
  including its failed ranking check.

The setup is 3 seeds on an RTX 3060. Numbers are mean ± std over seeds unless stated
otherwise.

## Summary

- **The preregistered ranking check passes in v2.** Kendall τ = 0.80, 0.65, 0.70, over 9
  independently trained architectures per seed. The bar was ≥ 0.5 on every seed, and it was
  not changed.
  - **Why it passes:** v2's widths span a real accuracy range. Independently trained networks
    range from 87.0% (32×32) to 89.7% (800×800) on validation; in v1 the range was under 1
    point.
  - **Caveat:** among the near-tied large widths, inherited weights still cannot rank
    reliably. Over v1's four architectures, τ = 1.00, 0.67 and 0.00. See "Ranking audit".
- **Selection lands inside the grid.** The selected architectures are:
  - seed 0: **128×64**;
  - seeds 1 and 2: **96×32**.

  Trained independently, they reach 88.34%, 87.83% and 87.93% test. An independent 800×800
  reaches 89.20 ± 0.15%. The selected networks use **7.0–9.7× fewer synaptic operations and
  11.7–16.2× fewer parameters**, at 0.9–1.4 points less test accuracy. The second layer is
  usually at or near the minimum width.
- **The efficiency criterion is met, with caveats.**
  - **Cost:** supernetwork training + search took 741 s (seed 0). That equals about 4.5
    independent trainings. Training all 49 candidates independently would take an estimated
    8,200 s, so the supernetwork is **about 11× cheaper**.
  - **Ranking:** the inherited ranking passes the preregistered check.

  Under the preregistered rule, v2 supports a search-efficiency claim. The caveats on that
  claim are under "Ranking audit" and "Efficiency".
- **Supporting tiny subnets costs accuracy.** Every v2 inherited subnet is about 0.5–1 point
  below the same width in v1, which never trained anything narrower than 128.
  - Weight-sharing penalty for 800×800 (independent minus inherited): **+0.67 test points**
    (95% CI 0.14 to 1.20). In v1 it was +0.45.
  - Biggest penalty: **32×800, +1.26 test points** (CI 0.21 to 2.30).
  - Seed 1 triggered the "largest subnet gap > 1 val point" warning (1.13).
- **Dormancy depends heavily on training.**
  - The better-trained full-width network (cosine decay, 89.20% test) has **41.5 ± 1.1%** of
    its neurons below 0.01 spikes/timestep. The original under-trained network has
    **61.5 ± 0.9%**: 20.1 points fewer (paired 95% CI −23.1 to −17.1).
  - The drop is mostly in layer 2: from 64% to 35%.
  - Even so, silencing all of them still costs at most 0.1 points.
- **Width-dependent dormancy persists, and weight sharing amplifies it.** The share of
  near-silent layer-2 neurons grows with width:
  - inherited from the supernetwork: 0% at 32, 15–19% at 128, 73% at 800;
  - trained independently: 1%, 10% and 35%.

  The 800×800 extracted from the supernetwork has 64% dormant neurons, against 41% for the
  same architecture trained alone.
- **Timing:** CPU load was about 22–24% throughout, mostly background apps (Spotify above
  all). This is "reasonably idle" at best. During a 45-minute episode the machine slowed
  down about 4.8×, and the runs affected are flagged below. The clean measurements agree with
  each other within 3%.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Widths per layer | {128, 256, 384, 512, 640, 800}: 36 subnets | {32, 64, 96, 128, 256, 512, 800}: 49 subnets |
| Supernetwork | trained from scratch | **new**, trained from scratch. The smallest sandwich subnet is 32×32; no v1 weights are used. |
| Independent controls per seed | 4 + selected | 8 (32², 64², 128², 256², 512², 800², 32×800, 800×32) + selected |
| Preregistration file, with its hash recorded | no | yes |
| Machine load recorded; robust timing phase; CPU inference latency | no | yes |
| Data, model, optimizer, schedule, epochs, sandwich rule, tolerance, cost metric, seeds, τ threshold | | identical |

## Training

Each seed ran 3,910 optimizer steps, with 15,640 subnet forward and 15,640 backward passes
(exactly 4 per step).

| Seed | Largest (800×800) val | Smallest (32×32) val | Time |
|---|---|---|---|
| 0 | 89.23% | 86.83% | 671 s |
| 1 | 88.50% | 86.57% | 668 s |
| 2 | 88.73% | 87.30% | 670 s |

Unlike v1 (650–869 s), the training times are steady.

## Search and selection (validation only)

The tolerance is 1.0 point below the largest inherited subnet's validation accuracy. There is
no SynOps budget, and the cost metric is synaptic operations. Both were preregistered and are
unchanged from v1.

| Seed | Largest val | Threshold | Feasible | Selected | Selected val | Synaptic ops | Parameters | Export check |
|---|---|---|---|---|---|---|---|---|
| 0 | 89.23% | 88.23% | 27 / 49 | 128×64 | 88.30% | 1.32M | 109k | logits and spikes identical |
| 1 | 88.50% | 87.50% | 34 / 49 | 96×32 | 87.60% | 0.97M | 79k | identical |
| 2 | 88.73% | 87.73% | 35 / 49 | 96×32 | 87.80% | 0.97M | 79k | identical |

The search took about 71 s per seed (49 candidates, including latency timing). The benchmark
phase refuses to run until the search is complete, and it ran only afterwards.

**The tolerance is relative to an understated reference.** The largest inherited subnet is
itself 0.8–1.1 val points below an independent 800×800. Relative to independent training,
the effective tolerance was therefore about 2 points. This follows from the preregistered
rule; it is not a deviation from it.

![v1 vs v2](results/fmnist_supernet_v2/plots/v1_vs_v2_acc_vs_synops.png)

## Benchmark

### Accuracy

Test accuracy is computed only for architectures that were already fixed.

| Widths | Independent val | Independent test | Inherited test | Penalty (test pts, 95% CI) | Synaptic ops (independent, test) | Parameters |
|---|---|---|---|---|---|---|
| 32×32 | 87.04 ± 0.75 | 86.39 ± 0.43 | 86.25 ± 0.20 | +0.14 [−1.35, +1.63] | 0.32M | 27k |
| 64×64 | 88.48 ± 0.50 | 87.70 ± 0.09 | 87.07 ± 0.36 | +0.63 [−0.48, +1.73] | 0.67M | 55k |
| 128×128 | 88.84 ± 0.19 | 88.24 ± 0.23 | 87.68 ± 0.29 | +0.56 [−0.06, +1.19] | 1.37M | 118k |
| 256×256 | 89.14 ± 0.12 | 88.71 ± 0.23 | 88.06 ± 0.17 | +0.65 [−0.13, +1.44] | 2.86M | 269k |
| 512×512 | 89.61 ± 0.05 | 89.04 ± 0.21 | 88.33 ± 0.22 | +0.71 [−0.35, +1.76] | 5.89M | 670k |
| 800×800 | 89.73 ± 0.30 | 89.20 ± 0.15 | 88.53 ± 0.09 | **+0.67 [+0.14, +1.20]** | 9.37M | 1,277k |
| 32×800 | 88.43 ± 0.36 | 87.72 ± 0.25 | 86.47 ± 0.20 | **+1.26 [+0.21, +2.30]** | 0.52M | 60k |
| 800×32 | 89.26 ± 0.11 | 88.60 ± 0.12 | 88.28 ± 0.32 | +0.32 [−0.77, +1.41] | 7.96M | 654k |
| Selected (per seed) | 88.27 / 88.77 / 88.07 | 88.34 / 87.83 / 87.93 | 87.61 / 87.64 / 86.88 | | 1.33M / 0.97M / 0.97M | 109k / 79k / 79k |
| Original full-width SNN (no LR decay) | 86.70 ± 1.59 | 86.61 ± 0.92 | | | 9.8M | 1,277k |

The penalty column is independent minus inherited, paired by seed. The independent controls
reproduce v1 closely: 128² gives 88.24 in both runs, and 800² gives 89.20 in both.

**Layer 2 can be much narrower than layer 1.** Independently trained:
- 800×32 (88.60%) beats 32×800 (87.72%) on test;
- 800×32 is within 0.6 points of 800×800.

The selection's preference for a narrow second layer matches this.

### Ranking audit (inherited vs independent validation accuracy)

| Seed | Kendall τ (primary, 9 architectures) | Spearman ρ | Concordant / discordant pairs | **Passes τ ≥ 0.5?** | τ, v1 architectures only (128², 256², 512², 800²) | τ, square only (6) |
|---|---|---|---|---|---|---|
| 0 | 0.80 | 0.91 | 31 / 3 | **Yes** | 1.00 | 0.97 |
| 1 | 0.65 | 0.84 | 29 / 6 | **Yes** | 0.67 | 0.87 |
| 2 | 0.70 | 0.84 | 30 / 5 | **Yes** | 0.00 | 0.60 |

v1 failed the same check: τ = 0.00, 0.67 and 0.33 over 4 architectures.

**How to read the pass:**
- **What it shows:** the inherited weights order coarse width differences correctly. 32 vs
  128 vs 800, and narrow layer 1 vs narrow layer 2, are all ordered correctly.
- **What it does not show:** reliable ranking among architectures within about 0.5 points of
  each other. The v1-architecture subset still gives τ = 0.00 on seed 2.
- **Why the bias doesn't break the ranking:** the inherited penalty is roughly uniform (about
  0.5–0.9 points) across most widths, so it shifts accuracies without reordering them much.
- **Where it does matter:** the exceptions are 32×800 (penalty 1.3) and 32×32 (penalty 0.1).
  Those are the architectures whose ranks move.

### Efficiency

**Measured full runs (seed 0, the clean seed):**

| | Value |
|---|---|
| Supernetwork training | 671 s |
| Search (49 candidates) | 71 s |
| **Supernetwork + search** | **741 s** |
| Independent training (9 measured) | 162–172 s each, mean 166 s |
| Supernetwork + search, in independent trainings | **4.5** |
| Training all 49 candidates independently (extrapolated) | 8,128 s (estimate) |

**Timing phase:** medians of 7 bursts of 50 steps, run after the benchmark at normal machine
speed.

| | Value |
|---|---|
| Standalone training step | 41.3–44.3 ms at every width; no width trend |
| Sandwich step (4 subnets) | 172 ms (range 167–176) = 4.05× a standalone step |
| Supernetwork training, estimated | 673 s (measured: 668–671 s) |
| Independent training, estimated | 162–173 s per width (measured, clean: 162–172 s) |
| **Supernetwork + search vs. all 49 independent trainings** | **741 s vs. ≈ 8,170 s: about 11×** |
| Evaluating the val split once (accuracy only) | 0.07 s |

**The efficiency claim is supported**, but it is a claim about this simulator and task:
- **Simulator:** independent training costs the same at every width on this GPU (it is limited
  by kernel launches), so the extrapolation is simple and the estimates agree with the
  measurements.
- **Dependence on grid size:** the supernetwork costs about 4 independent trainings and
  replaces 49. With 4 or fewer candidates it would not pay off.
- **What gets selected:** it was selected under an inherited-accuracy reference that runs about
  1 point low. An independently trained 800×32 or 512×512 would be more accurate, at higher
  cost.

### Inference latency

These are batch-1 latencies of this dense PyTorch simulator, not hardware estimates. Numbers
are medians of 200 forwards, with the 90th percentile in brackets.

| Widths | GPU batch-1 | CPU batch-1 | GPU throughput, ms/sample (batch 1000) | CPU throughput, ms/sample (batch 256) |
|---|---|---|---|---|
| 32×32 | 23.6 ms [27.2] | 9.8 ms [12.1] | 0.023 | 0.059 |
| 64×64 | 23.6 ms [27.8] | 11.5 ms [16.3] | 0.023 | 0.283 |
| 128×128 | 23.9 ms [27.9] | 12.2 ms [19.7] | 0.023 | 0.084 |
| 512×512 | 24.4 ms [28.7] | 13.0 ms [14.3] | 0.022 | 0.244 |
| 800×800 | 24.3 ms [31.1] | 13.5 ms [75.8] | 0.041 | 0.300 |

The table shows these rows of the timing phase; all 8 widths are in `results.json`
(`timing.inference`).

- **GPU latency does not separate the widths:** it is 25 timesteps × a handful of small
  kernels.
- **CPU separates them somewhat:** batch-1 is 9.8 vs 13.5 ms, and throughput is about 5×
  between 32² and 800².
- **Background load shows up:** some CPU tails are long (800×800 p90 75.8 ms; 256×256 p90 124
  ms, not shown). The medians are stable.
- **Synaptic operations remain the meaningful cost proxy.** They are a proxy, not an energy
  measurement.

### Machine load and the slowdown episode

**Load during the runs:**
- CPU load averaged 22–25% in every phase, with a p90 of about 26–30%.
- GPU utilisation averaged 24–34%.
- The busiest other processes were Spotify, the Epic Games overlay, Armoury Crate, the ASUS
  fan service and a tablet driver.
- All of this is recorded per phase in `system_load`.

**The slowdown episode:** between about 21:00 and 21:45 local time, the machine slowed down
about 4.8×.
- The GPU dropped to its P5 power state at 682 MHz.
- CPU-side latency tripled too.
- Overall CPU load stayed near 20%, so other programs competing for the CPU do not explain it.
  It looks like a power or throttling state.

**What it affected:**
- Seed 1: the 800×800, 32×800, 800×32 and 96×32 independent trainings (360–465 s), and seed
  1's inference timings (GPU about 70–95 ms).
- Seed 2: the 32×32, 64×64 and 128×128 independent trainings (505–797 s).

**What it did not affect:** accuracies and the timing phase.

**How the cost numbers handle it:** seed 1 and seed 2's per-seed cost ratios in `results.json`
(2.7 and 2.2 independent trainings) are inflated by the episode. This report quotes seed 0 and
the timing phase instead.

## Dormancy revisited

The three models share the 784-800-800-10 architecture, the seed and the data order. Firing
rates were measured on the 50k training split. The analysis was fixed in the preregistration;
the script is `vision/supernet_v2/dormancy_revisit.py`.

| | Original (no decay) | Cosine (independent 800×800) | Supernetwork 800×800 slice |
|---|---|---|---|
| Test accuracy | 86.61 ± 0.92 | 89.20 ± 0.15 | 88.53 ± 0.09 |
| Layer 1 below 0.01 | 59.0 ± 0.9% | 47.9 ± 0.3% | 54.9 ± 1.8% |
| Layer 2 below 0.01 | 64.1 ± 1.5% | **35.0 ± 2.6%** | **72.8 ± 0.7%** |
| Both layers below 0.01 | **61.5 ± 0.9%** | **41.5 ± 1.1%** | **63.8 ± 1.2%** |
| Exactly silent, layer 1 / layer 2 | 21.0% / 34.6% | 17.7% / 16.0% | 18.7% / 45.2% |
| Mean rate, layer 1 / layer 2 | 0.126 / 0.072 | 0.095 / 0.085 | 0.109 / 0.051 |
| Safe threshold (every seed) | 0.01 | 0.01 | 0.01 |

The safe threshold is the largest candidate whose joint ablation costs ≤ 0.5 val points.

**Joint ablation** (silencing both layers' low-rate neurons). Each cell is the change in val /
test accuracy in points, with the number of neurons silenced in brackets.

| Rate threshold | Original | Cosine | Supernetwork slice |
|---|---|---|---|
| 0.001 | 0.00 / 0.00 (801) | 0.00 / 0.00 (509) | +0.02 / −0.00 (850) |
| 0.01 | −0.07 / −0.06 (985) | −0.04 / −0.10 (663) | +0.04 / −0.06 (1,021) |
| 0.02 | −0.42 / −0.43 (1,054) | −0.96 / −0.74 (753) | −0.26 / −0.32 (1,097) |
| 0.05 | −4.02 / −3.75 (1,160) | −3.08 / −2.45 (932) | −1.59 / −1.42 (1,221) |

**Findings:**
- **Better training removes about a third of the dormant population.** The cosine network
  has 20 points fewer neurons below 0.01 (paired CI −23.1 to −17.1). Layer 2 changes most:
  from 64% to 35%.
- **The dormancy finding survives in weaker form.**
  - About 41% of the better-trained network can still be silenced for ≤ 0.1 points.
  - That is 663 of 1,600 neurons, against 985 in the original.
  - Its low-rate neurons matter more: silencing everything below 0.02 costs it about 1 point,
    against 0.4 for the original.
- **The dormant neurons are not the same ones.** Overlap of the below-0.01 sets between the
  original and the cosine network (seed 0, Jaccard) is 0.50 in layer 1 and 0.42 in layer 2.
  Dormancy is a property of a training run, not of particular neuron indices.
- **The supernetwork concentrates function in the first neurons.** Its 800×800 slice has the
  most dormant layer 2 (73%), even though its accuracy is between the other two.
  - Small subnets only ever use the first neurons of each layer.
  - So the low-index neurons get most of the updates, and high-index neurons remain
    near-silent.
  - Silencing them costs nothing, which is the nested structure the supernetwork is built to
    have.

### Width dependence

The table gives the share of neurons below 0.01 on validation, for layer 1 / layer 2, mean
over seeds. "Inherited" means taken from the v2 supernetwork.

| Widths | Inherited | Independent |
|---|---|---|
| 32×32 | 8% / 0% | 19% / 1% |
| 128×128 | 22% / 15% | 25% / 10% |
| 512×512 | 46% / 67% | 38% / 31% |
| 800×800 | 55% / 73% | 48% / 35% |
| 32×800 | 8% / 75% | 21% / 17% |
| 800×32 | 55% / 0% | 47% / 7% |

![dormancy vs width](results/fmnist_supernet_v2/plots/dormancy_vs_width.png)

**Width-dependent dormancy persists in independent training.**
- Layer 2 goes from 1% at width 32 to 35% at 800.
- Layer 1 goes from 19% to 48%.
- Wider networks leave a larger share of their neurons near-silent, without any weight
  sharing.

**The supernetwork amplifies the effect in layer 2,** to 73% at 800.

**Layer 2 is where the surplus is.**
- With a 32-wide layer 2, almost no layer-2 neuron is dormant.
- The selection prefers a 32-wide layer 2.

Both point the same way: on Fashion-MNIST the second layer needs very little width. Firing
rates and an accuracy-based search are separate methods, and here they agree.

Firing-rate histograms of the three models are in `plots/dormancy_firing_rates.png`.

## What passed, what did not

| Check | v1 | v2 |
|---|---|---|
| Largest subnet ≡ original SNN given its weights; extracted ≡ supernetwork | Passed | Passed (3/3 exports, logits and spikes identical) |
| 4 subnet passes per step, logged | Passed | Passed (15,640 per seed) |
| Validation-only selection; test refused by search; benchmark only after search | Passed | Passed (plus the new guard) |
| Rules fixed before training (hash recorded) | n/a | Passed |
| Selection inside the grid | **No** (128×128, the grid minimum) | Yes (128×64, 96×32) |
| Largest-subnet gap ≤ 1 val point | Passed | **Warning on seed 1** (1.13; 0.83 and 0.77 on the others) |
| Kendall τ ≥ 0.5 on every seed (preregistered) | **Failed** (0.00, 0.67, 0.33) | **Passed** (0.80, 0.65, 0.70) |
| Search-efficiency claim | Not made | **Supported** (about 11× cheaper than the full grid; ranking check passed), with the caveats above |
| Timing on an idle machine | No (heavy background load) | Partly: about 22% background CPU throughout, one 45-minute slowdown, flagged; timing phase clean |

## What this means for the other modalities

- **The general pipeline is the one v1 tested.** v2 added only optional features:
  - preregistration hashes;
  - load records;
  - the `timing` phase;
  - inference timing;
  - ranking subsets;
  - a guard that keeps the test split untouched until the search is done.

  The AG News and SHD configs run on it unchanged (`tests/test_adapters.py`).
- **Their configs are modality-specific:**

  | | Widths per layer | Tolerance | Time resolution |
  |---|---|---|---|
  | AG News | {32, …, 800} | 1 pt (10k val) | T = 25 |
  | SHD | {64, …, 800} | 2 pts (about 1.2k val) | T = 100 × 14 ms |

  Each has a preregistration template to fill in before training.
- **Lessons from v2:**
  1. Include small widths. That is what made the ranking check meaningful.
  2. Expect the tolerance to be relative to an understated largest subnet.
  3. Report the descriptive subset τ next to the primary one, so a pass driven by coarse
     width differences is visible.
  4. Close background apps and keep the machine on a performance power plan for timing.

## Not done (by design)

- No MoE routing.
- No iterative neuron recycling.
- No recursive controller.
- No final text or audio training.
