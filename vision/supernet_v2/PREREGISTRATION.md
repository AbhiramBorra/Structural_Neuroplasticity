# Fashion-MNIST supernetwork v2: preregistration

Written on 2026-11-28, **before** the v2 supernetwork was trained or any v2 candidate was evaluated. The
v2 run records this file's SHA-256 in `vision/results/fmnist_supernet_v2/results.json`
(`experiment.preregistration`). If this file changes after that, the hash will no longer match.

Config: `vision/configs/fmnist_supernet_v2.json`. v1 (`vision/results/fmnist_supernet_v1/`,
`vision/SUPERNET_REPORT.md`) is kept unchanged, including its failed ranking check.

## What changes from v1

| | v1 | v2 |
|---|---|---|
| Candidate widths per layer | {128, 256, 384, 512, 640, 800} (36 subnets) | {32, 64, 96, 128, 256, 512, 800} (49 subnets) |
| Smallest subnet trained by the sandwich rule | 128×128 | 32×32 |
| Supernetwork | trained from scratch | a **new** supernetwork, trained from scratch. Smaller slices of the v1 supernetwork are not used. |
| Independently trained controls | 128², 256², 512², 800² (+ selected) | 32², 64², 128², 256², 512², 800², 32×800, 800×32 (+ selected if different) |

Everything else is identical to v1: data split (50k train / 3k val / 10k test, 7k pool
unused), 784-[≤800]-[≤800]-10 LIF, T = 25, beta 0.9, sandwich rule (largest + smallest + 2
random), Adam 1e-3 with per-step cosine decay, batch 128, 10 epochs, seeds 0, 1, 2. The
independent controls use the same optimizer, schedule, epochs, data order and seed.

## Fixed selection rule (not to be changed after seeing results)

- **Selection split:** validation (3,000 samples) only. The search code refuses the test split,
  and the benchmark phase refuses to run until the search phase is complete. Test accuracy is
  computed only for architectures that are already fixed.
- **Accuracy tolerance:** a candidate is feasible if its inherited-weight validation accuracy is
  at least the largest subnet's (800×800) inherited validation accuracy minus **1.0 point**. No
  absolute accuracy target.
- **Compute constraint:** no SynOps or parameter budget (as in v1). Among feasible candidates, the
  one with the **lowest estimated synaptic operations per sample** on validation is selected.
- **Cost metric:** synaptic operations = input events × layer-1 width + layer-1 spikes × layer-2
  width + layer-2 spikes × 10 classes. This is a proxy, not an energy measurement.

## Ranking audit: the preregistered check

- **Primary check (unchanged from v1):** Kendall τ-b between inherited-weight and independently
  trained **validation** accuracy must be **≥ 0.5 on every seed**. It is computed over all
  independently trained architectures of that seed: the 8 listed above, plus the selected
  architecture if it is not among them.
- The check passes or fails as computed. The threshold, the architecture set and the accuracy
  measure are not changed after seeing results.
- **Secondary, descriptive only:** τ over the v1 architectures (128², 256², 512², 800²) for a
  like-for-like comparison with v1, and τ over the six square architectures. These do not replace
  the primary check.
- **Paired accuracy differences:** independent minus inherited accuracy, on validation and test,
  per architecture, paired by seed, with mean, std and a 95% t-interval.

## Dormancy revisit (analysis fixed in advance)

- **Models:** for each seed, (a) the original under-trained primary
  (`vision/fmnist_original/artifacts/primary_seed{S}.pt`, no LR decay), (b) the v2 independently
  trained 800×800 (cosine decay), and (c) the 800×800 subnet extracted from the v2 supernetwork.
- **Firing rates:** measured on the 50k training split, spikes per neuron per timestep, as in the
  original study.
- **Dormancy counts:** at rate thresholds 0, 0.001, 0.01 and 0.05.
- **Joint ablation:** silence the neurons below each threshold in {0, 0.001, 0.003, 0.01, 0.02,
  0.05}, in layer 1 only, layer 2 only and both layers, in the trained network. Report the change in
  validation and test accuracy and the prediction flip rate. The safe threshold is the largest of
  {0, 0.001, 0.003, 0.01} whose joint ablation costs at most 0.5 validation points. This is the
  same rule as `vision/configs/fmnist_v2.json`.
- **Comparisons:** Jaccard overlap of the dormant sets between (a) and (b). Share of low-rate
  neurons (below 0.01 on validation) as a function of width, for inherited subnets in the v2
  supernetwork and for the independently trained controls.

## Efficiency benchmark

- **Measured:** per-seed supernetwork training time, search time, and each independent training,
  with CPU and GPU load sampled throughout.
- **Robust timing phase:** median of 7 bursts of 50 optimizer steps for standalone and sandwich
  steps, at each benchmarked width; validation evaluation time; inference latency (batch 1,
  median of 200 single-sample forwards) on GPU and CPU; throughput.
- **Estimates:** costs derived from the medians, labelled as estimates.
- **Efficiency claim:** made only if the supernetwork training plus search costs less than
  independently training the candidates it replaces, **and** the primary ranking check passes.
