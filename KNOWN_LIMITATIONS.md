# Known limitations: weight-sharing supernetwork and architecture search

Read this before running or reporting the supernetwork experiments. Details and numbers are in
`vision/SUPERNET_REPORT.md` (v1) and `vision/SUPERNET_V2_REPORT.md` (v2).

## 1. Inherited weights understate accuracy

- **The bias.** An inherited-weight subnet is less accurate than the same architecture trained
  alone. On Fashion-MNIST v2, the penalty (independent minus inherited) is about 0.5–0.9 test
  points for most widths:
  - **+0.67 for 800×800** (95% CI 0.14 to 1.20);
  - **+1.26 for 32×800** (CI 0.21 to 2.30).
- **Supporting tiny subnets lowers everyone.** Including tiny subnets in the sandwich rule
  (32×32 in v2) lowers every inherited subnet by about 0.5–1 point compared with v1, whose
  smallest subnet was 128×128.
- **The selection tolerance is relative to the largest inherited subnet,** which is itself
  0.8–1.1 val points low. Against independent training, the effective tolerance is therefore
  closer to 2 points. Report test accuracy of the *independently trained* selected
  architecture, not only its inherited accuracy.
- **Ranking: coarse differences pass, near-ties do not.**
  - In v2, inherited-weight rankings are reliable for coarse width differences: Kendall τ =
    0.80, 0.65, 0.70.
  - They are not reliable among near-tied architectures: τ over v1's four architectures is
    1.00, 0.67, 0.00.
  - In v1, where all candidates were near-tied, the ranking check failed.
- **Nested structure inflates dormancy.** The supernetwork concentrates function in
  low-index neurons. Its 800×800 slice has 64% near-silent neurons, against 41% for an
  independently trained 800×800. Dormancy measured inside a supernetwork is not comparable to
  dormancy in a standalone network.

## 2. Configurations are modality-specific and must be fixed before training

- Widths, accuracy tolerance and time resolution differ per modality:

  | Config | Widths per layer | Tolerance | Time resolution |
  |---|---|---|---|
  | `vision/configs/fmnist_supernet_v2.json` | {32, 64, 96, 128, 256, 512, 800} | 1 pt | T = 25, static |
  | `text/configs/agnews_supernet.json` | {32, …, 800} | 1 pt (10k val) | T = 25, static |
  | `audio/configs/shd_supernet.json` | {64, …, 800} | 2 pts (about 1.2k val) | T = 100 × 14 ms, temporal |

- **Tolerance vs noise.** The tolerance should exceed validation noise for the split size
  (one standard error ≈ sqrt(p(1−p)/n)).
- **SHD epochs.** Set `supernet.epochs` to the Part 1 primary epochs before training.
- **Preregister first.** Fill in the preregistration file (`text/supernet_PREREGISTRATION.md`,
  `audio/supernet_PREREGISTRATION.md`) **before** `--phase train`. Its SHA-256 is recorded in
  `results.json`. Do not change the target, budget, widths or ranking threshold afterwards.
- **No transfer between datasets.** Results from one dataset say nothing about another. The
  AG News and SHD configs have only been run as tiny smoke tests (`tests/test_adapters.py`),
  never at full size.

## 3. Timings are noisy on this machine

- The dense simulator is limited by kernel launches. GPU step time and batch-1 latency are
  nearly independent of width (about 42 ms per standalone step, about 24 ms batch-1 for every
  width). Wall-clock time therefore barely separates architectures.
- Background applications kept CPU load at about 22–25% during the v1 and v2 runs, so neither
  ran on an idle machine.
- **v1:** identical independent trainings took 159–777 s.
- **v2:** a 45-minute slowdown episode (GPU stuck in a low-power state, about 4.8× slower)
  inflated some seed 1 and seed 2 timings. They are flagged in the report; accuracies are
  unaffected.
- **Which numbers to trust:** report the `timing` phase (medians of repeated short bursts) and
  clean per-seed runs. Each phase's `system_load` record shows whether a timing is trustworthy.
- For clean timings, close heavy background apps and use a performance power plan.

## 4. Synaptic operations are not energy

- `synops_per_sample` is an estimate of synaptic events:
  - input events × layer-1 width;
  - plus layer-1 spikes × layer-2 width;
  - plus layer-2 spikes × number of classes.
- It is a hardware-independent cost proxy computed from spike counts in a dense PyTorch
  simulation. **It is not a measurement of energy or of latency on neuromorphic hardware,**
  and no energy claims should be made from it.
- **Static vs temporal input.** For static input, each nonzero feature counts at every
  timestep. For temporal input, each input event counts once. Compare synaptic operations
  within a modality, not across modalities.

## 5. Scope and repository notes

- **Search-efficiency claim.** It is supported only for Fashion-MNIST v2 and only under the
  preregistered rule. The supernetwork plus search took about 4.5 independent trainings and
  replaced an estimated 49, roughly 11× cheaper. With a small candidate grid the supernetwork
  would not pay off.
- **Checkpoints are not in git** (`**/results/*/checkpoints/` is ignored; about 94 MB).
  - Rerun the config to regenerate them. Results files record the git commit, config,
    library versions and split manifests.
  - Selected subnets are kept in `results/*/exports/`, with their verification record.
  - `vision/supernet_v2/dormancy_revisit.py` needs the v2 checkpoints, so rerun the v2 config
    first on a fresh clone.
- **Selection evidence is thin.** Three seeds, and 9 independently trained architectures per
  seed: the ranking check is coarse.
- **Not implemented:** MoE routing, iterative neuron recycling, the recursive controller, and
  final text or audio training.
