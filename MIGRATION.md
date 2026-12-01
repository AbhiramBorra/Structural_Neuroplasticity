# Migration report: Fashion-MNIST code → shared multi-modality framework

The base is commit `1e54d99`, which produced `results.json`, `plots/` and `REPORT.md`.
The original Fashion-MNIST pipeline still runs with the same command (`python run.py --phase ...`
without `--config`). The new framework sits beside it and reuses the same core modules.

## Repository layout

```
run.py                    single entry point (shared protocol, aggregation, original study)
core/                     shared pipeline, identical for every modality
  model.py                SNN: static [B, F] or temporal [B, T, F] input
  masks.py                dormant partition, weight masks, Freezer, widen, exact-freeze test
  profiling.py            spikes, firing rates, margins, oracle routing, ablation, synaptic-op costs
  training.py             device, accuracy, batch samplers, residual training loop, firing check
  specialists.py          specialist setup (recycled / random / new) and gated / always-on metrics
  data.py                 Dataset / Split interface, split manifests, synthetic data, adapter registry
  protocol.py             the shared protocol (phases 0, 0b, 1) and stop conditions
  schema.py, reporting.py result schema, statistics, cross-modality table; plots
vision/                   adapter.py (Fashion-MNIST), configs/, manifests/, results/ (protocol v2 runs)
  fmnist_original/        the original Fashion-MNIST study: its code, REPORT.md, results.json,
                          plots/, artifacts/ (checkpoints), logs/
text/                     adapter.py (AG News), configs/, manifests/, results/, TEXT_HANDOFF.md
audio/                    adapter.py (SHD), configs/, manifests/, results/, AUDIO_HANDOFF.md
tests/                    regression, framework and adapter tests; configs/ (synthetic smoke configs)
data/                     downloaded datasets and caches (not versioned)
PROTOCOL.md, RESULTS_SCHEMA.md, MIGRATION.md, README.md
```

Each modality writes its shared-protocol results to its own folder, for example
`text/results/agnews_minilm_v1/`. All paths in configs are resolved against the repository
root, so commands work from any working directory.

## Where the original files went

The original files were moved with `git mv`, so their history is preserved. Their content is
unchanged except for import lines and paths.

| Original file | Now | Change |
|---|---|---|
| `model.py` | `core/model.py` | Configurable input width, output classes, hidden widths, beta, T (`SNN.from_config`, `SNN.config()`). New temporal input path `[B, T, F]`, one frame per timestep. Clear errors for a wrong T or rank. The static path, parameter names and buffer names are unchanged; the old checkpoints load as they are. |
| `masks.py` | `core/masks.py` | `widen()` passes the input width, classes and beta to the widened network. Before, it assumed 784 inputs, 10 classes and beta 0.9, which are Fashion-MNIST's values. |
| `profiling.py` | `core/profiling.py` | Unchanged |
| `train.py` | `core/training.py` (shared loops and samplers) + `vision/fmnist_original/fmnist_data.py` (Fashion-MNIST loading, split, original primary training) | Split by what is shared; function bodies unchanged |
| `phase1.py` | `core/specialists.py` (`setup`, `eval_split`, `predictions`, `metrics`, `latency_ms`) + `vision/fmnist_original/phase1.py` (the original Phase 1 experiment, which imports them) | Split by what is shared; function bodies unchanged |
| `followup.py`, `verify.py` | `vision/fmnist_original/` | Imports only |
| `run.py` (original pipeline) | `vision/fmnist_original/pipeline.py` | Imports and paths only; outputs now go to `vision/fmnist_original/` |
| `results.json`, `plots/`, `artifacts/`, `REPORT.md`, `*.log` | `vision/fmnist_original/` (logs in `logs/`) | Moved; contents byte-identical |
| — | `run.py` | New thin entry point: `--config`, `--aggregate`, or the original study |

`REPORT.md` is unchanged, so its file references still use the old flat layout (for example
`profiling.py`, now `core/profiling.py`). The commands it gives (`python run.py --phase ...`)
still work from the repository root.

## New files

| File | Purpose |
|---|---|
| `core/data.py` | Common dataset interface (`Dataset`, `Split`), split manifests, synthetic data, and a registry that finds each modality's adapter by name |
| `vision/adapter.py`, `text/adapter.py`, `audio/adapter.py` | Fashion-MNIST (same split as the original study), AG News (frozen MiniLM embeddings), SHD (binned spike trains) |
| `core/protocol.py` | The shared protocol: Phase 0 (primary), 0b (verification and safe set), 1 (four specialists); stop conditions |
| `core/schema.py`, `core/reporting.py` | Result schema, validation, paired statistics, decision rule, cross-modality table; plots |
| `<modality>/configs/*.json` | `vision/configs/fmnist_v2.json`, `text/configs/agnews_minilm.json`, `audio/configs/shd_T100.json`; `tests/configs/smoke_*.json` |
| `<modality>/manifests/*.json` | Split IDs and hashes, versioned with the code |
| `tests/` | Regression, framework and adapter tests, plus `regression_probe.py`; `pytest.ini` at the root |
| `PROTOCOL.md`, `RESULTS_SCHEMA.md`, `README.md` | Shared procedure, decision rules, result fields, layout overview |
| `text/TEXT_HANDOFF.md`, `audio/AUDIO_HANDOFF.md` | Teammate instructions |

## Compatibility checks

All run on this machine (RTX 3060, PyTorch 2.6.0+cu124, snnTorch 1.0.0).

| Check | How | Result |
|---|---|---|
| Original code vs refactored code, bit for bit | `tests/test_fmnist_regression.py`. `regression_probe.py` runs twice on CPU, once on the original flat-layout code extracted from `1e54d99` and once on the current `core/` + `vision/fmnist_original/` layout, for seeds 0–2. It compares data tensors, checkpoint loading, logits and spike counts with dormant neurons on and off, per-sample spikes, firing rates, dormant and weight masks, ablations, the setup of all five specialist variants, three training steps with freeze checks, metrics and synaptic-op costs. | **Passed: 0 mismatches.** A control asserts that the comparator does flag differences. |
| New Fashion-MNIST adapter vs the original split | Same test file | **Passed**: identical tensors for train, pool, val and test; `Split` indexing returns identical batches |
| Stored numbers reproduced | Recomputed on the GPU from the checkpoints with the refactored code: test and held-out accuracy, margin summary, dormancy tables, dormant counts at every threshold, full ablation record, original and pruned accuracy in `phase1` and `followup` | **Passed: exactly equal** to `results.json` for all 3 seeds |
| Relocated original pipeline | `vision/fmnist_original/pipeline.py` redraws the study's plots from the stored results | **Passed**: all 6 plots of the current plotting code are byte-identical to the stored PNGs |
| `results.json`, `plots/*.png`, checkpoints, `REPORT.md` unchanged after the move | Compared with the blobs at their old paths in `1e54d99`, and SHA-256 before vs after | **Passed**: all 18 files byte-identical |
| Static synthetic training and inference | `tests/test_framework.py::test_protocol_end_to_end[static]`: phases 0, 0b, 1, 2 seeds | Passed |
| Temporal synthetic training and inference | `test_protocol_end_to_end[temporal]` | Passed |
| Time axis and state resets | Input at a single frame triggers no spikes before that frame; reversing time changes the output; repeated calls and batch vs. single samples give identical spikes; a static input equals the same input repeated as a sequence | Passed |
| Frozen-primary invariance | Recycled and new-neuron specialists, static and temporal, with dormant neurons in both layers or in layer 2 only (as in the AG News pilot): freeze check after every step, primary logits bit-identical after training, gradients reach only specialist weights, specialist→active synapses stay zero | Passed (8 cases) |
| Adapters: shapes, labels, splits, manifests | `tests/test_adapters.py`: Fashion-MNIST, AG News, SHD. Includes a check of SHD binning against the raw HDF5 spike times and labels. | Passed |
| Schema aggregates all three modalities | 2-seed, 1-epoch runs of all three real configs on subsampled data, each validated against the schema, then combined into one table | Passed |
| Stop conditions and overrides | A forced kill-test failure stops after Phase 0; continuing needs `--force`, which is recorded | Passed |

The full suite, `pytest` with no arguments, ran **26 tests, all passing, in 12 minutes**
after the last code change. Test runtimes:

| Tests | Command | Runtime |
|---|---|---|
| Framework | `pytest tests/test_framework.py` | 40 s |
| Adapters and tiny runs | `pytest tests/test_adapters.py` | 3 min |
| Regression | `pytest -m regression` | 5.5 min, CPU-bound |

## Decisions taken during the refactor

- **Protocol v2 differs from the original Fashion-MNIST runs:**
  - 5 seeds instead of 3.
  - Cosine learning-rate decay for the primary, to reduce the seed-to-seed noise that
    limited the original study. This is a config entry: `"lr_schedule": "none"` restores
    the original behaviour.
  - Hard examples are mined from the training split, as in the follow-up.
  - Recycled vs. new neurons is crossed with hard vs. uniform sampling (4 configs; the
    `new_uniform` control is new).
  - Decisions use paired 95% CIs instead of the one-standard-deviation rule.
  - The random-neuron control is available (`random_hard`) but off by default.
- **Split manifests are stored in `manifests/`**, which is versioned, not under `data/`,
  which is ignored. That way teammates check against the same split IDs.
- **AG News:** 10,000 validation articles from the official train file. All-MiniLM-L6-v2
  has 3 numerically constant output dimensions; they are set to 0, not amplified by the
  standardization.
- **SHD:** binary 14 ms frames (T = 100 over 1.4 s). Validation is a class-stratified 15%
  of the official training file. The data is stored on the GPU as uint8 when it fits
  (about 0.7 GB); otherwise it is stored on CPU.
- **Pilots and smoke runs** can subsample splits with `dataset.subsample`. The subsampling
  is recorded in the config inside the results file.

## Unresolved issues

1. **Fashion-MNIST has not been run under protocol v2.** `configs/fmnist_v2.json` exists,
   but the original results used the older protocol. A like-for-like three-modality table
   needs this run (about 1.5–2 h on an RTX 3060). It was not launched, as instructed.
2. **The bit-exact regression is CPU-based and machine-specific.** The GPU check
   reproduces the stored numbers exactly on this machine. On other hardware the stored
   accuracies may differ in rare samples, because GPU kernels differ.
3. **Embeddings may not be bit-identical across GPUs.** AG News embeddings recomputed on
   another GPU or library version may differ in the last bits. The splits will still be
   identical, and `embedding_sha256` shows whether the embeddings match.
4. **SHD uses a feedforward network.** The framework has no recurrent connections; adding
   them would change the architecture for every modality, so it was left out. The pilot
   primary still reached 86% val / 73% test after 8 epochs. The 13-point gap comes from the
   two test speakers that never appear in the training file.
5. **Statistical power is low.** With 5 seeds the smallest attainable sign-flip p is 0.0625
   and CIs are wide; "inconclusive" is the expected outcome for effects under about one
   point. All 7 comparisons are reported, with no multiple-comparison correction; C1–C3
   are designated primary.
6. **Depth is fixed** at two hidden layers. Their widths are configurable; the number of
   layers is not, because the masking and new-neuron control assume exactly two.
7. **Out of scope:** the weight-sharing NAS system was not implemented, as requested.
8. **External downloads:** AG News and MiniLM come unauthenticated from the Hugging Face
   hub; SHD comes from zenkelab.org, with MD5 checksums verified against the server's
   `md5sums.txt`.
9. **The pilots point to modality differences that the 5-seed runs need to confirm.**
   - AG News: every dormant neuron is in layer 2, so the specialists there are a single
     layer.
   - SHD: the safe set was rate < 0.003 rather than < 0.01. Silencing all neurons below
     0.01 cost more than the 0.5-point budget.
   The pilots were 1-seed, short and written to a scratch folder; they are not results.
10. **Nothing has been committed or pushed.**

## Addition: weight-sharing supernetwork (after the restructure)

| File | Purpose |
|---|---|
| `core/supernet.py` | `SuperSNN`: maximum-width network with two hidden LIF layers; subnets are shared weight slices. Sandwich-rule training with exact pass counts, standalone training for controls, and `extract()` to a `core.model.SNN`. |
| `core/search.py` | Inherited-weight evaluation of every candidate (accuracy, CE, neurons, parameters, synaptic ops, low-rate share, latency, runtime); Pareto front; selection by target and budget; verified export; rank correlations |
| `core/supernet_protocol.py` | Phases train / search / benchmark, the `snn-supernet-results/1.0` schema and its aggregation |
| `vision/configs/fmnist_supernet.json`, `text/configs/agnews_supernet.json`, `audio/configs/shd_supernet.json` | Same search space and rules for each modality |
| `tests/test_supernet.py`, `tests/configs/smoke_supernet.json` | Equivalence, extraction, state isolation, BPTT, sandwich bookkeeping, selection, no test leakage, end-to-end |
| `vision/SUPERNET_REPORT.md` | Fashion-MNIST validation of the supernetwork |

Existing code changed only at the edges: `run.py` accepts the `train` / `search` / `benchmark`
phases for supernetwork configs, and `core/reporting.py` gained `plot_supernet`.
`core/model.py`, `core/masks.py`, the dormancy protocol and the original study are untouched. The supernetwork's largest subnet reproduces the
original Fashion-MNIST checkpoints' logits and spikes exactly when loaded with their weights
(`SuperSNN.from_snn`), on CPU and GPU.

## Supernetwork v2 addition (Fashion-MNIST)

All changes are additive; v1 results (`vision/results/fmnist_supernet_v1/`, `vision/SUPERNET_REPORT.md`)
and the original study are unchanged (the regression tests still pass byte-for-byte).

- `core/sysload.py` (new): CPU / GPU load sampling recorded with every supernetwork phase (`psutil`, optional).
- `core/search.py`: `latency_tensor` (GPU or CPU, with p10 / p90); `latency` now delegates to it (same fields, plus extras).
- `core/supernet_protocol.py`: optional `preregistration` hash, `benchmark.ranking_subsets`,
  `benchmark.inference_timing`, optional `timing` phase, and the benchmark now refuses to run before
  the search phase is complete. Configs without these keys behave as before.
- `run.py`: `--phase timing` for supernetwork configs.
- New: `vision/configs/fmnist_supernet_v2.json`, `vision/supernet_v2/` (preregistration, dormancy revisit,
  v1-v2 comparison), `vision/SUPERNET_V2_REPORT.md`, results in `vision/results/fmnist_supernet_v2/`.
- Text and audio supernetwork configs now have modality-specific widths, tolerances and preregistration
  templates (`text/supernet_PREREGISTRATION.md`, `audio/supernet_PREREGISTRATION.md`); neither has been run.
