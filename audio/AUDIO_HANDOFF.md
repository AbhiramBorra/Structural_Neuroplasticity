# Audio handoff: Spiking Heidelberg Digits

Two experiments, run in this order. **Part 1** is the dormancy and reallocation study
(below). **Part 2** is the weight-sharing supernetwork and architecture search (end of
this file).

You are running the dormant-neuron reallocation study on **audio**, using the shared
framework and protocol. The text teammate runs the same protocol on AG News
(`text/TEXT_HANDOFF.md`). Read `PROTOCOL.md` (repository root) first: it fixes the procedure, the decision rules
and the stop conditions. This file covers only what is specific to audio.

## Background: what Fashion-MNIST showed

Full details are in `vision/fmnist_original/REPORT.md`.

- About 61% of hidden neurons fired below 0.01 spikes/timestep, and silencing them cost
  under 0.2 points of accuracy.
- A specialist built from those recycled neurons improved accuracy by +1.8 points, but only
  once it was trained on hard examples mined from the full training split.
- Brand-new neurons with the same parameter count did just as well. Hard-example sampling
  was not reliably better than uniform sampling, and gating did not change accuracy.

The question for audio: **do these findings hold on another modality, and on an input that
actually changes over time?** In particular, does recycling dormant neurons beat adding the
same capacity (C2), and does hard-example focus help (C3)? Audio is the first experiment in
which the network sees a real sequence, so it is the most informative of the three.

## Your experiment

| | |
|---|---|
| Dataset | Spiking Heidelberg Digits (SHD): spoken digits 0–9 in English and German, 20 classes, 700 cochlea-model input channels |
| Source | `shd_train.h5.gz` and `shd_test.h5.gz` from https://zenkelab.org/datasets/ |
| Splits | Official train file, 8,156 samples, 10 speakers → 6,931 train + 1,225 val (class-stratified 15%, seed 1234). Official test file: 2,264 samples. |
| Encoding | Spike times in [0, 1.4) s binned into **T = 100 binary frames of 14 ms**, giving input `[B, 100, 700]`. No spike in either file falls outside the window (`*_dropped_spikes = 0` in the manifest). |
| Presentation | **Temporal**: one frame per timestep, in time order; the membrane state resets for every sample |
| Network | 700-800-800-20, feedforward (no recurrent connections), otherwise the shared defaults |
| Config | `audio/configs/shd_T100.json` (experiment name `shd_T100_v1`) |

**Unseen speakers in the test set.** 1,840 of the 2,264 test samples (81%) come from
speakers 4 and 5, who never appear in the training file. Validation samples come from
training speakers. Expect validation accuracy to be well above test accuracy (13 points in
the pilot). This does not invalidate selection on validation, but say so when you report.

## Setup

1. Install the environment. Get a CUDA build of PyTorch first if you have a GPU, from
   https://pytorch.org.

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv/Scripts/python -m pip install -r requirements.txt
   ```

2. Download SHD (169 MB) into `data/shd/`.

   ```bash
   mkdir -p data/shd && cd data/shd && curl -LO https://zenkelab.org/datasets/shd_train.h5.gz && curl -LO https://zenkelab.org/datasets/shd_test.h5.gz && curl -LO https://zenkelab.org/datasets/md5sums.txt
   ```

   Check the files against `md5sums.txt`. The expected MD5s are `d47c9825…` for
   `shd_train.h5.gz` and `3062a80e…` for `shd_test.h5.gz`. The adapter decompresses them on
   first use, which needs about 350 MB of disk.

3. Run the framework and adapter tests (about 4 minutes). The adapter test checks the
   binning against the raw spike times in the HDF5 file.

   ```bash
   .venv/Scripts/python -m pytest -m "not regression"
   ```

**Checking you have the same data.** Loading the dataset checks your splits against
`audio/manifests/shd_T100_tmax1.4_bin_random.json` and fails if they differ. Binning is
deterministic, so your input tensors will be identical to mine.

## Running

Run it all at once:

```bash
.venv/Scripts/python run.py --config audio/configs/shd_T100.json --phase all
```

Or phase by phase, checking the results file in between:

```bash
.venv/Scripts/python run.py --config audio/configs/shd_T100.json --phase 0
```

```bash
.venv/Scripts/python run.py --config audio/configs/shd_T100.json --phase 0b
```

```bash
.venv/Scripts/python run.py --config audio/configs/shd_T100.json --phase 1
```

Results go to `audio/results/shd_T100_v1/`. Seeds can be run separately and merged, but
run each phase for every seed before moving to the next one.

**Memory.** The whole dataset is kept on the GPU as uint8 (about 0.7 GB) when CUDA is
available. On a small GPU, set `"storage": "cpu"` in the dataset block. That changes speed
only, not results.

### Expected runtime (RTX 3060)

Measured in a 1-seed pilot and scaled to the full config:

| Step | Per seed | 5 seeds |
|---|---|---|
| Phase 0: primary, 40 epochs at 13.6 s/epoch, plus profiling | about 9.5 min | about 48 min |
| Phase 0b: ablations on 1.2k val + 2.3k test | about 45 s | about 4 min |
| Phase 1: 4 specialists × 30 epochs × 11 updates/epoch, at about 7 s/epoch including per-epoch evaluation | about 15 min | about 75 min |

The total is about 2.1 h. The step time is dominated by the 100-step simulation loop, not by
the amount of data.

### What the pilot showed (1 seed, 8 primary epochs, 2 specialist epochs; not a result)

- **Primary learning curve:** val accuracy 47% → 86% over 8 epochs, still rising. Test
  accuracy 72.8%. The feedforward network learns SHD reasonably well; the val-test gap is
  the unseen speakers.
- **Dormancy:** 37% of layer-1 and 23% of layer-2 neurons fire below 0.01. The kill-test
  passes.
- **Low rate is not dispensable here.** The safe set was rate < **0.003**, which is 265
  layer-1 and 160 layer-2 neurons, at a cost of 0.24 val points. Silencing everything
  below 0.01 cost more than the 0.5-point budget. This is the first sign that audio
  behaves differently from Fashion-MNIST; check whether it holds for all 5 seeds.
- **Specialist:** recycled_hard, after 2 epochs. Test accuracy was 72.5% for the pruned
  primary, 73.0% always on and 73.1% gated.

## Decisions already made (do not change)

- **Encoding:** binary 14 ms frames, T = 100, window 1.4 s, all 700 channels.
- **Validation:** class-stratified 15% of the training file, seed 1234. Never tune on test.
- **Shared protocol values:** everything in the "fixed" column of `PROTOCOL.md`.

## Decisions you own

Make these before the 5-seed run, in a pilot with a different experiment name (for example
`shd_T100_pilot`), using train and val only.

- **Primary epochs** (config: 40). The pilot was still improving at epoch 8. Run one seed
  for 40 epochs and look at the val curve in `per_seed.0.primary.history`.
  - If it has clearly plateaued by about epoch 25, you may reduce the epochs.
  - If it is still rising at 40, you may increase them.
  - Fix the number before starting seeds 0–4.
- **Speaker-held-out validation (optional).** `"val_mode": "speaker", "val_speakers": [...]`
  holds out whole training speakers, so validation behaves more like the test set.
  - The default random validation is larger and was used in the pilot.
  - If you switch, do it before the 5-seed run, use a new experiment name, and pick
    speakers with enough samples (for example 3 and 6: 1,169 samples together).
  - The manifest name changes automatically (`..._speaker.json`).
- **Specialist budget.** With 6,931 training samples, 30 epochs over the hard pool is only
  330 updates. Keep it for comparability with the other modalities. If the val curves in
  `learning_curves.png` are still rising at epoch 30, report that, and only then consider
  a separately named run with more epochs.

## Risks to watch

- **Seeds may differ in the safe set** (see the pilot). Phase 0b stops (S3) if fewer than 3
  seeds have a usable safe set. That is a result about audio, not a bug.
- **Feedforward architecture.** There are no recurrent connections, so the network must
  integrate time through the membrane leak alone. Results are about this architecture, not
  about the best SHD models, which are recurrent.
- **Synaptic-op counts** for temporal input count each input spike once (not once per
  timestep, as for static inputs). They are comparable across methods within audio, not as
  absolute numbers across modalities.
- **Any freeze-assertion failure** is a bug in the framework. Stop and report it.

## What to send back

1. `audio/results/shd_T100_v1/`: `results.json`, `plots/`. Checkpoints are optional,
   about 5 MB per seed.
2. The output of:

   ```bash
   .venv/Scripts/python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json
   ```

3. A short write-up. For C1–C6, give the outcome label, mean difference and 95% CI. Also
   report:
   - the per-seed safe thresholds and sizes;
   - the val-test gap;
   - any pilot, stop condition, warning, override or config change.

   Be explicit about what did *not* work.

## Checklist

- [ ] MD5 checksums match; `pytest -m "not regression"` passes on your machine
- [ ] Pilot: primary epochs fixed; validation mode confirmed
- [ ] Phase 0 for all 5 seeds; kill-test decision and warnings read
- [ ] Phase 0b for all 5 seeds; safe set per seed noted
- [ ] Phase 1 for all 5 seeds; `status.phases_completed == ["0","0b","1"]`
- [ ] `python -c "import json; from core import schema; print(schema.validate(json.load(open('audio/results/shd_T100_v1/results.json'))))"` prints `[]`
- [ ] Write-up states outcomes for C1–C6 and lists deviations

---

# Part 2: weight-sharing supernetwork and architecture search

This is the second experiment for your modality. It asks how much hidden width the task
actually needs. The procedure, selection rule and interpretation rules are in the
"Supernetwork protocol" section of `PROTOCOL.md`; the result fields are in
`RESULTS_SCHEMA.md`. The Fashion-MNIST run of exactly this protocol, and what it found, is in
`vision/SUPERNET_REPORT.md`. Read it first: it shows what a finished run looks like.

**What Fashion-MNIST found.**

- All 36 subnets came within 0.8 validation points of each other.
- Every seed selected the smallest candidate (128×128), at the edge of the grid.
- Inherited-weight rankings did not meet the pre-registered agreement bar (Kendall τ ≥ 0.5),
  so no search-efficiency claim was made.

**What changed since then (read before you start).**

- Your config now has **modality-specific** widths, accuracy tolerance and time resolution
  (table below), chosen so that the grid reaches small widths and the tolerance is larger than
  the validation noise for your split size.
- Fill in your preregistration file (`audio/supernet_PREREGISTRATION.md`) **before** `--phase train`. The run records
  its SHA-256, so the rules are provably fixed before any result is seen.
- New optional phase `--phase timing` (included in `--phase all`) measures step times as
  the median of short repeated bursts, with machine load recorded. Close heavy background apps
  (games, launchers, music streaming) before timing runs.
- Fashion-MNIST v2 (`vision/SUPERNET_V2_REPORT.md`, a smaller grid down to 32 and a wider
  ranking audit) is a separate experiment. **You do not need to wait for it.** The pipeline
  you run is the same one, tested end to end on your data in `tests/test_adapters.py`.

## Your configuration

| | |
|---|---|
| Config | `audio/configs/shd_supernet.json` (experiment `shd_supernet_v1`) |
| Preregistration | `audio/supernet_PREREGISTRATION.md` (fill in before training) |
| Network | 700-[≤800]-[≤800]-20 LIF supernetwork. Temporal input: **T = 100** binary frames of 14 ms, one per timestep (as in Part 1). Candidate widths **{64, 128, 256, 384, 512, 800}** per layer: 36 subnets. |
| Training | Sandwich rule (largest + smallest + 2 random subnets per step), Adam 1e-3 with cosine decay, batch 128, 40 epochs (set to your Part 1 primary epochs) |
| Search | All 36 subnets with inherited weights on **validation** (about 1,225 samples). Selected = the lowest synaptic-op subnet within **2.0 points** of the largest subnet's validation accuracy (one standard error ≈ 1.1 points at 80%, so 1 point would be inside the noise). |
| Benchmark | Inherited and independently trained 64², 256², 800², 64×800, 800×64 and the selected widths; ranking quality; inference latency (GPU and CPU); compute cost. Test accuracy is reported only here. |
| Seeds | 0, 1, 2 |

## Running

Run it all at once:

```bash
.venv/Scripts/python run.py --config audio/configs/shd_supernet.json --phase all
```

Or step by step:

```bash
.venv/Scripts/python run.py --config audio/configs/shd_supernet.json --phase train
```

```bash
.venv/Scripts/python run.py --config audio/configs/shd_supernet.json --phase search
```

```bash
.venv/Scripts/python run.py --config audio/configs/shd_supernet.json --phase benchmark
```

Results go to `audio/results/shd_supernet_v1/`: `results.json`, `plots/supernet_acc_vs_synops.png`, the selected
subnet in `exports/`, and checkpoints in `checkpoints/`.

**Expected runtime (RTX 3060).** These are estimates, scaled from the measured
Fashion-MNIST ratio (a sandwich step costs about 4 standalone steps) and from your
modality's measured epoch time:

| Step | Per seed | 3 seeds |
|---|---|---|
| Supernetwork training | about 37 min (40 epochs × about 55 s) | about 1.9 h |
| Search (36 candidates on validation) | about 3 min | |
| Benchmark (5–6 independent trainings) | about 45–55 min (5 × 40 epochs × 13.6 s, + selected) | about 2.5 h |

## Rules specific to this experiment

- **Do not change the target, budget or candidate widths once training has started** (they are fixed in your preregistration file), and never after looking at test numbers.
  If you want a different target (for example an absolute accuracy, or a synaptic-op
  budget), set it in the config before the search phase. Everything is recorded in the
  results file.
- **Selection uses validation only.** The search code refuses the test split. Test accuracy
  appears only in the benchmark, for architectures that were already chosen.
- **Search efficiency claims need both conditions** in `PROTOCOL.md`: lower cost than the
  independent trainings it replaces, *and* inherited-weight rankings that agree with
  independent training (Kendall τ ≥ 0.5 on every seed). Report τ per seed; with 5
  architectures per seed it is a coarse check.
- **Report the weight-sharing penalty** (independent minus inherited accuracy, same widths,
  paired by seed), especially for the small subnets.
- The `dormancy_protocol_primary` reference is evaluated only if Part 1's checkpoints exist
  at the path in the config. Otherwise it is skipped.

## Modality-specific notes

- **Match the epochs to Part 1.** Set `supernet.epochs` to the number of primary epochs you
  fixed in the Part 1 pilot (config default 40) *before* training, so the largest subnet
  and the independent 800×800 get the same number of updates as the Part 1 primary.
- **Unseen test speakers** (Part 1): validation accuracy will be well above test accuracy for
  every subnet. Selection is still on validation. Report the gap per architecture: if small
  subnets lose more on test than large ones, that matters for the "surplus capacity"
  interpretation.
- **Synaptic ops** count each input spike once (temporal input). Compare them within audio,
  not with the other modalities.

## What to send back (Part 2)

1. `audio/results/shd_supernet_v1/`: `results.json`, `plots/`, `exports/`. Checkpoints are optional.
2. In the write-up:
   - selected widths per seed, with accuracy and cost relative to the largest subnet;
   - the weight-sharing penalty;
   - Kendall τ and Spearman ρ per seed;
   - supernetwork + search cost against independent training;
   - any warnings.
   Compare with `vision/SUPERNET_REPORT.md`.
