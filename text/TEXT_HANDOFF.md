# Text handoff: AG News with frozen sentence embeddings

Two experiments, run in this order. **Part 1** is the dormancy and reallocation study
(below). **Part 2** is the weight-sharing supernetwork and architecture search (end of
this file).

You are running the dormant-neuron reallocation study on **text**, using the shared
framework and protocol. The audio teammate runs the same protocol on Spiking Heidelberg
Digits (`audio/AUDIO_HANDOFF.md`). Read `PROTOCOL.md` (repository root) first: it fixes the procedure, the decision
rules and the stop conditions. This file covers only what is specific to text.

## Background: what Fashion-MNIST showed

Full details are in `vision/fmnist_original/REPORT.md`.

- About 61% of hidden neurons fired below 0.01 spikes/timestep, and silencing them cost
  under 0.2 points of accuracy.
- A specialist built from those recycled neurons improved accuracy by +1.8 points, but only
  once it was trained on hard examples mined from the full training split.
- Brand-new neurons with the same parameter count did just as well. Hard-example sampling
  was not reliably better than uniform sampling, and gating did not change accuracy.

The question for text: **do these findings hold on another modality?** In particular, does
recycling dormant neurons beat adding the same capacity (comparison C2), and does
hard-example focus help (C3)?

## Your experiment

| | |
|---|---|
| Dataset | AG News: 4 classes (World, Sports, Business, Sci/Tech) |
| Splits | Official train file, 120,000 articles → 110,000 train + 10,000 val (seed 1234); official test, 7,600 (1,900 per class) |
| Input | One frozen `sentence-transformers/all-MiniLM-L6-v2` embedding per article (384 values) |
| Preprocessing | Standardized with training-split statistics. 3 MiniLM dimensions (127, 223, 319) are numerically constant and are set to 0. |
| Presentation | **Static**: the same vector at each of T = 25 timesteps, exactly like a Fashion-MNIST image |
| Network | 384-800-800-4, otherwise the shared defaults |
| Config | `text/configs/agnews_minilm.json` (experiment name `agnews_minilm_v1`) |

**How to describe the result.** The SNN never sees words or word order: it sees one
embedding vector per article, and the frozen transformer encoder does most of the language
work. Report it as "text via frozen sentence embeddings", not as spiking language modeling.
A token-by-token version would need a recurrent network, which is outside this framework.

## Setup

1. Install the environment. Get a CUDA build of PyTorch first if you have a GPU, from
   https://pytorch.org.

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv/Scripts/python -m pip install -r requirements.txt
   ```

2. Build the embedding cache. This downloads AG News and MiniLM from the Hugging Face hub
   (about 120 MB) and writes `data/ag_news/emb_*.pt` (197 MB). It took 2 minutes on an
   RTX 3060.

   ```bash
   .venv/Scripts/python -c "from text.adapter import ag_news; ag_news('cuda')"
   ```

3. Run the framework and adapter tests (about 4 minutes):

   ```bash
   .venv/Scripts/python -m pytest -m "not regression"
   ```

**Checking you have the same data.** Loading the dataset checks your splits against
`text/manifests/ag_news.json` and fails if they differ. Embedding values can differ in the last
bits on a different GPU or library version. Compare `dataset_manifest.provenance.embedding_sha256`
in your results file with the value in `text/manifests/ag_news.json`. If they differ, say so in
your report; the splits are still identical.

## Running

Run it all at once:

```bash
.venv/Scripts/python run.py --config text/configs/agnews_minilm.json --phase all
```

Or phase by phase, checking the results file in between:

```bash
.venv/Scripts/python run.py --config text/configs/agnews_minilm.json --phase 0
```

```bash
.venv/Scripts/python run.py --config text/configs/agnews_minilm.json --phase 0b
```

```bash
.venv/Scripts/python run.py --config text/configs/agnews_minilm.json --phase 1
```

Results go to `text/results/agnews_minilm_v1/`. Seeds can be run separately and merged,
for example `--seeds 0 1` today and `--seeds 2 3 4` tomorrow. Run each phase for every seed
before moving to the next phase, because the stop conditions are evaluated over all seeds
present.

### Expected runtime (RTX 3060)

Measured in a 1-seed pilot and scaled to the full config:

| Step | Per seed | 5 seeds |
|---|---|---|
| Phase 0: primary, 10 epochs at 38 s/epoch, plus profiling | about 7 min | about 35 min |
| Phase 0b: ablations on 10k val + 7.6k test | about 25 s | about 2 min |
| Phase 1: 4 specialists × 30 epochs × 172 updates/epoch, at about 8.5 s/epoch including per-epoch evaluation | about 18 min | about 1.5 h |

The total is about 2.2 h. On a smaller GPU, `dataset.max_train` subsamples the training
split, but that is a protocol change: use a new experiment name and report it.

### What the pilot showed (1 seed, 2 primary epochs, 2 specialist epochs; not a result)

- Primary: val accuracy 92.4%, test 92.1%.
- **Dormant neurons are all in layer 2:** 0% of layer-1 and 64% of layer-2 neurons fire
  below 0.01. The dense, standardized input drives every layer-1 neuron. The kill-test
  still passes: 32% dormant overall, oracle gain 5.3 points at 20% routed.
- **Safe set:** rate < 0.01, which is 0 layer-1 and 510 layer-2 neurons. Silencing them
  cost 0.05 points of val accuracy.
- **Specialist:** recycled_hard, after 2 epochs. Test accuracy was 92.0% for the pruned
  primary, 91.9% always on and 92.0% gated.
- **Expect specialists made of layer-2 neurons only.** That is allowed: they read from the
  frozen layer-1 features. Mention it, because it makes the text specialist structurally
  different from the Fashion-MNIST one, which recycled neurons in both layers.

## Decisions already made (do not change)

- **Encoder and its use:** MiniLM-L6-v2, frozen, one embedding per article, standardized.
  Switching encoders is a different experiment.
- **Validation:** 10,000 samples from the official train file. Never tune on test.
- **Shared protocol values:** T = 25 and everything in the "fixed" column of `PROTOCOL.md`.

## Decisions you own

Make these before the 5-seed run, in a pilot with a different experiment name, using
train and val only:

- **Primary epochs** (default 10). The pilot was at 92.4% val after 2 epochs. If val
  accuracy has plateaued earlier, keep 10 anyway, so the number of updates stays comparable
  across modalities.
- **What to do if a stop condition fires.** Report it. Do not loosen the thresholds to get
  past it. If you use `--force` to look further, it is recorded and must be reported.

## Risks to watch

- **Low headroom:** with about 92% primary accuracy there are few errors to fix, so effects
  will be small. With 5 seeds, an outcome of "inconclusive" is likely, and is a legitimate
  answer.
- **Unusual dormancy pattern:** dormancy may differ between seeds (Phase 0b reports
  per-seed safe sets). If fewer than 3 seeds have a usable safe set, Phase 0b stops (S3).
  That is a result about text, not a bug.
- **Any freeze-assertion failure** is a bug in the framework. Stop and report it.

## What to send back

1. `text/results/agnews_minilm_v1/`: `results.json`, `plots/`. Checkpoints are optional,
   about 4 MB per seed.
2. The output of:

   ```bash
   .venv/Scripts/python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json
   ```

3. A short write-up. For C1–C6, give the outcome label, mean difference and 95% CI. Also
   report the per-seed safe sets, any stop condition, warning or override, and any pilot or
   config change. Be explicit about what did *not* work.

## Checklist

- [ ] `pytest -m "not regression"` passes on your machine
- [ ] Phase 0 for all 5 seeds; kill-test decision and warnings read
- [ ] Phase 0b for all 5 seeds; safe set per seed noted
- [ ] Phase 1 for all 5 seeds; `status.phases_completed == ["0","0b","1"]`
- [ ] `python -c "import json; from core import schema; print(schema.validate(json.load(open('text/results/agnews_minilm_v1/results.json'))))"` prints `[]`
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
- Fill in your preregistration file (`text/supernet_PREREGISTRATION.md`) **before** `--phase train`. The run records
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
| Config | `text/configs/agnews_supernet.json` (experiment `agnews_supernet_v1`) |
| Preregistration | `text/supernet_PREREGISTRATION.md` (fill in before training) |
| Network | 384-[≤800]-[≤800]-4 LIF supernetwork. Static input repeated for **T = 25** timesteps (as in Part 1). Candidate widths **{32, 64, 128, 256, 512, 800}** per layer: 36 subnets. |
| Training | Sandwich rule (largest + smallest + 2 random subnets per step), Adam 1e-3 with cosine decay, batch 128, 10 epochs |
| Search | All 36 subnets with inherited weights on **validation** (10k samples). Selected = the lowest synaptic-op subnet within **1.0 point** of the largest subnet's validation accuracy (one standard error ≈ 0.27 points). |
| Benchmark | Inherited and independently trained 32², 128², 512², 800², 32×800, 800×32 and the selected widths; ranking quality; inference latency (GPU and CPU); compute cost. Test accuracy is reported only here. |
| Seeds | 0, 1, 2 |

## Running

Run it all at once:

```bash
.venv/Scripts/python run.py --config text/configs/agnews_supernet.json --phase all
```

Or step by step:

```bash
.venv/Scripts/python run.py --config text/configs/agnews_supernet.json --phase train
```

```bash
.venv/Scripts/python run.py --config text/configs/agnews_supernet.json --phase search
```

```bash
.venv/Scripts/python run.py --config text/configs/agnews_supernet.json --phase benchmark
```

Results go to `text/results/agnews_supernet_v1/`: `results.json`, `plots/supernet_acc_vs_synops.png`, the selected
subnet in `exports/`, and checkpoints in `checkpoints/`.

**Expected runtime (RTX 3060).** These are estimates, scaled from the measured
Fashion-MNIST ratio (a sandwich step costs about 4 standalone steps) and from your
modality's measured epoch time:

| Step | Per seed | 3 seeds |
|---|---|---|
| Supernetwork training | about 25 min (10 epochs × about 150 s) | about 1.3 h |
| Search (36 candidates on validation) | about 2 min | |
| Benchmark (6–7 independent trainings) | about 40 min (6 × 10 epochs × 38 s) | about 2 h |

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

- **Layer 1 may never be the bottleneck.** In the Part 1 pilot every layer-1 neuron was
  active and the dormant neurons were all in layer 2. Look at whether the search prefers
  narrow layer 2 with wide layer 1, and compare this with your dormancy findings.
- **Narrow accuracy range:** with about 92% primary accuracy, the "within 1 point" target may
  admit very small subnets. Read the selection together with the Pareto front, not alone.

## What to send back (Part 2)

1. `text/results/agnews_supernet_v1/`: `results.json`, `plots/`, `exports/`. Checkpoints are optional.
2. In the write-up:
   - selected widths per seed, with accuracy and cost relative to the largest subnet;
   - the weight-sharing penalty;
   - Kendall τ and Spearman ρ per seed;
   - supernetwork + search cost against independent training;
   - any warnings.
   Compare with `vision/SUPERNET_REPORT.md`.
