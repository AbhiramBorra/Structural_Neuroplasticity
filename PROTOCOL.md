# Shared experimental protocol (v2)

This is the protocol every modality follows (image, text, audio). It is implemented in
`core/protocol.py` and is the same for everyone; only the experiment config
(`<modality>/configs/*.json`) differs between modalities. The original Fashion-MNIST study
(`vision/fmnist_original/REPORT.md`, `vision/fmnist_original/results.json`)
used earlier versions of this protocol and is not changed by it.

Run an experiment with:

```bash
python run.py --config text/configs/agnews_minilm.json --phase all
```

Phases can also be run one at a time (`--phase 0`, `0b`, `1`) and for a subset of seeds
(`--seeds 0 1`); results for each seed are merged into the same results file.

## What is fixed and what is configurable

| Fixed by the protocol (do not change per modality) | Set in the config (per modality) |
|---|---|
| Two hidden LIF layers, beta 0.9, fast-sigmoid surrogate, non-spiking leaky readout averaged over T | Input width, number of classes (from the dataset) |
| Static inputs repeated at every timestep; temporal inputs one frame per timestep | Timesteps T and the input encoding |
| Dormant = mean firing rate below 0.01 spikes/timestep on the training split | Primary epochs (chosen in a pilot, see below) |
| Safe set, kill-test, stop conditions, decision rule (below) | Evaluation batch size, data paths |
| Hard pool = lowest-margin 20% of the training split; 50/50 hard/ordinary batches | |
| Four specialist configurations with identical budgets | |
| Selection on validation only; one test evaluation per specialist | |

Hidden widths (800, 800), Adam with learning rate 1e-3 and cosine decay, and the specialist
budget (30 epochs over the hard pool, batch 256) are config entries, but keep the shared
values unless a pilot shows they cannot work for your modality. If you change one, record
why in your report.

## Data splits

- **train**: used to train the primary, measure firing rates, and mine hard examples.
- **val**: taken from the official training file, never trained on. Used for every choice:
  the kill-test, the safe dormant set, the specialist checkpoint, the routing threshold and
  the residual strength.
- **test**: the official test file. Evaluated once per specialist after every choice is
  made. Never used for a decision.

Split membership is stored in `<modality>/manifests/<dataset>.json` (sample IDs and a SHA-256 per
split). Loading a dataset checks the rebuilt split against that file, so everyone uses
exactly the same samples.

## Seeds

Five paired seeds: 0, 1, 2, 3, 4. A seed fixes the primary network's initialization and
batch order. All four specialists of a seed share that seed's primary, so methods are
compared by per-seed differences.

## Phase 0: primary diagnostics

For each seed:

1. Train the primary network on train.
2. Measure firing rates on the full train split: total spikes ÷ (samples × T), with
   membrane state reset for every sample.
3. Count dormant neurons at rates 0, 0.001, 0.01 and 0.05 spikes/timestep.
4. On val and test, record accuracy, the top-2 margin distributions for correct and wrong
   predictions, the oracle-routing curve, and the share of errors that fall in the
   lowest-margin 20%.

**Kill-test** (decided on train firing rates and val margins, averaged over seeds): stop if
fewer than 10% of hidden neurons are dormant, or if oracle routing of the lowest-margin 20%
of val gains less than 0.5 accuracy points.

## Phase 0b: verification and safe set

For each seed:

1. Check that batched and one-sample-at-a-time evaluation give the same spike counts.
2. Measure the overlap (Jaccard) between the dormant sets found on train and on val.
3. Silence the neurons below each rate threshold (0, 0.001, 0.003, 0.01, 0.02, 0.05),
   layer 1 only, layer 2 only, and both, and measure the change in val and test accuracy.
4. **Safe set** = the largest dormant set (threshold 0, 0.001, 0.003 or 0.01) whose joint
   removal costs at most 0.5 points of *val* accuracy.

The specialist is built only from this safe set, never automatically from every neuron
below 0.01. A seed whose safe set has no layer-2 neurons cannot have a specialist (nothing
would reach the output), and is skipped.

## Phase 1: specialists

For each seed with a usable safe set, four configurations are trained from the same seed:

| Config | Specialist neurons | Training batches |
|---|---|---|
| `recycled_hard` | the safe dormant set, re-initialized | 50% hard + 50% ordinary from train |
| `recycled_uniform` | the safe dormant set, re-initialized | uniform from train |
| `new_hard` | the same number of brand-new neurons added to the intact primary | 50% hard + 50% ordinary from train |
| `new_uniform` | the same, brand-new neurons | uniform from train |

All four have the same number of trainable weights, the same batch size and the same
number of updates. Details:

- **Hard examples** are the lowest-margin 20% of the training split under that
  configuration's own frozen primary.
- **Freezing:** the primary is frozen exactly, using per-weight masks. Gradients of frozen
  weights are zeroed before every Adam step and frozen values restored after it.
  Specialist→active synapses are zero and stay zero.
- **Freeze checks:** after every epoch, the primary's logits and active-neuron spikes must
  be bit-identical to the untouched network, or the run aborts.
- **Checkpoint:** every run trains all epochs and evaluates on val after each one. The
  checkpoint kept is the epoch with the best val accuracy of the gated system.
- **Routing threshold τ and residual strength α** (final logits = primary + α ×
  specialist contribution) are then chosen on val.
- **Test evaluation:** each specialist is evaluated once on test, in four modes: primary
  only, specialist always on, margin-gated, and random routing at the same routed fraction.

## Statistics and decision rule

For each pre-registered comparison, the per-seed differences A − B (test accuracy, points)
are summarized by their mean, standard deviation, standard error, a 95% t-interval, the
number of seeds pointing each way, and an exact sign-flip permutation p-value. With 5 seeds
the smallest possible two-sided p is 0.0625, so p is descriptive only. Exceeding one
standard deviation is **not** used as a test.

Each comparison is classified as:

| Outcome | Rule |
|---|---|
| supported | the 95% CI lies entirely above 0, and at most one seed points the other way (none if fewer than 4 seeds) |
| contradicted | the mirror image: the CI lies entirely below 0 |
| equivalent | the 95% CI lies entirely inside ±0.25 points |
| inconclusive | anything else |

The pre-registered comparisons (`schema.COMPARISONS`):

| ID | A − B | Question |
|---|---|---|
| C1 | recycled_hard gated − its pruned primary | Does the specialist help at all? |
| C2 | recycled_hard gated − new_hard gated | Is recycling better than adding the same capacity? |
| C2b | as C2, always on | |
| C3 | recycled_hard − recycled_uniform (gated) | Does hard-example focus help? |
| C4 | new_hard − new_uniform (gated) | Same question, for new neurons |
| C5 | recycled_hard gated − always on | Does gating change accuracy? |
| C6 | new_hard gated − its full primary | Does added capacity help? |

All comparisons are reported; there is no multiple-comparison correction, so treat C1–C3
as the primary questions and the rest as context.

### Negative outcomes (state them as results, not failures)

- **The specialist does not help:** C1 is not "supported".
- **No advantage for recycling over new capacity:** C2 is "equivalent", "inconclusive" or
  "contradicted". This was the Fashion-MNIST finding.
- **No advantage for hard-example focus:** C3 is not "supported". This was also the
  Fashion-MNIST finding.
- **Gating buys no accuracy:** C5 is "equivalent" or "inconclusive". Gating may still save
  synaptic operations, so report both.

## Stop conditions

These are enforced automatically and recorded in `status.stopped` in the results file.

| # | Condition | Checked after | What happens |
|---|---|---|---|
| S1 | Mean val accuracy below chance + 10 points | Phase 0 | Stop. This is a setup problem: fix it in a pilot (see below). |
| S2 | Kill-test fails | Phase 0 | Stop and report. This is a valid result. |
| S3 | Fewer than 3 seeds have a usable safe set | Phase 0b | Stop and report. Low firing rate does not mean "removable" here. |
| S4 | A freeze assertion fails | any time | The run aborts with an error. This is a bug, not a result: report it. |
| W1 | Primary val accuracy std > 1 point across seeds | Phase 0 | Warning only; carry on, but discuss it. |

`--force` continues past S1–S3. Every override is written to `status.overrides`, and any
result obtained that way must be reported as such.

## Pilots and tuning

Before the 5-seed run you may run pilots to set modality-specific settings: primary epochs,
T and the encoding parameters. Pilots must use a different experiment name (for example
`<name>_pilot`), may use only train and val, and should be mentioned in your report.

Once the 5-seed run starts, the config is frozen. If the config in an existing results file
changes, a warning is recorded in that file. A real change of plan means a new experiment
name.

---

# Supernetwork protocol (weight sharing and architecture search)

This second experiment type asks which hidden widths a task actually needs. The capacity a
task does not need is the surplus that later work could repurpose into routers or
specialist subnetworks. Configs have `"experiment_type": "supernet"`
(`vision/configs/fmnist_supernet.json`, `text/configs/agnews_supernet.json`,
`audio/configs/shd_supernet.json`), and the code is in `core/supernet.py`, `core/search.py`
and `core/supernet_protocol.py`.

```bash
python run.py --config vision/configs/fmnist_supernet.json --phase all
```

The phases are `train`, `search` and `benchmark`, run in that order, plus an optional
`timing` phase (`all` runs all of them; `timing` only if the config has a `timing` section).

**Preregistration.** A config may name a preregistration file (`"preregistration"`). Its
SHA-256 is recorded in `results.json` when the run is created, before training. Write the
target, budget, candidate widths and ranking check into it first; see
`vision/supernet_v2/PREREGISTRATION.md` and the templates `text/supernet_PREREGISTRATION.md`
and `audio/supernet_PREREGISTRATION.md`.

## Supernetwork

One maximum-width network with two hidden LIF layers (800, 800). A subnet `(w1, w2)` uses
the first `w1` layer-1 neurons and the first `w2` layer-2 neurons, and the weight slices
between them. Candidate widths are chosen independently per layer and are set per modality
in the config:

| Config | Widths per layer | Tolerance | T |
|---|---|---|---|
| `vision/configs/fmnist_supernet.json` (v1) | {128, 256, 384, 512, 640, 800} | 1.0 pt | 25 (static) |
| `vision/configs/fmnist_supernet_v2.json` (v2) | {32, 64, 96, 128, 256, 512, 800} | 1.0 pt | 25 (static) |
| `text/configs/agnews_supernet.json` | {32, 64, 128, 256, 512, 800} | 1.0 pt (10k val) | 25 (static) |
| `audio/configs/shd_supernet.json` | {64, 128, 256, 384, 512, 800} | 2.0 pts (about 1.2k val) | 100 frames of 14 ms |

The tolerance should exceed the validation noise for the split size (one standard error is
about sqrt(p(1-p)/n)).

- Neuron dynamics, readout and input handling (static or temporal) are those of `core.model.SNN`.
- Every forward pass starts from zero membrane state, so subnets never share state.
- `extract(w1, w2)` produces a standalone `SNN` with identical logits and spikes.

## Training: sandwich rule

Each optimizer step does the following on one batch:

1. Run the largest subnet, the smallest subnet and 2 subnets drawn uniformly at random.
2. For each, back-propagate its loss ÷ 4. This is full backpropagation through all T
   timesteps with the surrogate gradient. The accumulated gradient is the average of the
   four subnet gradients.
3. Take one Adam step.

Defaults: learning rate 1e-3 with cosine decay, batch 128, and the same number of epochs as
the modality's standalone network. The number of subnet forward and backward passes is
logged, in total and per subnet.

## Search and selection (validation only)

1. Evaluate every candidate with inherited weights (no fine-tuning) on the validation
   split. Record accuracy, cross-entropy, active neurons, active parameters, synaptic
   operations, spikes, the share of low-rate neurons, latency and runtime.
2. **Selection** = the lowest-cost candidate whose validation accuracy is at least the target
   and that fits the compute budget.
   - **Target:** by default, within 1 point of the largest subnet's validation accuracy.
     An absolute target can be set instead or as well; the stricter one applies.
   - **Budget:** limits on synaptic operations or parameters.
   - **Cost metric:** synaptic operations by default.
   - If no candidate qualifies, nothing is selected, and that is reported.
3. **Export:** the selected subnet is written as a standalone checkpoint, and the export
   fails unless its logits and spikes equal the supernetwork's exactly.

The search code refuses the test split, and the benchmark phase refuses to run until the
search phase is complete. Fix the target and budget before training (preregistration), and
never change them after looking at any test numbers. Both are recorded in the results file
as part of the config.

## Benchmark (test numbers for architectures already fixed)

| Benchmark | What it is |
|---|---|
| Inherited-weight subnets | The config's list (small, medium, large and asymmetric widths), the selected subnet, and 3 points along the validation Pareto front |
| Independently trained subnets | The same widths and the selected widths, trained from scratch with the same optimizer, schedule, epochs, batch size and data order, one subnet per step |
| Reference checkpoints | For Fashion-MNIST, the original full-width network (an older training schedule; reported as a reference, not as a matched control) |
| Ranking quality | Spearman and Kendall τ between inherited and independent **validation** accuracy over the independently trained architectures |
| Ranking subsets | Optional, descriptive only (`benchmark.ranking_subsets`): τ over named subsets, e.g. the v1 architectures for a like-for-like comparison. They never replace the primary check. |
| Compute cost | Supernetwork training + search time, against measured independent training time. The full-grid independent cost is extrapolated from the measured trainings (labelled as an estimate). Machine load (CPU, GPU, busiest processes) is recorded with every phase. |
| Inference | Optional (`benchmark.inference_timing`): batch-1 latency (median of N single-sample forwards, with p10 and p90) and throughput, on GPU and CPU, for each independently trained subnet |
| Timing phase | Optional: step times as medians of short repeated bursts (robust to intermittent background load), validation-evaluation time, inference latency, and cost estimates derived from them |

## Interpretation rules

- **Search efficiency** may be claimed only if both hold:
  1. supernetwork + search costs less than independently training the candidates it
     replaces; and
  2. the inherited-weight ranking agrees with independent training (Kendall τ ≥ 0.5 on
     every seed).

  With only 5 to 9 independently trained architectures per seed the ranking check is
  coarse; say so. The threshold and the architecture set are fixed in the preregistration
  and are not changed after seeing results.
- **Weight-sharing penalty:** independent minus inherited accuracy for the same widths,
  paired by seed. A large penalty for small subnets means their inherited accuracy
  understates what they can do.
- **Surplus capacity** is the difference between the largest subnet and the selected one,
  in neurons, parameters and synaptic operations. Report it only at the target that was
  pre-set.
- **Warnings** (recorded in `status.warnings`, not stop conditions):
  - the largest inherited subnet is more than 1 validation point below the independently
    trained 800×800;
  - Kendall τ is below 0.5.

## Relation to the dormancy protocol

The dormancy protocol (above) measures surplus *inside* a trained network: neurons that
barely fire. The supernetwork measures surplus *between* architectures: width the task
does not need. Both use the same splits, model and result conventions, so the two
estimates of spare capacity can be compared per modality. Routers and task-specialized
subnetworks are future work and not part of either protocol.
