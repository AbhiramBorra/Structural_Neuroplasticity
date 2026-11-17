# Reallocating dormant SNN neurons as a gated specialist — initial experiment

Fashion-MNIST, 784-800-800-10 LIF network (snnTorch), T = 25, 3 seeds, RTX 3060 (CUDA).
All numbers below are in `results.json`; test accuracy unless stated otherwise; "±" is the
sample standard deviation over the 3 seeds.

## Bottom line

> **Update.** A follow-up (Phase 2, last section) trained the specialist on hard examples mined from the
> 50k train split. That lifts the gain over the primary to +1.77 ± 0.77 points and shows the earlier
> specialist was data-limited. Hard-example sampling itself is still not shown to help. The sections
> before the follow-up are unchanged.

- **The premise holds.** About 61% of hidden neurons fire below 0.01 spikes/timestep, the same
  neurons are dormant on unseen data, and silencing all of them costs at most 0.17 points of
  validation accuracy. Low-margin samples hold about two thirds of the errors.
- **The specialist does not deliver a claimable improvement.** The margin-gated dormant
  specialist reaches 87.54 ± 0.28% against 86.55 ± 0.87% for the pruned primary. The gain is
  positive on every seed (+0.19, +2.30, +0.48) but its mean (+0.99) is within one std (1.14),
  and most of it comes from seed 1, whose primary ended training on a bad epoch.
- **Whatever gain there is comes from added trainable capacity, not from recycling.** Brand-new
  neurons with the same parameter count do the same or slightly better (87.73 ± 0.12%;
  difference −0.19 ± 0.17, not claimable). Training on hard + ordinary samples is
  indistinguishable from training on all samples (+0.01 ± 0.08).
- **What firing rate does buy:** it identifies neurons that are free to take. Reallocating the
  same number of *random* neurons wrecks the primary (55.6%) and ends 2.5 points lower, which
  is the only comparison that clears one std.
- **The specialist captures a small part of the headroom.** It fixes about 19% of the primary's
  errors and breaks about 2% of its correct predictions; oracle routing at the same routed
  fraction would give 95.9%.
- **Gating is a cost result, not an accuracy result.** Gated and always-on accuracy are the same
  (+0.12 ± 0.09), with gating using 6.8M estimated synaptic operations per sample instead of
  10.9M — but the pruned primary alone uses 3.9M. No energy claim is made (see "Cost").

## Phase 0 — diagnostics

Primary: Adam 1e-3, batch 128, 10 epochs, 50k train / 10k held-out. 11.4 min for 3 seeds.

| Seed | Test acc | Dormant L1 / L2 (rate < 0.01) | Silent L1 / L2 (rate = 0) | Oracle acc, 20% routed | Median margin correct / wrong |
|---|---|---|---|---|---|
| 0 | 87.20% | 59.9% / 63.1% | 20.5% / 32.6% | 95.95% | 5.83 / 1.06 |
| 1 | 85.55% | 59.0% / 65.9% | 20.6% / 36.1% | 94.78% | 4.92 / 0.85 |
| 2 | 87.08% | 58.0% / 63.4% | 22.0% / 35.0% | 95.97% | 5.30 / 1.07 |

Neuron counts (of 800) below each rate threshold, layer 1 / layer 2, train split:

| Seed | = 0 | < 0.001 | < 0.01 | < 0.05 |
|---|---|---|---|---|
| 0 | 164 / 261 | 377 / 410 | 479 / 505 | 561 / 605 |
| 1 | 165 / 289 | 389 / 418 | 472 / 527 | 553 / 613 |
| 2 | 176 / 280 | 392 / 418 | 464 / 507 | 548 / 601 |

**Kill-test: passed.** Dormant fraction 61.5% (needs ≥ 10%); oracle gain at 20% routed 8.7
points on held-out, 9.0 on test (needs ≥ 0.5). The decision used held-out data only.

The primary is weak and noisy: 85.6–87.2% is below what this architecture normally reaches,
and held-out accuracy moves 1–2 points between consecutive epochs. The spec's settings were
kept. This noise (std 0.87 across seeds) is what limits every comparison against the primary.

Plots: `plots/firing_rate_hist.png`, `plots/oracle_curve.png`.

## Phase 0b — verification and ablation

**Rate aggregation.** Rates are total spikes ÷ (50,000 samples × 25 timesteps). Membrane state
is created at zero inside every forward call, so nothing carries over between samples.
Recomputed rates equal the saved ones, and batched versus one-sample-at-a-time evaluation
differ by 0 spikes out of ~1.9–2.1M (500 samples) on all seeds.

**Dormant identity, train split vs. held-out split (Jaccard, layer 1 / layer 2):**

| Seed | = 0 | < 0.001 | < 0.01 | < 0.05 |
|---|---|---|---|---|
| 0 | 0.736 / 0.891 | 0.966 / 0.986 | 0.994 / 0.994 | 0.995 / 0.998 |
| 1 | 0.756 / 0.889 | 0.972 / 0.998 | 0.994 / 0.989 | 0.995 / 0.997 |
| 2 | 0.752 / 0.881 | 0.987 / 0.977 | 0.998 / 0.996 | 0.995 / 0.995 |

The exactly-silent set is the least stable, because "never fired" depends on sample count
(more neurons are silent on 10k samples than on 50k).

**Errors in the lowest-margin 20%:** 68.4% / 63.9% / 68.8% of test errors (seeds 0 / 1 / 2);
69.2% / 63.9% / 69.9% on validation.

**Ablation of the trained network, before any reallocation** (change in accuracy, points):

| Set silenced (both layers) | Validation, seeds 0 / 1 / 2 | Test, seeds 0 / 1 / 2 | Max logit change (test) | Predictions flipped (test) |
|---|---|---|---|---|
| rate = 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.02–0.10 | 0.0% |
| < 0.001 | 0.00 / +0.03 / −0.03 | 0.00 / 0.00 / 0.00 | 1.5–2.3 | 0.0% |
| < 0.003 | −0.07 / +0.07 / 0.00 | −0.05 / +0.07 / 0.00 | 2.4–3.6 | 0.0–0.2% |
| < 0.01 | −0.17 / −0.03 / 0.00 | −0.10 / −0.01 / −0.08 | 3.9–6.5 | 0.2–0.3% |
| < 0.02 | −0.73 / −0.40 / −0.13 | −0.63 / −0.49 / −0.16 | 6.6–12.6 | 0.4–1.1% |
| < 0.05 | −4.07 / −2.47 / −5.53 | −3.40 / −2.55 / −5.29 | 14–17 | 4.3–6.9% |

Layer-by-layer results are in `results.json` (`phase0_verify`). Layer 1 is the more sensitive
layer: at < 0.05 it alone costs 1.5–4.5 validation points against 0.2–1.3 for layer 2.

**Safe set.** Rate < 0.01 is the largest candidate within the 0.5-point validation budget on
all three seeds, so Phase 1 reallocates it (464–479 neurons in layer 1, 505–527 in layer 2,
about 0.78–0.80M trainable weights). Low rate is not zero importance: these neurons shift
individual logits by up to 6.5, and the next step up (< 0.02) already breaks the budget on
seed 0.

## Phase 1 — reallocation with controls

Setup shared by every configuration: held-out 10k split into a 7k specialist-training pool and
a 3k validation set; hard pool = the 1,225 lowest-margin pool samples (17.5%); 390 Adam steps
(10 passes over the hard pool), batch 64, lr 1e-3, no weight decay. Routing threshold and
residual strength alpha (final logits = primary + alpha × specialist contribution) are chosen
on validation. 11.5 min for 3 seeds.

**Freeze checks (all passed, every configuration and seed).** With specialist spikes forced to
zero, logits are bit-identical to the untouched network with the same neurons silenced; with
the specialist on, active-neuron spike counts are bit-identical. This was asserted 9 times
during each training run and again afterwards on 512 test samples, and frozen weights were
compared bit-for-bit with their snapshot.

### Results (test, mean ± std over 3 seeds)

| Configuration | Primary alone | Specialist always on | Margin-gated | Routed | Errors fixed | Correct broken | Random routing, same fraction |
|---|---|---|---|---|---|---|---|
| Dormant, re-init, hard + ordinary (**proposed**) | 86.55 ± 0.87 | 87.41 ± 0.23 | 87.54 ± 0.28 | 24 ± 12% | 19.3 ± 11.7% | 1.9 ± 0.8% | 86.83 ± 0.52 |
| Dormant, re-init, all pool samples | 86.55 ± 0.87 | 87.34 ± 0.16 | 87.53 ± 0.20 | 20 ± 11% | 19.1 ± 11.1% | 1.9 ± 0.8% | 86.80 ± 0.52 |
| Dormant, re-init, all train data | 86.55 ± 0.87 | 87.21 ± 0.26 | 87.11 ± 0.49 | 23 ± 16% | 15.7 ± 11.8% | 1.9 ± 1.6% | 86.71 ± 0.66 |
| Dormant, weights untouched | 86.55 ± 0.87 | 87.47 ± 0.29 | 87.48 ± 0.23 | 24 ± 12% | 18.1 ± 7.7% | 1.8 ± 0.8% | 86.80 ± 0.63 |
| Dormant, thresholds lowered | 86.55 ± 0.87 | 87.14 ± 0.34 | 87.37 ± 0.12 | 24 ± 12% | 17.4 ± 9.8% | 1.8 ± 0.8% | 86.77 ± 0.61 |
| Random neurons, re-init | 55.61 ± 5.08 | 84.88 ± 1.13 | 85.05 ± 0.90 | 100% | 72.2 ± 7.2% | 5.2 ± 2.2% | 85.05 ± 0.90 |
| New neurons added, same parameter count | 86.61 ± 0.92 | 87.64 ± 0.33 | 87.73 ± 0.12 | 27 ± 6% | 19.6 ± 10.0% | 1.8 ± 0.8% | 86.92 ± 0.57 |

"Errors fixed" is the share of the primary's wrong predictions that become right (accuracy on
originally incorrect examples). "Correct broken" is the share of its right predictions that
become wrong (accuracy on originally correct examples is 100% minus this). The untouched
trained network scores 86.61 ± 0.92%.

Proposed method, seed by seed:

| Seed | Primary | Gated | Routed | alpha | Errors fixed / correct broken (count) | Error recall of routing | Hard-subset acc, primary → gated |
|---|---|---|---|---|---|---|---|
| 0 | 87.10 | 87.29 | 10% | 1.0 | 142 / 123 | 38% | 55.2 → 56.2 |
| 1 | 85.54 | 87.84 | 31% | 1.5 | 473 / 243 | 83% | 52.9 → 64.4 |
| 2 | 87.00 | 87.48 | 30% | 0.75 | 184 / 136 | 85% | 54.8 → 57.5 |

Hard-subset accuracy (primary margin below the training threshold, 18.3% of test samples)
rises from 54.30 ± 1.23% to 59.37 ± 4.43%; that is a 5-point mean gain with a std of 4.

### Paired comparisons (accuracy difference in points, paired by seed)

A difference is called claimable only if its mean exceeds one std of both methods and of the
paired difference.

| Comparison | Mean ± std | Per seed | Claimable |
|---|---|---|---|
| Proposed gated − pruned primary | +0.99 ± 1.14 | +0.19, +2.30, +0.48 | No |
| Proposed always-on − pruned primary | +0.87 ± 1.10 | +0.17, +2.14, +0.29 | No |
| Proposed gated − always-on | +0.12 ± 0.09 | +0.02, +0.16, +0.19 | No |
| Proposed gated − random routing | +0.70 ± 0.79 | +0.19, +1.61, +0.31 | No |
| Hard + ordinary − all pool samples (gated) | +0.01 ± 0.08 | −0.07, +0.09, +0.01 | No |
| Proposed − weights untouched (gated) | +0.06 ± 0.49 | −0.26, +0.62, −0.18 | No |
| Proposed − thresholds lowered (gated) | +0.17 ± 0.36 | −0.21, +0.51, +0.20 | No |
| Proposed − new neurons (gated) | −0.19 ± 0.17 | −0.32, 0.00, −0.26 | No |
| Proposed − random neurons (gated) | +2.49 ± 1.18 | +1.34, +3.69, +2.43 | **Yes** |
| New neurons gated − its own primary | +1.12 ± 1.02 | +0.41, +2.29, +0.66 | Yes (marginal) |

### Recycling or just capacity?

Just capacity, as far as this experiment can tell.

- Re-initialised dormant neurons and newly added neurons are the same thing computationally
  once the dormant neurons have been shown to be removable; the results agree (−0.19 ± 0.17).
- Keeping the dormant neurons' trained weights gives no advantage over re-initialising them
  (+0.06 ± 0.49), so nothing useful is stored in those weights.
- Hard-sample focus gives no advantage over uniform sampling of the same pool.
- The one thing dormancy contributes is cost-free capacity: the recycled specialist matches
  added neurons without growing the network, whereas taking random neurons destroys the
  primary. That is a statement about network size, not about accuracy.

### Reactivation checks

- **Re-init:** 82–84% of layer-1 and 76–80% of layer-2 specialist neurons fire at ≥ 0.01
  immediately (mean rate ~0.18); no threshold change was needed. Gradients are zero at step 0
  for weights into the specialist (their output weights start at zero) and nonzero by step 5.
- **Untouched:** 0% fire at ≥ 0.01 at the start, but surrogate gradients are nonzero and the
  neurons wake up during training (mean rate 0.07–0.09 in layer 1 afterwards).
- **Thresholds lowered:** thresholds were halved 6 times (1.0 → 0.0156) and still only 12–17%
  of layer-1 and 20–23% of layer-2 neurons reached 0.01. Their input drive is mostly negative,
  so lowering the threshold alone does not revive them.

### Cost (proposed configuration, per test sample)

| Method | Hidden spikes | Estimated synaptic ops | With primary spikes cached |
|---|---|---|---|
| Pruned primary | 3,941 | 3.95M | — |
| Specialist always on (one pass) | 7,038 | 10.91M | — |
| Margin-gated, two passes | 5,545 | 6.84M | 5.77M |
| Random routing, same fraction | 5,602 | 6.53M | 5.59M |
| New neurons, always on / gated | 6,972 / 5,802 | 16.81M / 15.04M | — / 11.99M |

- Synaptic operations = events × structural fan-out, counting each nonzero input pixel as one
  event per timestep. The two-pass figure charges routed samples for the primary twice, as the
  spec describes; the cached figure assumes the frozen primary's spikes are stored and only the
  specialist is computed in the second pass.
- The specialist is expensive when it runs: revived neurons fire at ~0.09–0.18 per timestep,
  so an always-on pass costs 2.8× the pruned primary.
- **Latency was measured but is not informative.** On this dense GPU simulator a primary pass
  took 0.02–0.09 ms/sample across runs of the same configuration, and a specialist-enabled pass took the
  same, because silenced neurons are masked, not removed. Two-pass routing costs one primary
  pass plus a second pass on the routed fraction by construction.
- **No hardware energy claim is made.** Spike and synaptic-operation counts are proxies; they
  ignore neuron-update cost, memory access, the analog input layer, and the routing logic.

Plots: `plots/acc_vs_synops.png` (tau sweep), `plots/controls.png`.

## Original-spec Phase 1 run ("v1")

The Phase 1 design from the first spec ran to completion before the additional checks were
requested. It is kept under `phase1_v1_original_spec` in `results.json`, with
`plots/acc_vs_synops_v1_original_spec.png` and `phase1_v1.log`. It used an 8k / 2k split and
no alpha. Routed specialist 87.25 ± 0.24% against 86.55 ± 0.87% for the pruned primary
(+0.70 ± 1.08), always-on 87.32 ± 0.16%, uniform-data baseline 87.45 ± 0.31%. Same conclusion.

## Deviations from the spec

1. **`profile.py` is named `profiling.py`.** A local `profile.py` shadows Python's stdlib
   `profile` module, which torch imports through `cProfile`, and the program does not start.
   Two files were added for the extra checks: `verify.py` and `phase1.py`.
2. **Output layer.** A non-spiking leaky integrator (`snn.Leaky`, no reset); logits are its
   membrane averaged over time. This keeps margins continuous and makes "primary logits +
   dormant contribution" exact.
3. **"Equal to the original network's logits."** The original network includes the dormant
   neurons' rare spikes, so the unit test compares against the original network with the same
   neurons silenced. The original and the pruned network differ by up to 6.5 in a logit and
   0.01–0.10 points of test accuracy.
4. **Dormant→dormant weights** between the two hidden layers are treated as incoming weights
   (Kaiming) and not zeroed; only weights to the output are zeroed. The specialist still
   contributes exactly zero at initialisation.
5. **Held-out split.** 7k specialist training / 3k validation (v1: 8k / 2k). Routing threshold
   and alpha are chosen on the 3k validation set, which is itself noisy (about ±0.6 points).
6. **"Same budget" baselines.** Same number of steps, batch size and learning rate, from the
   same initialisation. Baseline (b) was run twice: uniform over the 7k pool, and uniform over
   the 50k train split plus the pool.
7. **Kill-test** uses held-out margins for the decision; test numbers are reported only.
8. **New-expert control.** New neurons are appended to the untouched 800-800 network; synapses
   from the old dormant layer-1 neurons onto the new layer-2 neurons are left out so the
   trainable parameter count matches exactly.
9. **Seeds** vary initialisation and batch order; the 50k / 10k split is fixed.
10. **Nothing was shrunk.** Each phase ran at full size in under 12 minutes.

## What limits this result, and what to try next

- **The specialist is under-trained and data-starved.** 390 steps on 1,225 hard samples moved
  its training loss only from ~0.57 to ~0.51. The 50k train split contains 8,600–8,900
  samples below the same margin threshold that the spec does not use for the specialist. A longer run with that
  larger hard pool is the most direct next test; it was not run here.
- **The primary is too noisy to measure sub-point effects.** A learning-rate decay or averaging
  the last few epochs would cut the seed-to-seed std well below 0.87 and make small gains
  measurable. More seeds would help for the same reason.
- **Three seeds and one dataset.** None of the "no difference" findings rules out an effect of
  a few tenths of a point.

## Follow-up (Phase 2) — more hard examples, more optimization, or neither?

Run with `python run.py --phase 2`; results under `followup` in `results.json`. The primary
checkpoints and dormant masks from Phase 0/0b were reused unchanged; no primary was retrained.
Everything above this section is as originally reported.

### Answer

- **The earlier specialist was limited by data, not by optimization.** Training on the 50k
  train split lifts the gated specialist to 88.32 ± 0.31% (A) against 87.54 ± 0.28% before
  (+0.78 ± 0.46, positive on all seeds, claimable). Giving the old 7k pool the same larger
  budget does not help: 87.41 ± 0.76%, −0.12 ± 1.01 against the earlier result. It overfits
  (99% training accuracy, validation accuracy falling after epoch 1).
- **The gain over the primary is now claimable:** +1.77 ± 0.77 points for A (per seed +1.05,
  +2.59, +1.67) and +1.52 ± 0.56 for B (+1.01, +2.12, +1.42).
- **Hard-example sampling is not shown to help.** A beats B on all three seeds, but by +0.04,
  +0.47 and +0.25 points (mean +0.25 ± 0.22), which is inside one std of either method
  (0.31 / 0.38) and, on seed 0, is 4 test images. The direction is consistent; the size is not
  distinguishable from noise with 3 seeds. No advantage is claimed.
- **Routing no longer matters.** For A the validation-selected threshold routes 30–75% of
  samples and gated accuracy equals always-on accuracy (88.32 vs 88.31). Two-pass routing then
  costs as much as running the specialist always (10.9M vs 11.0M estimated synaptic
  operations), against 3.9M for the pruned primary.
- **Most of the gain arrives in the first epoch.** Validation accuracy (always on) is 88.8%
  for A after 79 updates and 89.0% after 2,370. Data diversity matters; update count barely does.

### Protocol

| | A | B | C (added control) |
|---|---|---|---|
| Training data | 50k train split | 50k train split | 7k specialist pool (as before) |
| Sampling | 50% hard + 50% ordinary | uniform | 50% hard + 50% ordinary |
| Hard pool | lowest-margin 20% = 10,000 | — | lowest-margin 17.5% = 1,225 |

- Identical for all three: recycled dormant neurons (rate < 0.01), the same Kaiming-re-initialised
  starting weights, batch 256, 79 updates per epoch, 30 epochs (2,370 updates), Adam 1e-3.
- Margins come from the frozen pruned primary. The hard pool holds 77% / 70% / 75% of the
  primary's training errors (seeds 0 / 1 / 2); the primary is 60.9% / 55.8% / 60.7% accurate on it.
- **Early stopping** is done by checkpoint selection: every run trains all 30 epochs and the
  epoch with the best validation gated accuracy is kept. This keeps update counts identical and
  the curves complete. Selected epochs: A 14 / 29 / 16, B 24 / 16 / 27, C 25 / 2 / 4.
- Checkpoint, routing threshold and alpha are chosen on the 3k validation partition only. The
  test set is evaluated once per run, on the selected checkpoint.
- Freeze assertions (bit-identical primary logits and active spikes, frozen weights equal to
  their snapshot) ran after every epoch and after training: all passed.
- **Batch size is 256, not the earlier 64.** Step time is the same at either size on this
  machine, and 30 epochs at batch 64 would have taken over an hour. Control C exists so that
  the comparison with the earlier result does not rest on this change. 17.1 min for 3 seeds.

### Results (test, selected checkpoint, mean ± std over 3 seeds)

| Variant | Always on | Margin-gated | Routed | Errors fixed | Correct broken | Error recall | Recruited rate L1 / L2 | Synaptic ops, two-pass / cached |
|---|---|---|---|---|---|---|---|---|
| Pruned primary | — | 86.55 ± 0.87 | 0% | — | — | — | — | 3.95M |
| Earlier: 7k pool, hard + ordinary, 390 updates | 87.41 ± 0.23 | 87.54 ± 0.28 | 24 ± 12% | 19.3 ± 11.7% | 1.9 ± 0.8% | 69 ± 26% | 0.17 / 0.08 | 6.84M / 5.77M |
| C: 7k pool, hard + ordinary, new budget | 86.47 ± 0.78 | 87.41 ± 0.76 | 30 ± 10% | 25.0 ± 6.9% | 2.9 ± 1.3% | 83 ± 13% | 0.15 / 0.12 | 7.64M / 6.28M |
| B: 50k train, uniform | 88.03 ± 0.32 | 88.06 ± 0.38 | 45 ± 25% | 26.6 ± 5.7% | 2.4 ± 0.7% | 89 ± 9% | 0.21 / 0.13 | 9.35M / 7.42M |
| A: 50k train, hard + ordinary | 88.31 ± 0.31 | 88.32 ± 0.31 | 60 ± 25% | 31.7 ± 9.6% | 3.0 ± 1.0% | 95 ± 9% | 0.18 / 0.12 | 10.93M / 8.39M |

Recruited rate is the mean firing rate (spikes per timestep) of the recycled neurons on the
test set with the specialist on. Seed by seed, gated test accuracy:

| Seed | Primary | Earlier | C | B | A | A − B | A fixed / broken | B fixed / broken |
|---|---|---|---|---|---|---|---|---|
| 0 | 87.10 | 87.29 | 87.72 | 88.11 | 88.15 | +0.04 | 305 / 200 | 307 / 206 |
| 1 | 85.54 | 87.84 | 86.55 | 87.66 | 88.13 | +0.47 | 612 / 353 | 480 / 268 |
| 2 | 87.00 | 87.48 | 87.97 | 88.42 | 88.67 | +0.25 | 380 / 213 | 298 / 156 |

### Paired comparisons (accuracy points, gated unless stated)

| Comparison | What it isolates | Mean ± std | Per seed | Claimable |
|---|---|---|---|---|
| A − primary | total gain | +1.77 ± 0.77 | +1.05, +2.59, +1.67 | Yes |
| B − primary | total gain | +1.52 ± 0.56 | +1.01, +2.12, +1.42 | Yes |
| C − primary | total gain, small pool | +0.87 ± 0.21 | +0.62, +1.01, +0.97 | No (within the primary's std) |
| C − earlier | more optimization | −0.12 ± 1.01 | +0.43, −1.29, +0.49 | No |
| A − C | more data | +0.90 ± 0.60 | +0.43, +1.58, +0.70 | Yes |
| A − earlier | more data + optimization | +0.78 ± 0.46 | +0.86, +0.29, +1.19 | Yes |
| B − earlier | more data, no hard focus | +0.53 ± 0.61 | +0.82, −0.18, +0.94 | No |
| A − B | hard-example sampling | +0.25 ± 0.22 | +0.04, +0.47, +0.25 | No |
| A − B, always on | hard-example sampling | +0.28 ± 0.23 | +0.02, +0.45, +0.36 | No |

### Learning curves

`plots/followup_learning_curves.png` (training and validation accuracy, correction rate and
induced error rate per epoch, specialist always on) and `plots/followup_val_gated.png` (the
checkpoint-selection criterion).

- **A and B** rise within the first epoch and then stay flat: validation accuracy 88.8% / 88.4%
  after epoch 1 and 89.0% / 88.8% after epoch 30, against 86.6% for the primary. Training
  accuracy on the 50k split creeps from about 90.4% to 91–92%, so there is little overfitting
  and little further learning.
- **C** memorises its pool: training accuracy reaches 99% and it corrects 96–99% of the
  primary's errors there, while on validation it breaks 5–6% of the primary's correct
  predictions and always-on accuracy drops back to the primary's level. Gating and a small
  alpha rescue part of it, which is why C's gated figure is better than its always-on figure.
- Validation accuracy moves by about ±0.3 points from epoch to epoch, so the selected epoch
  (and with it the selected threshold) is largely arbitrary within the plateau.

### Caveats

- **Validation gains overstate test gains.** The selected checkpoints score 89.3–89.6% on
  validation and 88.1–88.7% on test; the checkpoint, threshold and alpha were all picked on
  3,000 samples.
- **The recycling-versus-capacity controls were not repeated here.** Phase 1 found that newly
  added neurons match recycled ones; nothing in this follow-up changes or re-tests that.
- **The primary is under-trained** (about 87–90% on its own training data). A specialist with
  ~0.8M weights trained on the same 50k samples may simply be finishing the primary's job; a
  better-trained primary could leave less to gain.
- **Three seeds.** The A − B difference would need more seeds, or a less noisy primary, to
  resolve at the 0.2–0.3 point level.
