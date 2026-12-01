# Does limited calibration improve weight-sharing SNN architecture search? (Fashion-MNIST v2)

**Post hoc analysis of existing artifacts. Not preregistered.** No network was trained for this
report. It reuses the v2 supernetwork run (`vision/SUPERNET_V2_REPORT.md`) and does not change
its preregistered selection or outcomes. The analysis plan (`vision/calibration/ANALYSIS_PLAN.md`)
was written before any number below was computed, but after the v2 results were known; its
SHA-256 is recorded in the output.

- Code: `core/calibration.py` (tests: `tests/test_calibration.py`),
  `vision/calibration/run_calibration.py`
- Output: `vision/results/fmnist_calibration/` (`calibration_results.json`,
  `dual_constraint_table.md`, `plots/calibration_errors.png`)
- **Validation only.** Test accuracy is never read: not to fit calibration, not to select, and
  not to compare methods.

## Answer in brief

- **Calibration gives better accuracy *estimates*.** Mean absolute error on held-out
  architectures falls on every seed (k = 3, constant bias): 0.50 → 0.45, 1.11 → 0.54 and
  0.70 → 0.49 points. Almost all of that comes from removing a constant offset: inherited
  weights read 0.5–1.1 points low on average.
- **It does not reliably improve *selection*.** By the rule fixed in the plan, calibration
  improves reliability only if it reduces feasibility misclassifications on every seed. It does
  on seeds 0 and 2, but it makes them worse on seed 1 (1.25 → 1.43 per subset). **This is a
  negative result under the preregistered-in-plan criterion.**
- **The ranking cannot improve.** Both calibrations are increasing maps, so Kendall τ is
  identical to the uncalibrated one by construction.
- **What matters is the reference.** A constant bias moves a candidate and the 800×800 reference
  equally. It changes feasibility decisions only when the reference is independently trained
  (or when a candidate is itself in the calibration set).
- **The uncalibrated search fails the proposal's final check on 2 of 3 seeds.** The proposal
  says to train the pick independently and check it. Independently trained, the v2 picks are
  within 1 point of independently trained 800×800 on seed 1 only (0.87 below). Seed 0's pick
  is 1.80 points below and seed 2's is 1.43 points below, against a 1.0-point limit.

## 1. Data

From `vision/results/fmnist_supernet_v2/results.json`, seeds 0, 1 and 2, validation split
(3,000 samples, one standard error ≈ 0.57 points at 89%):

- **Inherited estimates:** 49 candidates (widths {32, 64, 96, 128, 256, 512, 800}² per layer),
  each with accuracy, SynOps per sample and active parameters.
- **Audited architectures:** 9 per seed, independently trained once each. Eight are fixed (32²,
  64², 128², 256², 512², 800², 32×800, 800×32). The ninth is that seed's v2 selection (128×64
  on seed 0, 96×32 on seeds 1 and 2).

**Penalty** (independent minus inherited validation accuracy, points) on the audited
architectures:

| Seed | Mean | SD | Range | Kendall τ-b (9 audited) |
|---|---|---|---|---|
| 0 | +0.52 | 0.45 | −0.03 (128×64) to +1.23 (32×800) | 0.80 |
| 1 | +1.10 | 0.62 | −0.07 (32²) to +2.27 (32×800) | 0.65 |
| 2 | +0.61 | 0.55 | −0.57 (32²) to +1.40 (64²) | 0.70 |

The per-architecture scatter (SD 0.45–0.62) is about as large as the mean offset, and comparable
to one validation standard error.

## 2. Methods

Accuracy in points. `x` is inherited validation accuracy, `y` independent validation accuracy,
and `C` the calibration set (audited architectures whose `y` is used).

- **U, uncalibrated:** `ŷ = x`.
- **B, constant bias:** `ŷ = x + b`, where `b = (1/|C|) Σ_{c∈C} (y_c − x_c)`.
- **L, ridge-linear (shrunk toward identity):** `ŷ = ȳ_C + s (x − x̄_C)`, with
  `s = (Σ_C (x−x̄)(y−ȳ) + λ) / (Σ_C (x−x̄)² + λ)` and `λ = 10` pts², fixed in advance. This is
  least squares with penalty `λ (s − 1)²`. The fitted slopes stayed close to 1 (0.85–1.13, mean
  0.97–1.02 by seed), so L behaves almost exactly like B.

For B and L, calibration architectures keep their measured `y`. SynOps are not calibrated: every
method uses inherited SynOps.

**Feasibility.** `feasible ⇔ acc ≥ ref_acc − 1.0 and SynOps ≤ 0.70 · ref_SynOps`, where the
reference is 800×800 under the same accuracy source. Select the fewest parameters among feasible
candidates.

- **Predicted feasibility** uses the method's accuracies and inherited SynOps.
- **True feasibility** uses independent accuracy and SynOps, so it is known for audited
  architectures only.

**Protocol.**
- Every subset of k of the 8 fixed audited architectures is used: 56 subsets at k = 3, plus 28
  at k = 2 and 70 at k = 4.
- Each subset is evaluated on the remaining audited architectures of that seed (6 at k = 3).
- The seed is the independent unit. Subsets within a seed share data, so no p-values are given.

## 3. Results at k = 3 (per seed; means over 56 calibration subsets)

| Metric (held-out audited) | Seed | U | B | L |
|---|---|---|---|---|
| Mean absolute error (pts) | 0 / 1 / 2 | 0.50 / 1.11 / 0.70 | 0.45 / 0.54 / 0.49 | 0.45 / 0.53 / 0.49 |
| Mean signed error (pts) | 0 / 1 / 2 | −0.48 / −1.10 / −0.59 | +0.10 / −0.01 / +0.06 | +0.09 / −0.02 / +0.07 |
| Kendall τ-b | 0 / 1 / 2 | 0.78 / 0.66 / 0.71 | same | same |
| False-feasible per subset | 0 / 1 / 2 | 1.62 / 0 / 1.00 | 1.20 / 0 / 0.84 | 1.20 / 0 / 0.71 |
| False-infeasible per subset | 0 / 1 / 2 | 0 / 1.25 / 0.62 | 0 / 1.43 / 0.62 | 0 / 1.41 / 0.62 |
| **Misclassified per subset** (of 6) | 0 / 1 / 2 | **1.62 / 1.25 / 1.62** | **1.20 / 1.43 / 1.46** | **1.20 / 1.41 / 1.34** |
| Selection over 49 differs from U | 0 / 1 / 2 | — | 27% / 55% / 62% | 73% / 62% / 71% |
| Selection among 9 audited is truly feasible | 0 / 1 / 2 | 0 / 1 / 0 | 0.25 / 1.00 / 0.54 | 0.25 / 1.00 / 0.66 |
| Parameters of that pick ÷ smallest truly feasible audited | 0 / 1 / 2 | 0.41 / 1.43 / 1.43 | 0.55 / 1.51 / 1.37 | 0.55 / 1.50 / 1.47 |

How to read the table:
- **Accuracy-only rule.** Misclassification counts under the v2 accuracy-only rule are identical
  to the dual rule in every case. See section 5.
- **Size ratios.** A ratio below 1 means the pick is smaller than every truly feasible audited
  architecture, so it is infeasible.
- **The uncalibrated pick.** U's pick over all 49 candidates is the same on every subset, and it
  is the v2 preregistered pick (128×64, 96×32, 96×32), which is audited. Verified by independent
  training, it is feasible on seed 1 only.

**Calibrated picks over all 49 candidates are mostly unverifiable.** 27–86% of calibrated picks
are audited architectures, depending on seed and method. The rest (for example 256×96, 128×32
and 96×64) were never trained independently, so their true feasibility is unknown.

### When is the reference in the calibration set? (descriptive breakdown, k = 3)

| Seed | 800×800 in C? (subsets) | Misclassified U → B | Audited pick truly feasible U → B |
|---|---|---|---|
| 0 | yes (21) | 1.71 → **0.57** | 0 → 0.67 |
| 0 | no (35) | 1.57 → 1.57 | 0 → 0 |
| 1 | yes (21) | 1.43 → **1.90** | 1 → 1 |
| 1 | no (35) | 1.14 → 1.14 | 1 → 1 |
| 2 | yes (21) | 1.71 → 1.29 | 0 → 0.71 |
| 2 | no (35) | 1.57 → 1.57 | 0 → 0.43 |

**Without the reference in C, a constant bias leaves feasibility unchanged.** Only the
calibration architectures' own measured values can change the decisions. Once the reference is
trained, B helps on seeds 0 and 2 and hurts on seed 1.

The reason is the threshold. It becomes the independently trained 800×800 minus 1 point (89.07,
88.63 and 88.50), which is a single training run with about ±0.6 points of noise. Candidates are
then compared to it through a mean-corrected inherited estimate whose per-architecture error has
SD ≈ 0.5.

## 4. Calibration-set size (k = 2, 3, 4)

| Seed | MAE U (k = 2/3/4) | MAE B | MAE L | Misclassified U | Misclassified B | Misclassified L |
|---|---|---|---|---|---|---|
| 0 | 0.51 / 0.50 / 0.48 | 0.47 / 0.45 / 0.45 | 0.46 / 0.45 / 0.44 | 1.75 / 1.62 / 1.50 | 1.43 / 1.20 / 0.87 | 1.43 / 1.20 / 0.87 |
| 1 | 1.11 / 1.11 / 1.12 | 0.60 / 0.54 / 0.49 | 0.59 / 0.53 / 0.49 | 1.50 / 1.25 / 1.00 | 1.61 / 1.43 / 1.23 | 1.61 / 1.41 / 1.23 |
| 2 | 0.72 / 0.70 / 0.69 | 0.54 / 0.49 / 0.46 | 0.54 / 0.49 / 0.46 | 1.75 / 1.62 / 1.50 | 1.71 / 1.46 / 1.24 | 1.64 / 1.34 / 1.13 |

The held-out set shrinks from 7 to 5 architectures as k grows, so compare methods within a value
of k, not across them.

- **Error falls slowly with k,** with most of the gain already at k = 2.
- **The selection pattern holds at every k.** Calibration lowers misclassifications on seeds 0
  and 2 and raises them on seed 1.
- **Truly feasible audited picks rise with k.** Under B on seed 2 the rate is 0.32, 0.54 and
  0.69 at k = 2, 3 and 4, but each step costs one more independent training.

## 5. The SynOps ceiling did not bind on Fashion-MNIST

- **Audited architectures:** the 70% SynOps ceiling excludes only 800×32 (82–87% of the
  reference) and the reference 800×800 itself. Neither could be selected anyway, because
  smaller feasible architectures exist. Misclassification counts under the two rules are
  identical in every seed, subset and method.
- **All 49 candidates:** every pick made by any method, on any subset, uses 5–27% of the
  reference's inherited SynOps. The smallest truly feasible audited architectures use 7–31% of
  the independent reference's SynOps.
- **The two rules agree.** The dual rule with fewest parameters picks the same architecture as
  the v2 accuracy-only rule with fewest SynOps on every seed: 128×64, 96×32 and 96×32.
- **The binding question is accuracy.** On Fashion-MNIST, whether the accuracy estimate clears
  the 1-point bar decides everything; SynOps does not.

The full dual-constraint table is in `vision/results/fmnist_calibration/dual_constraint_table.md`
and summarized in `PROPOSAL_ALIGNMENT_REPORT.md`.

## 6. Cost

- **Calibration** at k = 3 costs 3 independent trainings per seed. Measured: 500, 764 and
  1,089 s on seeds 0–2. Seeds 1 and 2 include runs slowed by the GPU low-power episode
  documented in the v2 report.
- **Total** with supernetwork and search (about 4.5 trainings) is roughly 7.5 independent
  trainings per seed. Training the full 49-candidate grid is an estimate of about 49 trainings
  (a linear fit, not a measurement).
- **Reference.** Training 800×800 for the reference is part of those 3 only when it is in C.

## 7. Uncertainty and limitations

- **The ground truth is noisy.**
  - Each audited architecture was trained once per seed. Its validation accuracy has about
    ±0.57 points of sampling error, plus training-seed variation.
  - True feasibility labels near the threshold are therefore not certain. Seed 0's threshold
    (89.07) comes from an 800×800 run that scored 90.07, the highest of the three seeds.
  - Several misclassifications involve architectures within 0.5 points of the threshold.
- **Three seeds,** and they disagree on direction. No statistical significance is claimed.
- **Nine audited architectures,** chosen for the v2 ranking check, not for calibration. They
  are mostly square and cover the extremes.
- **The true smallest feasible architecture among all 49 is unknown.** 40 candidates were never
  trained independently. Size gaps are relative to the audited set only, and most calibrated
  picks outside it cannot be verified.
- **Single dataset.** On Fashion-MNIST all 49 candidates lie within about 3 validation points
  of each other. Calibration should matter more where the spread is wider (SHD: about 15
  points), but that is untested.
- **Analytic choices** (λ = 10, the 8-architecture pool, and putting calibration architectures'
  measured values in place) were fixed in the plan. Other choices could give different numbers.
  No alternatives were tried.
- **Post hoc.** The v2 results were known when the plan was written.

## 8. Conclusion

- **Estimates improve:** limited calibration with 2–4 independently trained architectures
  reliably removes the inherited-weight offset. Validation MAE roughly halves on the worst
  seed.
- **Selection does not improve reliably:** calibration cannot change the ranking, and it changes
  feasibility decisions mainly through an independently trained reference. That reference is
  itself a noisy single run.
- **Mixed outcome:** misclassifications fell on 2 of 3 seeds and rose on 1, so calibration did
  not meet the plan's criterion for improving reliability.
- **Wrong direction for the proposal:** the bigger problem is that the uncalibrated search was
  too optimistic on 2 of 3 seeds. Its picks failed independent verification against the
  proposal's 1-point rule. Calibration moved selection in the right direction on those seeds
  but not consistently.
