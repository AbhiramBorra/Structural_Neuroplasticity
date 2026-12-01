# Reliability follow-up: why calibration failed, and conservative selection (Fashion-MNIST v2)

**Post hoc exploratory analysis. Not preregistered.**
- **No new training:** no model was trained or retrained. The analysis reuses the v2
  supernetwork results and the 9 independently trained ("audited") architectures per seed.
- **Validation only:** test accuracy is never read.
- **The rule is unchanged:** the reference (800×800), the validation protocol and the
  proposal's rule are the same as in `vision/CALIBRATION_REPORT.md`, which is unchanged.
  The rule is accuracy ≥ reference − 1.0 point and SynOps ≤ 70% of the reference, with
  the fewest parameters selected.

**Files:**
- Code: `vision/calibration/reliability_followup.py`, plus `margin_feasible_set` in
  `core/calibration.py`, tested in `tests/test_calibration.py`.
- Output: `vision/results/fmnist_reliability/reliability_results.json` and
  `plots/reliability_diagnostics.png`.

**Notation:**
- **Margin:** distance from the accuracy bar (reference − 1.0). The *true* margin uses
  independent accuracies for the architecture and the reference. The *predicted* margin uses
  inherited accuracies for both.
- **Noise:** one validation standard error (SE) is 0.57 points (3,000 samples at 89%).

## 1. Why calibration failed

### 1.1 Every uncalibrated misclassification (24 non-reference cases, dual rule)

| Seed | Architecture | Predicted margin | True margin | Error | Penalty (indep − inherited) | Calibrated misclassification rate, bias / linear (k = 3) |
|---|---|---|---|---|---|---|
| 0 | 128×64 | **+0.07** | −0.80 | false-feasible | −0.03 | 75% / 75% |
| 0 | 128×128 | **+0.07** | −0.33 | false-feasible | +0.43 | 71% / 71% |
| 2 | 96×32 | **+0.07** | −0.43 | false-feasible | +0.27 | 82% / 70% |
| 1 | 32×800 | −1.03 | +0.10 | false-infeasible | +2.27 | 100% / 100% |
| 1 | 64×64 | −0.33 | +0.07 | false-infeasible | +1.53 | 94% / 89% |
| 2 | 64×64 | −0.30 | +0.33 | false-infeasible | +1.40 | 100% / 100% |

The calibrated rates are over the calibration subsets in which that architecture is held out:
35 subsets, or 56 for the seed's v2 pick, which is never in a calibration set. Calibration also added rare new errors: seed 1 96×32 (16% / 18%),
seed 1 128×128 (9% / 9%) and seed 2 32×800 (3% / 3%). No other audited case was ever
misclassified.

**What the table shows:**
1. **The errors sit at the boundary.**
   - **Within noise:** 5 of the 6 misclassified cases have a true margin within one SE (0.07,
     0.10, 0.33, 0.33 and 0.43 points). The sixth is 0.80 points away.
   - **Crowded boundary:** correctly classified cases have a median distance of 0.55 points,
     and 62% of all 24 cases lie within one SE of the bar.
2. **All three false-feasible cases had a predicted margin of exactly +0.07 points.** That is 2
   validation samples out of 3,000 above the bar.
   - "Fewest parameters among predicted-feasible" pushes the search to the candidate that
     *just* clears the bar.
   - That is where an estimation error of a few tenths of a point decides the answer.
   - The uncalibrated pick was one of these cases on seeds 0 and 2.
3. **The false-infeasible cases are architecture-specific, and calibration cannot see them.**
   - All three have penalties far above that seed's mean: +2.27 and +1.53 against a seed-1
     mean of +1.10, and +1.40 against a seed-2 mean of +0.61.
   - A correction learned from other architectures does not predict them, so calibration
     misclassifies them 89–100% of the time.
4. **Calibration fixes false-feasible cases only through the reference.** On each seed, the
   800×800 penalty (+0.83, +1.13 and +0.77) exceeds the mean penalty of the other
   architectures (about +0.5, +1.1 and +0.6).
   - When 800×800 is in the calibration set, the bar rises and some false-feasible cases are
     fixed. That gives rates of 70–82% instead of 100%.
   - When it is not, a constant correction moves candidate and reference equally and changes
     nothing.

### 1.2 Do the residuals vary with size?

Spearman ρ between the penalty and each size measure, over 8 non-reference architectures per
seed (descriptive only, n = 8):

| Measure | Seed 0 | Seed 1 | Seed 2 | Pooled (24) |
|---|---|---|---|---|
| Layer-1 width | −0.48 | −0.25 | +0.35 | −0.10 |
| Layer-2 width | **+0.52** | **+0.66** | **+0.37** | **+0.40** |
| Parameters | −0.21 | −0.05 | +0.33 | +0.03 |
| SynOps (share of reference) | −0.43 | −0.17 | +0.38 | −0.09 |

- **Layer-2 width is the only consistent pattern.** Architectures with a wider second layer
  are understated more, most visibly 32×800 on seeds 0 and 1.
- **Nothing else holds across seeds.** Parameter count and SynOps change sign between seeds
  and are about zero pooled.
- **Practical upshot:** a size-based correction (for example, penalty linear in parameters)
  has no support in these data. A layer-2-width term might, but 8 points per seed cannot
  establish it.

### 1.3 Diagnostic plot

`vision/results/fmnist_reliability/plots/reliability_diagnostics.png`:
- **Left panel:** predicted versus true margin for every audited case. Errors are the points
  in the off-diagonal quadrants, all inside or near the ±1 SE band.
- **Right panel:** the error in each architecture's gap to 800×800, plotted against
  parameter count.

## 2. Conservative selection with a safety margin δ

The rule becomes: inherited accuracy ≥ inherited reference − 1.0 + δ, with the same SynOps
ceiling, and the fewest parameters among feasible candidates. It uses uncalibrated inherited
validation accuracy over all 49 candidates.

### 2.1 Selections over all 49 candidates

| δ (pts) | Seed | Predicted feasible | Selected | Params | SynOps vs reference | Params / SynOps vs δ = 0 | Independent check |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 20 | 128×64 | 109,386 | 13.7% | 1.00 / 1.00 | **infeasible** |
| 0 | 1 | 27 | 96×32 | 78,794 | 10.1% | 1.00 / 1.00 | feasible |
| 0 | 2 | 28 | 96×32 | 78,794 | 10.1% | 1.00 / 1.00 | **infeasible** |
| 0.25 | 0 | 14 | 256×32 | 209,514 | 26.6% | 1.92 / 1.94 | unverified |
| 0.25 | 1 | 22 | 96×128 | 89,066 | 10.8% | 1.13 / 1.08 | unverified |
| 0.25 | 2 | 27 | 96×64 | 82,218 | 10.3% | 1.04 / 1.02 | unverified |
| 0.5 | 0 | 12 | 256×96 | 226,602 | 27.4% | 2.07 / 2.00 | unverified |
| 0.5 | 1 | 13 | 256×32 | 209,514 | 26.5% | 2.66 / 2.64 | unverified |
| 0.5 | 2 | 19 | 96×64 | 82,218 | 10.3% | 1.04 / 1.02 | unverified |
| 0.75 | 0 | 7 | 256×512 | 337,674 | 32.9% | 3.09 / 2.40 | unverified |
| 0.75 | 1 | 8 | 256×64 | 218,058 | 27.0% | 2.77 / 2.68 | unverified |
| 0.75 | 2 | 5 | 256×128 | 235,146 | 27.8% | 2.98 / 2.76 | unverified |

SynOps here are inherited validation SynOps.

**Verified feasible:**
- **δ = 0:** 1 of 3 picks.
- **δ > 0:** 0 of 0. **None of the nine δ > 0 picks was ever trained independently,** so
  their feasibility is unknown.
- This analysis **cannot** say whether margins make the 49-candidate search more reliable.

### 2.2 Supplementary: the same rule restricted to the 9 audited architectures

The candidate pool is restricted to architectures whose true feasibility is known. This is
a much coarser grid, not the real search.

| δ (pts) | Picks (seed 0 / 1 / 2) | Truly feasible | Params vs δ = 0 | Params vs smallest truly feasible audited |
|---|---|---|---|---|
| 0 | 128×64 / 96×32 / 96×32 | **1 of 3** | 1.00 / 1.00 / 1.00 | 0.41 / 1.43 / 1.43 |
| 0.25 | 256² / 128² / 128² | **3 of 3** | 2.46 / 1.50 / 1.50 | 1.00 / 2.15 / 2.15 |
| 0.5 | 256² / 256² / 128² | 3 of 3 | 2.46 / 3.42 / 1.50 | 1.00 / 4.89 / 2.15 |
| 0.75 | 512² / 512² / 256² | 3 of 3 | 6.12 / 8.50 / 3.42 | 2.49 / 12.2 / 4.89 |

The smallest truly feasible audited architecture is 256×256 on seed 0 and 64×64 on seeds 1 and 2.

**On this coarse pool:**
- **δ = 0.25 is enough** to turn every pick truly feasible.
- **Larger margins only add cost.** Beyond 0.25 nothing improves and the cost grows quickly.
- **Why so small a margin works:** all three false-feasible cases cleared the bar by only
  0.07 points. The δ grid was fixed in the request, not tuned, but with 3 seeds the
  in-sample result is fragile.

## 3. Accuracy versus cost

- **Margins cost nothing to search.** No extra training is needed; the margin only changes
  which inherited estimate counts as feasible.
- **The cost lands on the selected network.**
  - **δ = 0.25:** 1.04–1.92× the parameters and 1.02–1.94× the SynOps of the δ = 0 pick over
    all 49 candidates.
  - **δ = 0.75:** about 2.8–3.1× the parameters and 2.4–2.8× the SynOps.
  - Every margin pick still uses at most 33% of the reference SynOps and at most 27% of its
    parameters.
- **Verification is extra.** Verifying a margin pick costs one independent training (about
  165 s on this machine) per seed per δ. That is not done here.
- **The proposal's calibration** at k = 3 costs 3 independent trainings per seed and did not
  improve selection (`vision/CALIBRATION_REPORT.md`).
- **The trade-off.** On the audited pool, a 0.25-point margin bought reliability for 1.5–2.5×
  the parameters. Calibration bought no reliability for 3 trainings.

## 4. Limitations and uncertainty

- **Noisy ground truth.**
  - Each "true" margin comes from one independent training of the architecture and one of
    800×800, each with about ±0.57 points of validation noise.
  - Five of the six errors lie inside that noise, so some "errors" may be noise in the
    ground truth rather than in the estimate.
- **Three seeds, 24 audited cases, 6 errors.**
  - The correlations in 1.2 come from 8 points per seed.
  - No statistical significance is claimed.
- **Margin picks over all 49 candidates are unverified.** All nine δ > 0 picks are
  architectures that were never trained independently. Only the restricted audited pool
  (2.2) is verifiable, and it is not the search that would actually be run.
- **No full-grid ground truth.** 40 of 49 candidates have no independent result. Nothing here
  identifies the true smallest feasible architecture.
- **Post hoc.**
  - The δ values were given in advance, but both experiments were designed after the v2 and
    calibration results were known.
  - Any rule suggested here (for example δ = 0.25) would need a fresh, preregistered test,
    ideally on SHD, where candidates differ by much more.
- **Fashion-MNIST only.** All 49 candidates lie within about 3 validation points. With so
  little spread, the 1-point bar sits among many near-tied candidates.

## 5. Findings for the presentation

1. **Reliability is limited by noise at the boundary, not by a biased estimator.**
   - Five of six wrong feasibility calls involve architectures within one validation
     standard error of the bar.
   - Every false-feasible pick cleared the bar by 0.07 points, 2 of 3,000 validation samples.
   - Picking "the smallest that passes" systematically selects these edge cases.
2. **Calibration corrects the average error, not the error that matters.**
   - The wrong calls come from architecture-specific deviations, for example 32×800 being
     understated by 2.3 points on one seed.
   - A constant or linear correction cannot predict these, and it leaves the ranking
     unchanged.
3. **A small safety margin is a cheaper lever than calibration (exploratory).**
   - On the 9 verifiable architectures, a 0.25-point margin made every pick feasible (3 of 3,
     against 1 of 3) for 1.5–2.5× the parameters and no extra training.
   - Over the full 49-candidate grid, margin picks are unverified, so this is a hypothesis to
     test, not a result.
