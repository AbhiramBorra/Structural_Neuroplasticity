# Calibration and dual-constraint analysis: plan (post hoc)

Written 2026-11-30, **before** any calibration or dual-constraint number was computed. The
script `vision/calibration/run_calibration.py` records this file's SHA-256 in its output.

**This is a post hoc analysis.** The Fashion-MNIST v2 supernetwork run, its preregistration
(`vision/supernet_v2/PREREGISTRATION.md`) and its results were finished before this plan was
written, and the v2 inherited and independent accuracies are already known to the authors. The
analysis reuses those artifacts without retraining. It does not change the v2 preregistered
selection or outcomes.

## Data (existing, read only)

`vision/results/fmnist_supernet_v2/results.json`, seeds 0, 1, 2. Per seed:

- **49 candidates** with inherited weights, measured on validation (3,000 samples):
  accuracy, synaptic operations per sample, active parameters (`search.candidates`).
- **9 independently trained architectures** ("audited"), validation accuracy and synaptic
  operations (`benchmark.independent[*].val`): 8 fixed (32², 64², 128², 256², 512², 800²,
  32×800, 800×32) plus that seed's v2 selection (128×64 for seed 0, 96×32 for seeds 1–2).

**Test accuracy is not used anywhere in this analysis.** Only validation numbers are read.

## Calibration methods (accuracy in percentage points)

Let `x` be inherited validation accuracy and `y` the independently trained validation accuracy.
A calibration set `C` is a set of audited architectures whose `y` is known.

- **U, uncalibrated:** `ŷ = x`.
- **B, constant bias:** `ŷ = x + b`, `b = mean_{c∈C}(y_c − x_c)`.
- **L, ridge-linear toward identity:** `ŷ = ȳ_C + s·(x − x̄_C)`, with
  `s = (Σ_C (x−x̄)(y−ȳ) + λ) / (Σ_C (x−x̄)² + λ)`, i.e. least squares with penalty `λ(s−1)²`.
  `λ = 10` (points²), fixed here. `s = 1` reduces L to B.

For B and L, an architecture in `C` uses its measured `y` (it was trained), not its prediction.
SynOps are not calibrated: predicted SynOps are inherited-weight SynOps for every method.

## Feasibility rules

Reference = the largest architecture, 800×800.

- **Dual constraint (proposal §4.2):** feasible ⇔ `acc ≥ ref_acc − 1.0` **and**
  `synops ≤ 0.70 · ref_synops`. Among feasible candidates, select the fewest active parameters
  (ties: fewer SynOps).
- **Accuracy only (v2 preregistered rule):** feasible ⇔ `acc ≥ ref_acc − 1.0`; select the
  lowest SynOps. Reported for comparison only.

Predicted feasibility uses the method's accuracy for both the candidate and the reference, and
inherited SynOps for both. **True** feasibility (audited architectures only) uses independent
validation accuracy and independent validation SynOps for both the candidate and 800×800.

## Protocol

- Calibration subsets: **all** `C(8, k)` subsets of the 8 fixed audited architectures, for
  k = 3 (primary) and k = 2, 4 (calibration-set-size ablation). Enumerating every subset avoids
  choosing subsets after seeing results.
- Held-out evaluation set `E` = the 9 audited architectures of that seed minus `C`
  (6 architectures when k = 3).
- Every (seed, subset, method) combination is evaluated. The independent unit is the seed (3).
  Subsets within a seed share data and are not independent; no p-values are reported.

## Metrics

On `E`: mean absolute error of predicted vs independent validation accuracy; mean signed
error; Kendall τ-b; false-feasible and false-infeasible counts under each rule.
Over all 49 candidates: the selected architecture, its predicted accuracy, parameters and
SynOps ratio, whether it differs from U's, and whether it is audited (only then is its true
feasibility known). Restricted to the 9 audited architectures: whether the selection is truly
feasible, and its parameter ratio to the smallest truly feasible audited architecture.
Calibration cost: k independent trainings per seed, in seconds from `benchmark.cost`.

## Decision rule (fixed now)

Calibration is said to **improve selection reliability** only if, at k = 3, B or L has fewer
false-feasible plus false-infeasible classifications on `E` than U **on every seed** and does
not lower the rate of truly feasible audited selections. A lower MAE alone counts as better
*estimates*, not better *selection*. Which calibration method is better is judged by held-out
validation MAE only.

## Not claimed

The true smallest feasible architecture among all 49 candidates is unknown (40 were never
trained independently). Size gaps are reported only within the audited set.
