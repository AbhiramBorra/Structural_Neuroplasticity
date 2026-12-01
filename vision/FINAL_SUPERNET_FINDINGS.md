# Fashion-MNIST weight-sharing supernetwork: consolidated findings

**Question (from the proposal, "Finding Minimally Sufficient Spiking Neural Networks").** Can a
weight-sharing supernetwork reliably and cheaply find the smallest SNN that meets an accuracy
constraint and a SynOps constraint, and does limited calibration make those selections more
reliable?

**Short answer on Fashion-MNIST.**
- **Cheap: yes.** The supernetwork ranks architectures cheaply when they differ enough.
- **Reliable: no.** Its smallest-feasible picks are not reliable. Independently verified, they
  are feasible on 1 of 3 seeds.
- **The proposed fixes didn't help.** Neither calibration nor a +0.25-point safety margin
  improved reliability.

Every number below is taken from the reports listed in §5. Validation accuracy (3,000 samples)
was used for every selection and check; test accuracy was never used.

## 1. Preregistered vs post hoc

| Evidence | Status | Report |
|---|---|---|
| v1 search (widths 128–800, 36 candidates, 3 seeds) | Protocol and τ ≥ 0.5 check fixed in the config before running; **no preregistration file** | `vision/SUPERNET_REPORT.md` |
| v2 search (widths 32–800, 49 candidates, 3 seeds): selection rule, ranking check, inherited-vs-independent comparison, cost | **Preregistered** (`vision/supernet_v2/PREREGISTRATION.md`, SHA-256 `c43349ea…` recorded in results) | `vision/SUPERNET_V2_REPORT.md` |
| Proposal-alignment checklist and dual-constraint rule (≤ 1 pt drop **and** ≤ 70% SynOps) | **Post hoc** | `PROPOSAL_ALIGNMENT_REPORT.md` |
| Calibration (constant bias, ridge-linear; k = 2–4) | **Post hoc.** Analysis plan written before computing (`vision/calibration/ANALYSIS_PLAN.md`), but after v2 results were known. | `vision/CALIBRATION_REPORT.md` |
| Boundary-error diagnosis and safety margins on existing results | **Post hoc, exploratory** | `vision/RELIABILITY_FOLLOWUP.md` |
| +0.25-point margin picks, independently trained (3 new runs) | **Post hoc, exploratory verification** | `vision/SAFETY_MARGIN_VERIFICATION.md` |
| SHD supernetwork | **Exploratory pilot, 1 seed,** on the unmerged teammate branch `origin/prisha-audio`, with provenance gaps (see `PROPOSAL_ALIGNMENT_REPORT.md` §3) | — |

## 2. Presentation table

Feasible means: independently trained validation accuracy within 1.0 point of the independently
trained 800×800 (same seed), **and** SynOps ≤ 70% of it. Sizes and SynOps are those of the
selected architecture on seeds 0 / 1 / 2. SynOps are given as a share of 800×800.

| Selection | Status | Picks (seed 0 / 1 / 2) | Parameters | SynOps vs 800×800 | **Independently verified feasible** | Search cost (independent-training equivalents per seed) |
|---|---|---|---|---|---|---|
| Supernetwork, v2 rule (= proposal's dual rule, δ = 0) | v2 preregistered pick; feasibility check post hoc | 128×64 / 96×32 / 96×32 | 109k / 79k / 79k | 14.5% / 10.1% / 10.3% | **1 of 3** | ≈ 4.5 (supernetwork + search) |
| Supernetwork + calibration (bias, k = 3) | Post hoc | varies by calibration set | — | — | **not established:** 14–29% of picks were never trained; misclassifications fell on 2 seeds and rose on 1 | ≈ 4.5 + 3 |
| Supernetwork + 0.25-pt safety margin | Post hoc, verified | 256×32 / 96×128 / 96×64 | 210k / 89k / 82k | 28.1% / 10.9% / 10.6% | **1 of 3** (a different seed) | ≈ 4.5 (+ 1 run per seed to verify) |
| Smallest truly feasible among 9 audited architectures | Reference (audited subset only) | 256×256 / 64×64 / 64×64 | 269k / 55k / 55k | 31% / 7% / 7% | 3 of 3 by definition | 9 trainings (subset, not the full grid) |
| Train all 49 candidates | Not done | — | — | — | true optimum unknown | ≈ 49 (estimate) |

For the first and third rows, SynOps come from the independently trained network.

**Notes on the cost column:**
- **Units.** Costs are in units of one independent training, about 165 s on this machine when
  it was not in its slow state.
- **Supernetwork plus search:** measured at about 4.46 trainings on seed 0.
- **Full grid:** 49 trainings is a linear-fit estimate, not a measurement.
- **Margin verification:** the 3 runs took 2,002 s wall-clock during a slow machine state (about
  500 s at clean speed).

## 3. Findings

1. **The supernetwork works as a cheap ranker when candidates differ enough** (preregistered).
   - **v2 passed its ranking check.** Kendall τ = 0.80, 0.65 and 0.70 between inherited and
     independent validation accuracy, against a ≥ 0.5 bar, at about 4.5 independent trainings
     against an estimated 49 for the full grid (about 11×).
   - **v1 failed it.** With near-tied candidates, τ = 0.00, 0.67 and 0.33.
2. **Inherited weights understate accuracy** by +0.5 to +1.1 points per seed on average
   (preregistered comparison), and the amount varies by architecture. The largest per-seed
   deviation was 32×800 at +2.27 on seed 1.
3. **The smallest-feasible picks are optimistic** (post hoc check of the preregistered picks).
   - Independently trained, the v2 pick meets the proposal's 1-point rule on 1 of 3 seeds.
   - It satisfies the v2 preregistered rule, which is relative to the inherited 800×800, on
     every seed.
4. **The 70% SynOps ceiling never binds on Fashion-MNIST** (post hoc). Every pick uses 5–31% of
   the reference SynOps. Accuracy alone decides feasibility.
5. **Calibration improves estimates, not selection** (post hoc).
   - **Estimates improve.** Prediction error on held-out architectures fell on every seed (for
     example 1.11 → 0.54 points on seed 1).
   - **Selection does not.** Feasibility misclassifications fell on 2 seeds and rose on 1, and
     the ranking cannot change.
   - **Verdict.** It did not meet the plan's criterion for improving reliability.
6. **Errors sit at the decision boundary** (post hoc).
   - **Within noise.** 5 of 6 misclassifications involve architectures within one validation
     standard error (0.57 points) of the bar.
   - **Edge cases.** All three false-feasible cases cleared the inherited bar by 0.07 points
     (2 of 3,000 samples). "Fewest parameters that pass" systematically picks such edge cases.
7. **A +0.25-point safety margin did not improve reliability** (post hoc, independently
   verified).
   - **Same rate, different seed.** Verified feasibility stayed at 1 of 3, with a different
     seed passing: seed 0 was fixed, seed 1 broke by 0.03 points (one sample), and seed 2 still
     fails.
   - **Why the audited-only result didn't hold.** The 3-of-3 seen when choosing among only the
     9 audited architectures did not carry over to the full 49-candidate grid. There, the
     margin moves selection to near neighbours that sit just as close to the bar.

## 4. What not to claim

- **Search quality:** that the search finds the true smallest feasible SNN. 39 of 49
  candidates per seed were never trained independently (9 audited plus 1 margin-verification
  run per seed).
- **Fixes:** that calibration or safety margins improved reliability.
- **Statistics:** any statistical significance. There are 3 seeds, and every verdict rests on
  single training runs with about ±0.57 points of validation noise.
- **Energy:** energy savings. SynOps are a hardware-independent proxy.
- **Scope:** depth or timestep results, which were not searched. Or multi-seed SHD results; SHD
  is a one-seed exploratory pilot.
- **Datasets:** comparisons of raw accuracy across datasets.

## 5. Sources and reproduction

| Analysis | Code | Results |
|---|---|---|
| v1 / v2 search | `run.py --config vision/configs/fmnist_supernet{,_v2}.json` | `vision/results/fmnist_supernet_v1/`, `.../fmnist_supernet_v2/` |
| Calibration and dual constraint | `vision/calibration/run_calibration.py`, `core/calibration.py` | `vision/results/fmnist_calibration/` |
| Boundary diagnosis and margins | `vision/calibration/reliability_followup.py` | `vision/results/fmnist_reliability/` |
| Margin verification (trains 3 networks) | `vision/calibration/verify_safety_margin.py` | `vision/results/fmnist_margin_verification/` (checkpoints git-ignored) |

The calibration and reliability scripts read existing results only. The verification script
trains the three margin picks when their checkpoints are absent. Tests:
`tests/test_calibration.py`.
