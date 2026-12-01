# Proposal vs implementation: "Finding Minimally Sufficient Spiking Neural Networks"

**The proposal's question:** can a weight-sharing supernetwork reliably and cheaply find the
smallest SNN that meets an accuracy constraint and a SynOps constraint, and does limited
calibration make those selections more reliable?

**Sources:**
- `proposal.pdf`;
- `vision/SUPERNET_REPORT.md` (v1), `vision/SUPERNET_V2_REPORT.md` (v2) and
  `vision/CALIBRATION_REPORT.md` (new, post hoc);
- the SHD pilot on the unmerged teammate branch `origin/prisha-audio` (commit `0e12d27`; read
  only, not modified).

## 1. Checklist

| # | Proposal item | Status | What exists, and how it differs |
|---|---|---|---|
| 1 | Weight-sharing supernetwork training | **Completed (changed)** | `core/supernet.py`. Prefix-sliced 2-layer LIF supernetwork with the sandwich rule. Fashion-MNIST v1 (3 seeds) and v2 (3 seeds); SHD pilot (1 seed). The proposal's supernetwork was 2×256 with an optional second layer, on SHD. |
| 2 | Search under accuracy **and** SynOps constraints | **Changed → restored post hoc** | Every v1, v2 and SHD-pilot search used an accuracy tolerance only (lowest SynOps among feasible) and **no SynOps ceiling**. The proposal's rule (≤ 1 pt drop, ≤ 70% SynOps, fewest parameters) is now applied to the existing v2 measurements, as a **post hoc** analysis (section 2). |
| 3 | Inherited vs independent accuracy | **Completed** | v2: 9 independently trained architectures × 3 seeds. Penalty +0.5 to +1.1 points on average; +0.67 test at 800×800 (CI 0.14–1.20). |
| 4 | Ranking correlation | **Completed** | v1: Kendall τ = 0.00 / 0.67 / 0.33 (failed; near-tied grid). v2: 0.80 / 0.65 / 0.70 (passed the preregistered τ ≥ 0.5). SHD pilot: 1.0 on 6 architectures, 1 seed. |
| 5 | Search efficiency vs independent training | **Completed (estimate)** | v2: supernetwork plus search took about 4.5 independent trainings, against an estimated 49 for the full grid (about 11×). The full grid was **not** trained; the 49-training cost is a linear-fit estimate. Reported in wall-clock seconds, not GPU-hours. |
| 6 | Calibrated selection | **Completed (post hoc), negative** | `vision/CALIBRATION_REPORT.md`. Calibration with constant bias or ridge-linear, using k = 2–4 of the audited architectures, lowers prediction error on every seed. It does **not** reduce feasibility misclassifications on every seed (better on 2, worse on 1). |
| 7 | Feasibility rate and selection reliability | **Partially completed** | The v2 picks, independently trained, meet the proposal's 1-point rule on **1 of 3 seeds**. Rates for calibrated picks are known only when the pick is an audited architecture. |
| 8 | Size gap vs true smallest feasible | **Partially completed** | Known only within the 9 audited architectures per seed. The true smallest feasible architecture among all 49 (or the proposal's 12) is **unknown**, because exhaustive training was not done. |
| 9 | SHD experiments | **Partially completed** | Part 1 (dormancy and recycling, 5 seeds) is complete. Supernetwork: **one-seed exploratory pilot** on `origin/prisha-audio`, not merged. The 3-seed SHD run has not been done. |
| 10 | Depth, width and timestep search | **Changed (width only)** | The proposal searched depth {1, 2} × width {64, 128, 256} × timesteps {8, 16}, 12 candidates. The implementation searches two hidden widths only: 7 × 7 = 49 candidates on Fashion-MNIST v2 and 6 × 6 = 36 on SHD. Depth is fixed at 2, and timesteps at 25 (Fashion-MNIST) or 100 (SHD). |

**Other changes:**
- **Dataset.** The primary dataset became Fashion-MNIST instead of SHD.
- **Widths.** The widths go up to 800, not 256.
- **Exhaustive baseline.** The proposal's exhaustive baseline (train all 12 candidates) was
  replaced by 9 audited architectures out of 49.
- **Final verification.** The proposal's "train or fine-tune the pick and check it" step was
  done by independent training of the pick (no fine-tuning).
- **Optional extra.** The optional weighted accuracy–SynOps objective was not attempted.

## 2. The proposal's dual-constraint rule on Fashion-MNIST v2 (post hoc, not preregistered)

**Rule:** validation accuracy ≥ reference − 1.0 point **and** SynOps ≤ 70% of the reference,
then the fewest parameters among feasible candidates. The reference is 800×800 under the same
accuracy source. Validation split only. No retraining.

| Seed | Accuracy source | Reference acc | Feasible | Selected (params, SynOps vs reference) | Checked by independent training |
|---|---|---|---|---|---|
| 0 | Raw inherited (49) | 89.23 | 20 | 128×64 (109k, 14%) | **infeasible** (88.27 vs threshold 89.07) |
| 0 | Calibrated, k = 3, bias / linear | — | varies | most often 128×64 (41/56) / 128×32 (22/56) | 25% of audited picks feasible |
| 0 | Independent (9 audited) | 90.07 | 256², 512² | **256×256** (269k, 31%) | ground truth (audited only) |
| 1 | Raw inherited (49) | 88.50 | 27 | 96×32 (79k, 10%) | **feasible** (88.77 vs 88.63) |
| 1 | Calibrated, k = 3, bias / linear | — | varies | most often 96×32 (25/56) / 96×32 (21/56) | 100% of audited picks feasible |
| 1 | Independent (9 audited) | 89.63 | 6 | **64×64** (55k, 7%) | ground truth (audited only) |
| 2 | Raw inherited (49) | 88.73 | 28 | 96×32 (79k, 10%) | **infeasible** (88.07 vs 88.50) |
| 2 | Calibrated, k = 3, bias / linear | — | varies | most often 96×32 (21/56) / 64×64 (16/56) | 54% / 66% of audited picks feasible |
| 2 | Independent (9 audited) | 89.50 | 64², 128², 256², 512² | **64×64** (55k, 7%) | ground truth (audited only) |

The full table, with every calibrated pick, is in
`vision/results/fmnist_calibration/dual_constraint_table.md`.

- **Same picks as v2.** With raw inherited accuracy, the dual rule picks exactly the
  preregistered v2 architectures, because **the 70% SynOps ceiling never binds on
  Fashion-MNIST.** Every pick uses 5–27% of the reference SynOps.
- **The v2 results are unchanged.** v2's preregistered rule, selections and outcomes stay as
  reported; this table is an additional, post hoc view.

## 3. SHD supernetwork status (`origin/prisha-audio`, read only)

| Item | Value |
|---|---|
| Scope | Exploratory pilot, **seed 0 only**, 36 candidates, accuracy tolerance 2.0 points (the SHD config), no SynOps ceiling |
| Validation | Preregistration SHA-256 matches the file on the branch. Phases train, search, benchmark and timing are all complete. The numbers below match the branch's `audio/SHD_REPORT.md`. |
| Selected | 384×384, inherited val 91.35%, threshold 91.22% |
| Reduction vs 800×800 | Parameters 425k vs 1,218k (**35%**); val SynOps 4.01M vs 10.15M (**40%**) |
| Independent check | 384×384: 93.22% val / 76.99% test; 800×800: 94.20% / 77.30% |
| Agreement | Kendall τ = 1.0 on 6 audited architectures. Penalty +0.98 to +3.67 val points (larger than Fashion-MNIST). |
| Cost | Supernetwork plus search took about 4.5 independent trainings; the 36-candidate grid is estimated at about 36 (about 8×) |

**Provenance gaps:**
- **Unpublished commit:** the run's recorded commit `a62b779` is not on any pushed branch, and
  the working tree was dirty (the preregistration was copied in uncommitted).
- **Mac cross-check missing from git:** the Mac cross-check (which selected 256×512) is quoted
  from a run log that is not in the repository.

**Proposal rule on the same pilot (post hoc, 1 seed; not the teammate's analysis):**
- **Raw inherited accuracy:** with the 1-point and 70%-SynOps rule, only 384×800 and 512×512
  are feasible. The pick is **384×800** (593k parameters, 60% SynOps).
- **The SynOps ceiling excludes candidates here,** unlike on Fashion-MNIST: 512×800, 800×512
  and 800×800 pass on accuracy alone. It does not change the pick, which is 384×800 either way.
- **Independently trained (6 audited):** only 384×384 is feasible, 0.98 points below 800×800.

**SHD architecture search is still incomplete:** one seed, not merged, and no 3-seed run. No
SHD run was started for this report.

## 4. Remaining gaps (not implemented, by design)

| Proposal element | Status | What would be needed |
|---|---|---|
| 1 vs 2 hidden layers | Missing | Supernetwork support for skipping layer 2 (a new readout path) and retraining |
| Timesteps {8, 16} | Missing | Training with sampled T, or separate supernetworks per T. Inherited weights were trained at a single T, so evaluating at other T without retraining would not be a fair estimate. |
| Exhaustive training of every candidate | Missing | 49 (Fashion-MNIST) or 36 (SHD) independent trainings per seed, about 8,100 s per seed on Fashion-MNIST (estimated) |
| Calibration-set-size ablation | **Done** (k = 2, 3, 4, existing data) | — |
| Search-dimension ablation | Missing | Depends on depth and timestep support |
| Fine-tuning ablation | Missing | Fine-tuning runs for the selected subnets |
| SHD as the primary dataset, 3 seeds | Missing | The `audio/configs/shd_supernet.json` run (teammate) |
| GPU-hours | Partial | Wall-clock seconds are recorded; timing on this machine is noisy (`KNOWN_LIMITATIONS.md` §3) |

**Why the current experiment is still informative:**
- **Width carries most of the cost.** Width is the dimension that drives parameters and most
  SynOps.
- **The grid is denser.** 49 candidates instead of 12 gives finer resolution and a harder
  ranking test.
- **The ground-truth subset is the right kind.** The proposal's own reliability question (how
  often an inherited-weight "feasible" pick is truly feasible) can be answered on that subset.

**What remains unanswered:**
- whether depth or timestep choices change the conclusions;
- the true smallest feasible architecture in any full search space;
- whether calibration helps on SHD, where candidates differ by up to 15 points.

## 5. What we can accurately claim in the final presentation

1. **A weight-sharing SNN supernetwork can rank architectures cheaply when they differ
   enough.**
   - Fashion-MNIST v2: Kendall τ 0.65–0.80 on 3 seeds, at about 4.5 independent trainings of
     cost.
   - It cannot reliably rank near-tied ones (v1 failed: τ 0.00–0.67).
2. **Inherited weights understate accuracy** by about 0.5–1.1 points on Fashion-MNIST and 1–3.7
   points on SHD (1 seed), and the understatement varies by architecture.
3. **The selections were optimistic.**
   - Checked by independent training against the proposal's 1-point rule, the uncalibrated
     search's pick was feasible on 1 of 3 Fashion-MNIST seeds.
   - The selections were valid under the v2 preregistered rule, which is relative to the
     inherited reference. Present both.
4. **Calibration (post hoc):**
   - Using 2–4 independently trained architectures improves accuracy estimates on every seed.
   - It does **not** consistently improve selection: fewer misclassifications on 2 of 3 seeds,
     more on 1.
   - It cannot change the ranking.
   - **This is a negative result,** and it should be presented as one.
5. **The SynOps ceiling** (70%) did not bind on Fashion-MNIST; the accuracy constraint
   decides. On the SHD pilot it excludes some candidates but does not change the pick (1 seed).
6. **SHD architecture search is exploratory** (1 seed). The pilot selected an architecture with
   35% of the parameters and 40% of the SynOps of 800×800, about 0.3 test points lower when
   trained independently.

**Do not claim:**
- that the search finds the true smallest feasible SNN;
- that calibration improves reliability;
- any depth or timestep results;
- any energy savings (SynOps are a proxy);
- multi-seed SHD architecture-search results;
- comparisons of raw accuracy across datasets.
