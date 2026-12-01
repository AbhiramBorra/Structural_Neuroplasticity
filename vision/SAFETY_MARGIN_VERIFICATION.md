# Safety-margin verification: does a +0.25-point margin make the 49-candidate search more reliable? (Fashion-MNIST v2)

**Post hoc exploratory verification. Not preregistered.**

**Rule.** It is unchanged from `vision/RELIABILITY_FOLLOWUP.md`. Select on inherited-weight
*validation* accuracy over the 49 v2 candidates:
- accuracy ≥ inherited 800×800 − 1.0 + δ;
- SynOps ≤ 70% of 800×800;
- fewest parameters among the candidates that pass.

δ = 0 is the original rule and δ = 0.25 the margin rule.

**Controls.**
- **Fixed in advance:** the selection rule, grid, tolerance, margin and training settings were
  all set before training. Nothing was tuned on these results.
- **No supernetwork retraining:** the supernetwork was not retrained.
- **Validation only:** the test split was never evaluated for the new runs.
- **Existing artifacts untouched:** the v2, calibration and reliability files are unchanged.

**Files.**
- Script: `vision/calibration/verify_safety_margin.py`.
- Output: `vision/results/fmnist_margin_verification/verification_results.json`.
- Checkpoints: `.../checkpoints/`, which git ignores.

## 1. Selections and whether independent results already existed

| Seed | Original pick (δ = 0) | +0.25 pick | Existing independent result for the +0.25 pick? |
|---|---|---|---|
| 0 | 128×64 | 256×32 | none (no checkpoint, no evaluation) → trained |
| 1 | 96×32 | 96×128 | none → trained |
| 2 | 96×32 | 96×64 | none → trained |

The original picks are the v2 preregistered selections, which already have independent
benchmarks.

**Protocol.** The three new architectures were trained with exactly the v2 benchmark code path,
`core.supernet_protocol.phase_benchmark`:
- torch and numpy seeded with the run seed;
- `SNN.from_config`;
- `train_standalone` with the v2 `supernet` settings (10 epochs, Adam with learning rate
  1e-3, cosine schedule, batch 128);
- the same seed-specific data order and the same splits. The dataset manifest SHA-256 matches
  the v2 run.

Environment: same device, Python, torch, snnTorch and numpy versions as v2.

**Pipeline check, no training involved.** Re-profiling the existing v2 checkpoints of each seed's
original pick and of 800×800 reproduced their recorded validation accuracy exactly on all three
seeds (for example seed 0: 88.27 → 88.27 and 90.07 → 90.07).

## 2. Independent validation results

Bar = independently trained 800×800 validation accuracy − 1.0 (same seed). SynOps are
independent validation SynOps as a share of independent 800×800.

| Seed | Rule | Architecture | Params | SynOps vs ref | Inherited val | **Independent val** | Bar | Margin to bar | Feasible? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | original | 128×64 | 109,386 | 14.5% | 88.30 | 88.27 | 89.07 | −0.80 | **no** |
| 0 | +0.25 | 256×32 | 209,514 | 28.1% | 88.57 | **89.20** | 89.07 | +0.13 | **yes** |
| 1 | original | 96×32 | 78,794 | 10.1% | 87.60 | 88.77 | 88.63 | +0.13 | **yes** |
| 1 | +0.25 | 96×128 | 89,066 | 10.9% | 87.87 | **88.60** | 88.63 | −0.03 | **no** |
| 2 | original | 96×32 | 78,794 | 10.3% | 87.80 | 88.07 | 88.50 | −0.43 | **no** |
| 2 | +0.25 | 96×64 | 82,218 | 10.6% | 88.30 | **88.33** | 88.50 | −0.17 | **no** |

Every architecture meets the 70% SynOps ceiling, so accuracy decides feasibility every time.

## 3. Did the margin improve independently verified feasibility?

**No.**

| | Original rule | +0.25 margin |
|---|---|---|
| Independently verified feasible | **1 of 3** (seed 1) | **1 of 3** (seed 0) |

- **Seed 0: fixed.** 256×32 clears the bar by 0.13 points, where 128×64 missed by 0.80.
- **Seed 1: broken.** 96×128 misses by 0.03 points, which is **one validation sample out of
  3,000**. The original 96×32 had passed by 0.13.
- **Seed 2: still infeasible.** 96×64 misses by 0.17, closer than 96×32 (−0.43) but still
  short.

**Contrast with the audited-only result.** In the audited-only analysis, the same margin gave 3
of 3. That pool held only the 9 audited architectures, and the margin moved selection to
128×128 or 256×256. Over the full 49-candidate grid, the margin instead selects close
neighbours of the original pick (for example 96×32 → 96×64 or 96×128). Those neighbours sit
just as near the bar. So the audited-only result does not carry over to the real search.

## 4. Changes in size and compute (+0.25 pick vs original pick)

| Seed | Params | SynOps (independent, share of ref) |
|---|---|---|
| 0 | 109,386 → 209,514 (×1.92) | 14.5% → 28.1% (×1.94) |
| 1 | 78,794 → 89,066 (×1.13) | 10.1% → 10.9% (×1.08) |
| 2 | 78,794 → 82,218 (×1.04) | 10.3% → 10.6% (×1.03) |

The one fixed seed nearly doubled its size. The other two picks barely grew, and neither became
reliable.

## 5. Additional training cost

- **Additional runs: 3** independent trainings, one per seed. No existing checkpoint could be
  reused.
- **Measured wall-clock time: 2,002 s** (787, 684 and 532 s). The machine was in a slow state
  during these runs:
  - mean CPU load was 27–30%, and the GPU was found in a low-power state afterwards;
  - clean v2 independent trainings took about 165 s each, so these runs were 3–5× slower;
  - at clean v2 speed, the same work is about 3 × 165 ≈ 500 s.
  - The slowdown affects cost only, not accuracy (`KNOWN_LIMITATIONS.md` §3).
- **In units of independent trainings:** verification adds **3** to the v2 budget. That is
  about 4.5 for supernetwork plus search, plus 3, so roughly 7.5 against an estimated 49 for
  the full grid.

## 6. Interpretation

- **No reliability gain.** A fixed +0.25-point margin did **not** improve the reliability of
  selection across the full 49-candidate search. Independently verified feasibility stayed at
  1 of 3 seeds, and which seed succeeded changed.
- **The cause is the same boundary noise found in the reliability follow-up.**
  - **The margin cannot buy distance from the bar.** Fashion-MNIST candidates are densely
    packed in accuracy. A 0.25-point margin on inherited accuracy shifts selection to the next
    candidate that clears the raised bar, and that candidate also sits within a few tenths of a
    point of the true bar.
  - **The verdicts are within noise.** Five of the six verdicts here fall within one
    validation standard error (0.57 points) of the bar. Seed 1's failure is one sample.
- **What would need testing.** A margin large enough to escape this noise (≥ 0.5 points, about
  one SE) might behave differently. It would cost 2–3× the parameters in this grid
  (`RELIABILITY_FOLLOWUP.md` §2.1), and it would need its own verification runs. That was not
  done here.

## 7. Limitations

- **Three seeds and three new runs.** A 1-of-3 versus 1-of-3 comparison cannot detect any
  realistic effect size, and no statistical claim is made either way.
- **Noisy ground truth.**
  - Each verdict rests on one independent training of the pick and one of 800×800, each with
    about ±0.57 points of validation noise.
  - A rerun with a different training seed could flip seeds 1 and 2, or seed 0, in either
    direction.
- **Post hoc.** δ = 0.25 was chosen after the reliability follow-up. The audited-only result
  that motivated it was itself post hoc.
- **Fashion-MNIST only.** All candidates lie within about 3 points, so the 1-point bar is
  crowded. On a dataset with a wider spread (SHD: about 15 points), margins could behave
  differently.
- **Still no full-grid ground truth.** On each seed, 39 of the 49 candidates still have no
  independent result (9 audited plus 1 new run per seed). The smallest truly feasible
  architecture remains unknown.
- **Cost figures are noisy.** Wall-clock times were inflated by machine state. The count of
  independent trainings is the reliable cost measure.
