# Dual-constraint selection (post hoc proposal-alignment analysis, not preregistered)

Rule: validation accuracy ≥ reference − 1.0 pt **and** SynOps ≤ 70% of the reference; fewest parameters among feasible. Reference = 800×800 under the same accuracy source. Validation split only (3,000 samples).

| Seed | Accuracy source | Candidates | Reference acc (800×800) | Feasible | Selected | Params | SynOps vs ref | Acc of selection | Verified by independent training? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Raw inherited | 49 | 89.23 | 20 | 128x64 | 109,386 | 14% | 88.30 | yes, **infeasible** |
| 0 | Calibrated (bias, k = 3) | 49 | varies | varies | 128x64 in 41/56 subsets; others: 256x96 (7), 128x512 (4), 256x32 (3), 96x64 (1) | 109,386 | 14% | — | 73% of picks audited |
| 0 | Calibrated (linear, k = 3) | 49 | varies | varies | 128x32 in 22/56 subsets; others: 128x64 (15), 256x96 (7), 96x64 (5), 128x512 (4), 256x32 (3) | 104,938 | 13% | — | 27% of picks audited |
| 0 | Independently trained | 9 audited | 90.07 | 2 (256x256, 512x512) | 256x256 | 269,322 | 31% | 89.27 | ground truth (audited set only) |
| 1 | Raw inherited | 49 | 88.50 | 27 | 96x32 | 78,794 | 10% | 87.60 | yes, feasible |
| 1 | Calibrated (bias, k = 3) | 49 | varies | varies | 96x32 in 25/56 subsets; others: 64x64 (15), 32x800 (7), 128x256 (2), 96x64 (2), 96x128 (2), 128x128 (1), 256x32 (1), 64x32 (1) | 78,794 | 10% | — | 86% of picks audited |
| 1 | Calibrated (linear, k = 3) | 49 | varies | varies | 96x32 in 21/56 subsets; others: 64x64 (17), 32x800 (7), 96x64 (3), 128x256 (2), 64x32 (2), 96x128 (2), 128x128 (1), 256x32 (1) | 78,794 | 10% | — | 82% of picks audited |
| 1 | Independently trained | 9 audited | 89.63 | 6 (32x800, 64x64, 96x32, 128x128, 256x256, 512x512) | 64x64 | 55,050 | 7% | 88.70 | ground truth (audited set only) |
| 2 | Raw inherited | 49 | 88.73 | 28 | 96x32 | 78,794 | 10% | 87.80 | yes, **infeasible** |
| 2 | Calibrated (bias, k = 3) | 49 | varies | varies | 96x32 in 21/56 subsets; others: 64x64 (16), 96x64 (9), 64x32 (5), 32x800 (3), 32x512 (1), 64x96 (1) | 78,794 | 10% | — | 71% of picks audited |
| 2 | Calibrated (linear, k = 3) | 49 | varies | varies | 64x64 in 16/56 subsets; others: 96x64 (16), 96x32 (16), 64x32 (5), 32x800 (1), 32x512 (1), 64x96 (1) | 55,050 | 7% | — | 59% of picks audited |
| 2 | Independently trained | 9 audited | 89.50 | 4 (64x64, 128x128, 256x256, 512x512) | 64x64 | 55,050 | 7% | 88.83 | ground truth (audited set only) |
