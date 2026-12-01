| Experiment | Modality | Input | Seeds | Status | Primary test acc | Dormant (both layers) | Pruned primary | Recycled hard, gated | Recycled uniform, gated | New hard, gated | Routed | SynOps primary / gated / always-on (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fmnist_v2 | image | static | 5 | complete | 89.11 ± 0.05 | 41.77 ± 1.49% | 89.02 ± 0.13 | 88.95 ± 0.13 | 88.85 ± 0.24 | 89.03 ± 0.16 | 17 ± 19% | 5.06/6.97/9.99 |
| agnews_minilm_v1 | text | static | 5 | complete | 91.54 ± 0.11 | 34.91 ± 0.58% | 91.44 ± 0.10 | 91.35 ± 0.20 | 91.50 ± 0.12 | 91.53 ± 0.10 | 24 ± 14% | 9.15/12.03/12.67 |
| shd_T100_v1 | audio | temporal | 5 | complete | 76.04 ± 0.64 | 27.85 ± 2.23% | 76.00 ± 0.68 | 76.10 ± 0.44 | 76.03 ± 0.65 | 76.03 ± 0.61 | 44 ± 24% | 8.14/12.97/10.58 |

| Experiment | Comparison | Mean diff (pts) | 95% CI | Outcome |
|---|---|---|---|---|
| fmnist_v2 | C1_specialist_vs_primary | -0.07 | [-0.33, +0.19] | inconclusive |
| fmnist_v2 | C2_recycled_vs_new | -0.08 | [-0.34, +0.19] | inconclusive |
| fmnist_v2 | C2b_recycled_vs_new_always_on | -0.04 | [-0.18, +0.10] | equivalent |
| fmnist_v2 | C3_hard_vs_uniform_recycled | +0.10 | [-0.31, +0.51] | inconclusive |
| fmnist_v2 | C4_hard_vs_uniform_new | +0.04 | [-0.08, +0.17] | equivalent |
| fmnist_v2 | C5_gated_vs_always_on | -0.07 | [-0.20, +0.06] | equivalent |
| fmnist_v2 | C6_new_vs_primary | -0.08 | [-0.26, +0.10] | inconclusive |
| agnews_minilm_v1 | C1_specialist_vs_primary | -0.09 | [-0.33, +0.15] | inconclusive |
| agnews_minilm_v1 | C2_recycled_vs_new | -0.19 | [-0.35, -0.03] | contradicted |
| agnews_minilm_v1 | C2b_recycled_vs_new_always_on | -0.06 | [-0.12, -0.01] | contradicted |
| agnews_minilm_v1 | C3_hard_vs_uniform_recycled | -0.15 | [-0.37, +0.06] | inconclusive |
| agnews_minilm_v1 | C4_hard_vs_uniform_new | -0.00 | [-0.15, +0.15] | equivalent |
| agnews_minilm_v1 | C5_gated_vs_always_on | -0.09 | [-0.17, -0.01] | contradicted |
| agnews_minilm_v1 | C6_new_vs_primary | -0.00 | [-0.06, +0.06] | equivalent |
| shd_T100_v1 | C1_specialist_vs_primary | +0.11 | [-0.42, +0.63] | inconclusive |
| shd_T100_v1 | C2_recycled_vs_new | +0.07 | [-0.33, +0.47] | inconclusive |
| shd_T100_v1 | C2b_recycled_vs_new_always_on | +0.07 | [-0.15, +0.29] | inconclusive |
| shd_T100_v1 | C3_hard_vs_uniform_recycled | +0.07 | [-0.31, +0.45] | inconclusive |
| shd_T100_v1 | C4_hard_vs_uniform_new | +0.05 | [-0.26, +0.36] | inconclusive |
| shd_T100_v1 | C5_gated_vs_always_on | -0.01 | [-0.21, +0.19] | equivalent |
| shd_T100_v1 | C6_new_vs_primary | -0.01 | [-0.12, +0.10] | equivalent |
