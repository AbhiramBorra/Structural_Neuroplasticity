# SHD supernetwork: preregistration

**Fill this in and save it before running `--phase train`.** The run records this file's SHA-256
in `results.json` (`experiment.preregistration`). Editing the file after training starts breaks
the match, and that is the point: the rules below must be fixed before you see any results.

Config: `audio/configs/shd_supernet.json`. Fashion-MNIST examples of the same document:
`vision/supernet_v2/PREREGISTRATION.md`.

Date written: ____ (before training)

## Fixed choices (defaults from the config; change the config *and* this file together, before training)

| | Value | Why |
|---|---|---|
| Input | 700 channels, T = 100 binary frames of 14 ms (t_max 1.4 s), one frame per timestep | Same as Part 1, so the Part 1 primary is a valid reference |
| Candidate widths per layer | {64, 128, 256, 384, 512, 800} (36 subnets) | 20 classes with temporal structure; the smallest sandwich subnet stays at 64 so it does not drag down the largest |
| Epochs | 40 (**set to your Part 1 primary epochs**) | The largest subnet and the independent 800×800 get the same number of updates as the Part 1 primary |
| Sandwich rule | largest + smallest + 2 random per step; Adam 1e-3, cosine decay, batch 128 | Same as Fashion-MNIST |
| Accuracy tolerance | within **2.0 points** of the largest subnet's inherited validation accuracy | Only about 1,225 validation samples: one standard error ≈ 1.1 points at 80% |
| Compute constraint | none; lowest synaptic operations among feasible candidates | Same as Fashion-MNIST |
| Independent controls | 64², 256², 800², 64×800, 800×64, + selected | Small, medium, large and asymmetric, within the 40-epoch budget |
| Ranking check | Kendall τ-b ≥ 0.5 on every seed (inherited vs independent validation accuracy) | Same threshold as Fashion-MNIST; do not change it after seeing results |

## Your notes before training (optional)

- Part 1 primary epochs:
- Expected outcome:
- Any deviation from the defaults, and why:
