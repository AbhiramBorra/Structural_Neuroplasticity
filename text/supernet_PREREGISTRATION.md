# AG News supernetwork: preregistration

**Fill this in and save it before running `--phase train`.** The run records this file's SHA-256
in `results.json` (`experiment.preregistration`). Editing the file after training starts breaks
the match, and that is the point: the rules below must be fixed before you see any results.

Config: `text/configs/agnews_supernet.json`. Fashion-MNIST examples of the same document:
`vision/supernet_v2/PREREGISTRATION.md`.

Date written: ____ (before training)

## Fixed choices (defaults from the config; change the config *and* this file together, before training)

| | Value | Why |
|---|---|---|
| Input | Frozen MiniLM-L6-v2 embeddings (384-d, standardized), static, repeated for T = 25 timesteps | Same as Part 1, so the Part 1 primary is a valid reference |
| Candidate widths per layer | {32, 64, 128, 256, 512, 800} (36 subnets) | Fashion-MNIST selected the smallest v1 width (128), so the grid starts lower |
| Sandwich rule | largest + smallest + 2 random per step; Adam 1e-3, cosine decay, batch 128, 10 epochs | Same as Fashion-MNIST |
| Accuracy tolerance | within **1.0 point** of the largest subnet's inherited validation accuracy | 10k validation samples: one standard error ≈ 0.27 points at 92% |
| Compute constraint | none; lowest synaptic operations among feasible candidates | Same as Fashion-MNIST |
| Independent controls | 32², 128², 512², 800², 32×800, 800×32, + selected | Small, medium, large and asymmetric |
| Ranking check | Kendall τ-b ≥ 0.5 on every seed (inherited vs independent validation accuracy) | Same threshold as Fashion-MNIST; do not change it after seeing results |

## Your notes before training (optional)

- Expected outcome:
- Any deviation from the defaults, and why:
