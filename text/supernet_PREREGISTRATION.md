# AG News supernetwork: preregistration

**Fill this in and save it before running `--phase train`.** The run records this file's SHA-256
in `results.json` (`experiment.preregistration`). Editing the file after training starts breaks
the match, and that is the point: the rules below must be fixed before you see any results.

Config: `text/configs/agnews_supernet.json`. Fashion-MNIST examples of the same document:
`vision/supernet_v2/PREREGISTRATION.md`.

Date written: 2026-12-01 (before training)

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

- Expected outcome: In Part 1 (agnews_minilm_v1), layer 1 had 0% dormant neurons while layer 2 had ~69.8% dormant neurons (<0.01 spikes/timestep) and safe sets were layer-2 only (552-573 neurons). We expect narrower layer-2 widths or asymmetric architectures (wider layer 1 than layer 2) may fall within the 1.0-point validation tolerance, and small overall widths may also perform closely given ~91.8% primary validation accuracy.
- Any deviation from the defaults, and why: None - using all defaults in text/configs/agnews_supernet.json on Apple Silicon M5 Pro (MPS, plus CPU inference timing).
