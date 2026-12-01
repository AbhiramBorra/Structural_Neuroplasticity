# SHD supernetwork pilot (1 seed, exploratory): preregistration

**Read, edit if needed, and save this before running `--phase train`.** The run records this
file's SHA-256 in `results.json` (`experiment.preregistration`). Editing it after training starts
breaks the match.

Config: `audio/configs/shd_supernet_pilot.json`. This is an **exploratory pilot**, not the
3-seed `shd_supernet_v1` result: its job is to check that the pipeline runs on SHD on an
Apple-silicon Mac (`mps`) and to give a first look at the width/accuracy trade-off. The
official preregistration for the 3-seed run is still `audio/supernet_PREREGISTRATION.md`.

Date written: 2026-11-30 (before training)

## Fixed choices (identical to `shd_supernet.json` except where marked)

| | Value | Why |
|---|---|---|
| Input | 700 channels, T = 100 binary frames of 14 ms (t_max 1.4 s), one frame per timestep | Same as Part 1 |
| Candidate widths per layer | {64, 128, 256, 384, 512, 800} (36 subnets) | As in the main config |
| Epochs | 40 | Part 1 (`shd_T100_v1`, Lucas) used 40 primary epochs |
| Sandwich rule | largest + smallest + 2 random per step; Adam 1e-3, cosine decay, batch 128 | As in the main config |
| Accuracy tolerance | within **2.0 points** of the largest subnet's inherited validation accuracy | ≈ 1,225 validation samples |
| Compute constraint | none; lowest synaptic operations among feasible candidates | As in the main config |
| Independent controls | 64², 256², 800², 64×800, 800×64, + selected | As in the main config |
| Ranking check | Kendall τ-b ≥ 0.5 (inherited vs independent validation accuracy) | As in the main config; with one seed it is reported, not used for any claim |
| **Seeds** | **[0] only** (deviation) | Exploratory pilot |
| **Hardware** | **Apple-silicon GPU (`mps`)**, data stored on the GPU (deviation, speed only) | Numbers will not match a CUDA run bit for bit |

## Notes before training

- Part 1 primary epochs: 40 (val accuracy had plateaued near 94% by epoch ~35 in Lucas's log).
- Part 1 context: on SHD, silencing neurons that fire under ~1 spike per sample cost about
  2.6 validation points (vs ≈0.1 on AG News), mostly in layer 1. If that reflects real use of
  sparse layer-1 neurons, narrow **layer 1** subnets should lose more accuracy than narrow
  **layer 2** subnets (compare 64×800 with 800×64).
- Expected outcome: _(the selected subnet will be noticeably smaller than 800×800 but not the smallest (64×64), unlike Fashion-MNIST, because SHD's rarely-firing neurons still carry information. Narrowing layer 1 (64×800) will cost more accuracy than narrowing layer 2 (800×64).)_
- Any deviation from the defaults, and why: one seed and `mps`, as marked above. Nothing is
  claimed from this pilot; it decides whether the 3-seed run can go ahead on this machine.
