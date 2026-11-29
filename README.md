# Dormant-neuron reallocation in spiking neural networks

This project asks how much of a spiking network's capacity a task actually needs, and
whether the surplus can be put to better use. There are two experiments, both run on vision,
text and audio with the same shared code:

1. **Dormancy and reallocation.** Instead of pruning neurons that (almost) never fire, freeze
   the trained network and retrain those dormant neurons as a specialist that corrects
   low-confidence predictions. This was the original Fashion-MNIST study.
2. **Weight-sharing supernetwork.** Train one maximum-width network whose narrower subnets
   share its weights. Search the 36 width combinations on validation, and find the cheapest
   one that still meets an accuracy target.

## Layout

| Folder | Contents |
|---|---|
| `core/` | The shared pipeline, identical for every modality: the SNN model, masks and exact freezing, profiling, training loops, specialist setup, the dataset interface, the dormancy protocol, the weight-sharing supernetwork (`supernet.py`), architecture search (`search.py`, `supernet_protocol.py`), the result schemas and plots |
| `vision/` | Fashion-MNIST adapter, configs, split manifests, results; `SUPERNET_REPORT.md` (supernetwork v1) and `SUPERNET_V2_REPORT.md` (v2, with `supernet_v2/`: preregistration, dormancy revisit, v1-v2 comparison); `fmnist_original/` holds the original study (code, `REPORT.md`, `results.json`, plots, checkpoints) |
| `text/` | AG News adapter (frozen sentence embeddings), config, manifest, results, `TEXT_HANDOFF.md` |
| `audio/` | Spiking Heidelberg Digits adapter, config, manifest, results, `AUDIO_HANDOFF.md` |
| `tests/` | Regression tests against the original code, framework tests and adapter tests |
| `data/` | Downloaded datasets and caches (not versioned) |

Start with:

- `PROTOCOL.md`: the shared procedures for both experiments, with decision rules and stop conditions.
- `RESULTS_SCHEMA.md`: what each results file contains.
- `MIGRATION.md`: what the refactor changed and how compatibility was checked.
- The handoff for your modality: `text/TEXT_HANDOFF.md` or `audio/AUDIO_HANDOFF.md`.

## Commands

All commands run from the repository root.

Run an experiment with the shared protocol:

```bash
python run.py --config text/configs/agnews_minilm.json --phase all
```

Train the supernetwork, search it and benchmark it:

```bash
python run.py --config vision/configs/fmnist_supernet.json --phase all
```

The Fashion-MNIST v2 run uses a smaller width grid (down to 32), a wider ranking audit and a
`timing` phase. Its preregistration is `vision/supernet_v2/PREREGISTRATION.md`, the report is
`vision/SUPERNET_V2_REPORT.md`, and `vision/supernet_v2/dormancy_revisit.py` re-runs the
dormancy analysis on the better-trained network:

```bash
python run.py --config vision/configs/fmnist_supernet_v2.json --phase all
```

Build one table across modalities (dormancy experiments):

```bash
python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json
```

Run the original Fashion-MNIST study (it writes into `vision/fmnist_original/`):

```bash
python run.py --phase 0
```

Before running or reporting supernetwork results, read `KNOWN_LIMITATIONS.md` (inherited-weight
penalties, modality-specific configs, timing noise, synaptic operations vs. energy).

Run the tests (the regression tests take about 6 minutes):

```bash
python -m pytest
```
