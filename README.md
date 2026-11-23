# Dormant-neuron reallocation in spiking neural networks

This project tests one idea: instead of pruning neurons that (almost) never fire, freeze the
trained network and retrain those dormant neurons as a specialist that corrects the network's
low-confidence predictions. The original study was on Fashion-MNIST; the same protocol now
runs on vision, text and audio.

## Layout

| Folder | Contents |
|---|---|
| `core/` | The shared pipeline, identical for every modality: the SNN model, masks and exact freezing, profiling, training loops, specialist setup, the dataset interface, the protocol, the result schema and plots |
| `vision/` | Fashion-MNIST adapter, configs, split manifests, protocol results; `fmnist_original/` holds the original study (code, `REPORT.md`, `results.json`, plots, checkpoints) |
| `text/` | AG News adapter (frozen sentence embeddings), config, manifest, results, `TEXT_HANDOFF.md` |
| `audio/` | Spiking Heidelberg Digits adapter, config, manifest, results, `AUDIO_HANDOFF.md` |
| `tests/` | Regression tests against the original code, framework tests and adapter tests |
| `data/` | Downloaded datasets and caches (not versioned) |

Start with:

- `PROTOCOL.md`: the shared procedure, decision rules and stop conditions.
- `RESULTS_SCHEMA.md`: what each results file contains.
- `MIGRATION.md`: what the refactor changed and how compatibility was checked.
- The handoff for your modality: `text/TEXT_HANDOFF.md` or `audio/AUDIO_HANDOFF.md`.

## Commands

All commands run from the repository root.

Run an experiment with the shared protocol:

```bash
python run.py --config text/configs/agnews_minilm.json --phase all
```

Build one table across modalities:

```bash
python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json
```

Run the original Fashion-MNIST study (it writes into `vision/fmnist_original/`):

```bash
python run.py --phase 0
```

Run the tests (the regression tests take about 6 minutes):

```bash
python -m pytest
```
