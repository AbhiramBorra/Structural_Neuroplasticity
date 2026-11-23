# Result schema (`snn-realloc-results/1.0`)

Every experiment run with `python run.py --config ...` writes one file:

```
<modality folder>/results/<experiment>/results.json
<modality folder>/results/<experiment>/checkpoints/primary_seed<S>.pt, rates_seed<S>.pt
<modality folder>/results/<experiment>/plots/firing_rate_hist.png, comparisons.png, learning_curves.png
```

The modality folder is `vision/`, `text/` or `audio/`, so the text experiment writes to
`text/results/agnews_minilm_v1/`. A config can override the location with `output_root`.

All modalities use the same field names. `schema.validate(results)` lists any missing
field, and `schema.cross_modal([...])` builds one table from any number of results files:

```bash
python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json --out summary
```

The command prints a markdown table and writes `summary.md` and `summary.json`.

**Units.** Accuracies, rates and fractions are stored as fractions (0.873, not 87.3).
Comparisons between methods are stored in accuracy **points**. Firing rates are spikes per
neuron per timestep. Times are in seconds.

The original Fashion-MNIST `vision/fmnist_original/results.json` predates this schema and is
kept unchanged.

## Top level

| Field | Content |
|---|---|
| `schema_version` | `"snn-realloc-results/1.0"` |
| `experiment` | Provenance (below) |
| `status` | `phases_completed` (e.g. `["0","0b","1"]`), `stopped` (null, or `{phase, condition, detail}`), `warnings`, `overrides` |
| `per_seed` | `{"0": {...}, "1": {...}}`: everything measured, per seed |
| `aggregate` | Means, std, 95% CIs and paired comparisons across seeds (recomputed on every save) |
| `decisions` | `kill_test`, `safe_sets`, `hypotheses` (outcome per comparison), `equivalence_margin_pts` |

## `experiment`

| Field | Content |
|---|---|
| `name`, `modality` | From the config (`modality` is `image`, `text`, `audio` or `synthetic`) |
| `dataset` | `name, modality, input_type ("static" \| "temporal"), n_features, n_classes, timesteps, input_shape, class_names, split_sizes, manifest_sha256` |
| `dataset_manifest` | Provenance: source, preprocessing, split seed, per-split SHA-256 and class counts |
| `config` | The full config after defaults are merged in: the explicit experiment configuration |
| `created_utc`, `git_commit`, `git_dirty`, `device`, `versions` | Reproducibility metadata |

## `per_seed[S].primary` (Phase 0)

| Field | Content |
|---|---|
| `params_total` | Weights + biases of the primary network |
| `train_seconds`, `eval_seconds` | Training time; profiling and evaluation time |
| `history[]` | Per epoch: `epoch, train_loss, val_acc, lr_end` |
| `acc.val`, `acc.test` | Primary accuracy |
| `firing.layer1 / layer2` | Firing-rate distribution on train: `hist_edges` (log-spaced, 1e-4 to 1), `hist_counts`, `n_zero`, `n_neurons`, `mean_rate`, `quantiles.p10..p90` |
| `dormancy` | `layer1 / layer2 / both: {count, frac}` at `rate_threshold`, plus `by_threshold["0" \| "0.001" \| "0.01" \| "0.05"]` |
| `margins.val / test` | Top-2 margin summaries for `correct` and `wrong` predictions (`mean, p10, p25, median, p75, p90, n`) |
| `oracle.val / test` | `curve[]` (`target_frac, tau, routed_frac, oracle_acc`) and `gain_pts_at_0.2` |
| `error_recall_lowest.val / test` | Share of errors that fall in the lowest-margin 20% |
| `kill_test` | `dormant_frac`, `oracle_gain_pts_val`, `passed` (this seed) |

## `per_seed[S].verify` (Phase 0b)

| Field | Content |
|---|---|
| `aggregation_check` | Spike totals from batched vs. one-at-a-time evaluation (must be equal) |
| `jaccard_train_vs_val[thr]` | `layer1, layer2`: overlap of the dormant sets measured on train and on val |
| `ablation[thr].L1_only / L2_only / both` | `n_silenced_L1/L2`, and per split (`val`, `test`): `acc_intact, acc_ablated, delta_acc_pts, pred_flip_rate, logit_mean_abs_change, logit_max_abs_change` |
| `safe_threshold` | Largest candidate threshold within the val-accuracy budget (null if none) |
| `n_dormant_safe`, `val_delta_pts_at_safe` | Size of the safe set; its val cost |
| `eval_seconds` | Runtime |

## `per_seed[S].specialists[config]` (Phase 1)

`config` is one of `recycled_hard`, `recycled_uniform`, `new_hard`, `new_uniform` (and
optionally `random_hard`).

| Field | Content |
|---|---|
| `kind`, `regime`, `init`, `safe_threshold` | `dormant`/`new`/`random`; `hard`/`uniform`; `reinit` |
| `n_specialist` | Specialist neurons per layer |
| `params` | `primary_total`, `primary_active` (the pruned or intact primary actually used), `specialist_trainable`, `network_total` |
| `hard_pool` | `n, margin_threshold, primary_acc_on_hard, primary_acc_on_train, share_of_train_errors` |
| `budget` | `steps_per_epoch, epochs, batch_size, total_updates, lr` (identical across configs of a seed) |
| `best_epoch` | Checkpoint chosen on val |
| `selected` | `tau, alpha, val_acc, val_acc_primary` (chosen on val) |
| `curves[]` | Per epoch (0 = before training): `train_loss`; `train` and `val`, each with `acc, correction_rate, damage_rate` (specialist always on); `val_gated_acc_best_tau` |
| `freeze_checks_passed` | Number of bit-exactness checks of the frozen primary (epochs + 1) |
| `recruited_rate_test` | Mean firing rate of the specialist neurons on test |
| `runtime` | `train_seconds, eval_seconds` |
| `test.primary / always_on / gated / random_routing` | Metric block (below) |
| `test.oracle` | `acc, routing_frac`: perfect correction of the routed samples |

### Metric block (identical field names for every method and modality)

| Field | Meaning |
|---|---|
| `acc` | Test accuracy |
| `n_corrected`, `correction_rate` | Primary errors that become correct (count; share of primary errors) |
| `n_damaged`, `damage_rate` | Primary-correct predictions that become wrong (count; share of primary-correct) |
| `routing_frac` | Share of samples sent to the specialist (0 for `primary`, 1 for `always_on`) |
| `error_recall` | Share of primary errors that are routed |
| `hard_acc` | Accuracy on test samples whose primary margin is below the hard-pool threshold |
| `spikes_per_sample`, `synops_per_sample` | As deployed. For `gated`: the primary pass for everyone plus a full second pass for routed samples. `always_on` is a single pass. |
| `spikes_per_sample_cached`, `synops_per_sample_cached` | Gated cost if the frozen primary's spikes are reused, so routed samples pay only for the specialist |

**Synaptic operations** = input events × fan-out into layer 1, plus layer-1 spikes × fan-out
into layer 2, plus layer-2 spikes × number of classes. Input events are counted as follows:

- **Static input:** each nonzero feature counts at every timestep, as in the original study.
- **Temporal input:** each nonzero entry counts once.

These are proxies. They are not energy measurements.

## `aggregate`

| Field | Content |
|---|---|
| `primary` | `acc.val/test`, `dormant_frac.layer1/layer2/both`, `oracle_gain_pts_val`, `train_seconds` |
| `verify` | `safe_threshold_per_seed`, `val_delta_pts_at_safe` |
| `specialists[config]` | `methods[method][field]` for every metric field; `train_seconds`, `eval_seconds`, `best_epoch`, `specialist_trainable` |
| `comparisons[id]` | `A, B, question, seeds, per_seed` (differences in points), `n, mean, std, sem, ci95, n_positive, n_negative, n_zero, sign_flip_p, outcome` |

Every summary holds `n, mean, std, sem, ci95, per_seed`. The comparison IDs, their
questions and the outcome rule are defined in `PROTOCOL.md` and `core/schema.py` (`COMPARISONS`).
