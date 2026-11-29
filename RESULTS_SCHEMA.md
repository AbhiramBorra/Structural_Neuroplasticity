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

---

# Supernetwork results (`snn-supernet-results/1.0`)

Written by configs with `"experiment_type": "supernet"` to
`<modality folder>/results/<experiment>/results.json`. Next to the results file:

- `checkpoints/supernet_seed<S>.pt`: the supernetwork;
- `checkpoints/independent_seed<S>_<w1>x<w2>.pt`: the independently trained subnets;
- `exports/seed<S>_<w1>x<w2>.pt` and `.json`: the selected subnet as a standalone
  `core.model.SNN`, with its verification record.

`core.supernet_protocol.validate(results)` lists missing fields. The provenance block
(`experiment`) is the same as for the dormancy schema, plus `experiment.type = "supernet"` and,
if the config names one, `experiment.preregistration` = `{path, sha256, modified_utc,
recorded_utc}` (recorded when the run is created, before training).

**Machine load.** `train.system_load`, `search.system_load` and `benchmark.system_load` (and
`timing.system_load`) hold `seconds, sample_interval_s, cpu_percent{n, mean, median, p90, max},
gpu_util_percent{...}, busiest_processes_at_start[{name, cpu_percent}], logical_cpus`.

## `per_seed[S].train`

| Field | Content |
|---|---|
| `history[]` | Per epoch: `train_loss_avg_over_subnets`, `lr_end`, `elapsed_s`, and `val["<w1>x<w2>"]` = `{acc, ce}` for the largest and smallest subnets |
| `optimizer_steps`, `subnets_per_step` | Steps taken; 2 + `n_random` |
| `subnet_forward_passes`, `subnet_backward_passes`, `passes_per_subnet` | Exact counts, in total and per subnet |
| `train_seconds`, `params_total` | Wall-clock; supernetwork parameters |

## `per_seed[S].search` (validation split only)

| Field | Content |
|---|---|
| `split` | Always `"val"` |
| `candidates[]` | Per subnet: `widths, acc, ce, active_neurons, active_params, synops_per_sample, spikes_per_sample, mean_rate.layer1/2, low_rate_frac.layer1/2 (below 0.01), latency_ms_batch1, throughput_ms_per_sample, eval_seconds` |
| `search_seconds` | Total search time |
| `selection` | `cost_metric, target, acc_threshold, budget, largest_widths, largest_acc, n_candidates, n_feasible, selected_widths (null if none), reason` |
| `pareto_widths` | Candidates not dominated in (accuracy, cost) |
| `export` | Architecture of the exported subnet, plus `verification`: `logits_equal, spikes_equal, max_abs_logit_diff, n_samples` |

## `per_seed[S].benchmark`

| Field | Content |
|---|---|
| `inherited["<w1>x<w2>"]` | `widths`, plus `val` and `test` profiles (same fields as a search candidate, without the latency fields) |
| `independent["<w1>x<w2>"]` | `widths`, `training` (`history`, `train_seconds`), `val`, `test` |
| `reference[name]` | `path, note, widths, val, test`: e.g. the original full-width Fashion-MNIST SNN |
| `ranking` | `n, spearman, kendall_tau_b, concordant, discordant, architectures`: inherited vs independent **validation** accuracy |
| `cost` | `supernet_train_seconds, search_seconds, supernet_total_seconds, independent_train_seconds{}, independent_mean_seconds, supernet_total_in_independent_trainings, estimated_independent_full_grid_seconds, estimate_method, n_candidates` |
| `largest_gap_pts_val` | Independent minus inherited validation accuracy (points) for the largest subnet |
| `ranking_subsets[name]` | Optional: same fields as `ranking`, over a named subset of architectures (descriptive only) |
| `inference["<w1>x<w2>"]` | Optional: per device (`cuda`, `cpu`): `latency_ms_batch1` (median), `latency_ms_batch1_p10`, `latency_ms_batch1_p90`, `throughput_ms_per_sample`, `n_single`, `throughput_batch` (`threads` for CPU) |

## `timing` (optional phase, top level)

| Field | Content |
|---|---|
| `standalone_step["<w1>x<w2>"]`, `sandwich_step` | `median_s, min_s, max_s, bursts[]`: seconds per optimizer step, from `repeats` bursts of `train_steps_per_burst` steps |
| `eval_val_split["<w1>x<w2>"]` | Seconds to evaluate the validation split once (same fields) |
| `inference["<w1>x<w2>"]` | As in `benchmark.inference` |
| `derived` | `optimizer_steps_per_training, supernet_training_seconds_est, search_seconds_est_accuracy_only, supernet_plus_search_seconds_est, independent_training_seconds_est{}, independent_mean_training_seconds_est, independent_full_grid_seconds_est, independent_full_grid_n, sandwich_step_over_standalone_step, method` (estimates, not measurements) |
| `seed, train_steps_per_burst, repeats, batch_size, device, system_load` | Settings and machine load |

## `aggregate`

| Field | Content |
|---|---|
| `train` | `train_seconds`, `subnet_forward_passes` |
| `search` | `selected_widths_per_seed`, `search_seconds`, `candidates_val_acc["<w1>x<w2>"]` |
| `benchmark` | `inherited / independent / reference[...][val \| test][acc \| ce \| synops_per_sample \| active_params]`; `independent_minus_inherited_pts["<w> / <split>: independent - inherited"]` (paired across seeds); `ranking.spearman`; `ranking.kendall_tau_b`; `cost[...]` |

Every summary has the same `n, mean, std, sem, ci95, per_seed` structure as the dormancy
schema.
