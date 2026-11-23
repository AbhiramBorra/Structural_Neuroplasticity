"""Shared, modality-agnostic experiment protocol (v2).

    python run.py --config <modality>/configs/<experiment>.json --phase 0|0b|1|all [--seeds ...] [--force]

Phase 0  primary   train one primary SNN per seed; firing rates on the training split;
                   dormancy counts; margins; oracle routing on validation; kill-test.
Phase 0b verify    rate-aggregation check; dormant-set stability (train vs validation);
                   ablation of dormant neurons; the largest dormant set that can be silenced
                   within `max_val_drop_pts` of validation accuracy ("safe set").
Phase 1  specialists
                   for every seed with a safe set: recycled dormant neurons and a matched
                   set of newly added neurons, each trained with hard-focused and with uniform
                   sampling from the TRAINING split, identical budgets; checkpoint, routing
                   threshold and residual strength chosen on validation; one test evaluation.

What is fixed by this file (the protocol) and what by the config (the experiment) is listed
in PROTOCOL.md and the handoff documents. Results go to <output_root>/<experiment>/results.json
in the shared schema (schema.py); output_root defaults to the modality's folder, e.g.
text/results/. The same building blocks produced the original Fashion-MNIST results:
model.SNN, masks.*, profiling.run_network / costs, specialists.setup / predictions / metrics,
training samplers.
"""
import copy, json, math, os, platform, subprocess, time

import numpy as np
import torch
import torch.nn.functional as F

from core import data as D
from core import masks as M
from core import profiling as P
from core import reporting
from core import schema as S
from core import specialists as P1
from core import training as TR
from core.model import SNN

DEFAULTS = {
    "experiment": None, "modality": None, "output_root": None,   # default: <modality folder>/results
    "seeds": [0, 1, 2, 3, 4],
    "enforce_stop_conditions": True,
    "dataset": {},
    "model": {"hidden": [800, 800], "beta": 0.9},
    "primary": {"epochs": 10, "batch_size": 128, "lr": 1e-3, "lr_schedule": "cosine"},
    "dormancy": {"rate_threshold": 0.01, "count_thresholds": [0, 0.001, 0.01, 0.05],
                 "ablation_thresholds": [0, 0.001, 0.003, 0.01, 0.02, 0.05],
                 "safe_candidates": [0, 0.001, 0.003, 0.01], "max_val_drop_pts": 0.5},
    "kill_test": {"min_dormant_frac": 0.10, "min_oracle_gain_pts": 0.5, "max_routed_frac": 0.20},
    "stop": {"min_seeds_with_safe_set": 3, "min_primary_val_acc_above_chance": 0.10,
             "warn_primary_val_std_pts": 1.0},
    "specialist": {"configs": ["recycled_hard", "recycled_uniform", "new_hard", "new_uniform"],
                   "init": "reinit", "hard_frac": 0.20, "batch_size": 256, "epochs": 30, "lr": 1e-3,
                   "alphas": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
                   "sweep_fracs": [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0],
                   "random_routing_draws": 20, "curve_subset": 5000, "probe_subset": 5000},
    "eval": {"batch_size": 1000},
    "equivalence_margin_pts": 0.25,
    "oracle_fracs": [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.0],
}

# config name -> (phase1.setup kind, sampling regime)
SPECIALISTS = {"recycled_hard": ("dormant", "hard"), "recycled_uniform": ("dormant", "uniform"),
               "new_hard": ("new", "hard"), "new_uniform": ("new", "uniform"),
               "random_hard": ("random", "hard")}


# ---- config & bookkeeping -------------------------------------------------------------------------

def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path_or_dict):
    cfg = json.load(open(D.resolve(path_or_dict))) if isinstance(path_or_dict, str) else path_or_dict
    cfg = _merge(DEFAULTS, cfg)
    for k in ("experiment", "modality"):
        if not cfg[k]:
            raise ValueError(f"config needs '{k}'")
    if not cfg["dataset"].get("name"):
        raise ValueError("config needs dataset.name")
    unknown = set(cfg["specialist"]["configs"]) - set(SPECIALISTS)
    if unknown:
        raise ValueError(f"unknown specialist configs {unknown}")
    return cfg


MODALITY_DIRS = {"image": "vision", "text": "text", "audio": "audio"}


def out_dir(cfg):
    root = cfg["output_root"] or os.path.join(MODALITY_DIRS.get(cfg["modality"], cfg["modality"]), "results")
    return os.path.join(D.resolve(root), cfg["experiment"])


def _git():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
                                         cwd=D.REPO).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True,
                                             stderr=subprocess.DEVNULL, cwd=D.REPO).strip())
        return commit, dirty
    except Exception:
        return None, None


class Run:
    def __init__(self, cfg, device, data=None, log=print):
        self.cfg, self.device, self.log = cfg, torch.device(device), log
        self.dir = out_dir(cfg)
        self.ckpt = os.path.join(self.dir, "checkpoints")
        os.makedirs(self.ckpt, exist_ok=True)
        self.data = data if data is not None else D.load(cfg["dataset"], device)
        sub = cfg["dataset"].get("subsample")
        if sub:   # pilots / smoke runs only: first-N samples of each split (recorded in the config)
            for k, n in sub.items():
                if k in self.data.splits and n < len(self.data.splits[k]):
                    self.data.splits[k] = self.data.splits[k].subset(torch.arange(n), k)
        self.path = os.path.join(self.dir, "results.json")
        self.r = json.load(open(self.path)) if os.path.exists(self.path) else None
        if self.r is None:
            commit, dirty = _git()
            import snntorch
            self.r = {
                "schema_version": S.SCHEMA_VERSION,
                "experiment": {"name": cfg["experiment"], "modality": cfg["modality"], "dataset": self.data.describe(),
                               "dataset_manifest": self.data.manifest, "config": cfg,
                               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "git_commit": commit, "git_dirty": dirty, "device": str(device),
                               "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                            "snntorch": snntorch.__version__, "numpy": np.__version__}},
                "status": {"phases_completed": [], "stopped": None, "warnings": [], "overrides": []},
                "per_seed": {}, "aggregate": {}, "decisions": {},
            }
        else:
            stored = self.r["experiment"]["dataset"]["manifest_sha256"]
            if stored != self.data.manifest.get("sha256"):
                raise RuntimeError("dataset splits differ from the ones this results file was produced with")
            if self.r["experiment"]["config"] != cfg:
                self.r["status"]["warnings"].append(f"config changed at {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                                                    "per-seed entries may mix configurations")
                self.r["experiment"]["config"] = cfg

    def seed_entry(self, seed):
        return self.r["per_seed"].setdefault(str(seed), {})

    def save(self):
        S.aggregate(self.r, self.cfg["equivalence_margin_pts"])
        tmp = self.path + ".tmp"
        json.dump(self.r, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    def build_model(self):
        m = self.cfg["model"]
        return SNN.from_config(self.data.n_features, self.data.n_classes, m["hidden"], m["beta"],
                               self.data.timesteps).to(self.device)

    def load_primary(self, seed):
        model = self.build_model()
        model.load_state_dict(torch.load(os.path.join(self.ckpt, f"primary_seed{seed}.pt"), map_location=self.device))
        rates = torch.load(os.path.join(self.ckpt, f"rates_seed{seed}.pt"))
        return model, rates["rate1"].to(self.device), rates["rate2"].to(self.device)

    def check_stop(self, phase, force):
        st = self.r["status"]["stopped"]
        if st and not force:
            raise SystemExit(f"[{self.cfg['experiment']}] stopped after phase {st['phase']}: {st['condition']} "
                             f"({st['detail']}). Use --force to continue anyway (recorded as an override).")
        if st and force:
            self.r["status"]["overrides"].append({"phase": phase, "overrode": st,
                                                  "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    def stop(self, phase, condition, detail):
        self.r["status"]["stopped"] = {"phase": phase, "condition": condition, "detail": detail}
        self.log(f"[{self.cfg['experiment']}] STOP after phase {phase}: {condition} - {detail}")


# ---- shared helpers ---------------------------------------------------------------------------------

def firing_summary(rate, n_bins=40):
    r = rate.detach().cpu().double().numpy()
    pos = r[r > 0]
    edges = np.logspace(-4, 0, n_bins + 1)
    counts, _ = np.histogram(np.clip(pos, edges[0], edges[-1]), bins=edges)
    q = np.quantile(r, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(r) else [float("nan")] * 5
    return {"hist_edges": edges.tolist(), "hist_counts": counts.tolist(), "n_zero": int((r == 0).sum()),
            "n_neurons": len(r), "mean_rate": float(r.mean()),
            "quantiles": dict(zip(("p10", "p25", "p50", "p75", "p90"), map(float, q)))}


def dormancy(r1, r2, thresholds, rate_threshold):
    def entry(thr):
        a, b = M.below(r1, thr), M.below(r2, thr)
        n1, n2 = len(r1), len(r2)
        return {"layer1": {"count": int(a.sum()), "frac": a.float().mean().item()},
                "layer2": {"count": int(b.sum()), "frac": b.float().mean().item()},
                "both": {"count": int(a.sum() + b.sum()), "frac": (a.sum() + b.sum()).item() / (n1 + n2)}}
    out = {"by_threshold": {str(t): entry(t) for t in thresholds}, "rate_threshold": rate_threshold}
    out.update(entry(rate_threshold))
    return out


def evaluate(model, split, bs):
    """Primary-only and specialist-enabled passes; per-sample spike counts and input events."""
    lp, *_ = P.run_network(model, split, dormant_on=False, bs=bs)
    lf, _, _, ps = P.run_network(model, split, dormant_on=True, bs=bs)
    return {"y": split.y, "lp": lp, "lf": lf, "margin": P.margin(lp), "ps": ps,
            "events": split.input_events(model.T, bs)}


def standard_metrics(m):
    return {"acc": m["acc"], "n_corrected": m["n_fixed"], "n_damaged": m["n_broken"],
            "correction_rate": m["error_correction_rate"], "damage_rate": m["induced_error_rate"],
            "routing_frac": m["routed_frac"], "error_recall": m["error_recall"], "hard_acc": m["hard_acc"],
            "spikes_per_sample": m["spikes"], "synops_per_sample": m["synops"],
            "spikes_per_sample_cached": m["spikes_cached"], "synops_per_sample_cached": m["synops_cached"]}


def active_params(n_in, nA1, nA2, n_out):
    return n_in * nA1 + nA1 + nA1 * nA2 + nA2 + nA2 * n_out + n_out


def n_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if n.startswith("fc"))


def train_primary(model, train, val, cfg, seed, log):
    """Adam on cross-entropy of the summed output; optional per-step cosine decay.
    Shuffling uses a generator seeded with the model seed (as in the original protocol)."""
    pc = cfg["primary"]
    opt = torch.optim.Adam(model.parameters(), lr=pc["lr"])
    steps = pc["epochs"] * math.ceil(len(train) / pc["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if pc["lr_schedule"] == "cosine" else None
    if pc["lr_schedule"] not in ("cosine", "none"):
        raise ValueError(pc["lr_schedule"])
    g = torch.Generator().manual_seed(seed)
    history = []
    for ep in range(pc["epochs"]):
        model.train()
        tot = 0.0
        for x, y, _ in train.batches(pc["batch_size"], shuffle=True, generator=g):
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            tot += loss.item() * len(y)
        va = TR.accuracy(model, val, val.y)
        history.append({"epoch": ep + 1, "train_loss": tot / len(train), "val_acc": va,
                        "lr_end": opt.param_groups[0]["lr"]})
        log(f"    epoch {ep + 1:2d}  loss {tot / len(train):.4f}  val acc {100 * va:.2f}%")
    return history


# ---- Phase 0 -------------------------------------------------------------------------------------------

def phase_primary(run, seeds):
    cfg, data, bs = run.cfg, run.data, run.cfg["eval"]["batch_size"]
    tr, va, te = data.splits["train"], data.splits["val"], data.splits["test"]
    thr = cfg["dormancy"]["rate_threshold"]
    for seed in seeds:
        run.log(f"[{cfg['experiment']}] phase 0, seed {seed}")
        torch.manual_seed(seed); np.random.seed(seed)
        model = run.build_model()
        t0 = time.time()
        hist = train_primary(model, tr, va, cfg, seed, run.log)
        train_s = time.time() - t0
        torch.save(model.state_dict(), os.path.join(run.ckpt, f"primary_seed{seed}.pt"))
        t0 = time.time()
        r1, r2 = P.firing_rates(model, tr)
        torch.save({"rate1": r1.cpu(), "rate2": r2.cpu()}, os.path.join(run.ckpt, f"rates_seed{seed}.pt"))
        res = {"params_total": n_params(model), "train_seconds": train_s, "history": hist,
               "firing": {"layer1": firing_summary(r1), "layer2": firing_summary(r2)},
               "dormancy": dormancy(r1, r2, cfg["dormancy"]["count_thresholds"], thr),
               "acc": {}, "margins": {}, "oracle": {}, "error_recall_lowest": {}}
        max_f = cfg["kill_test"]["max_routed_frac"]
        for name, split in (("val", va), ("test", te)):
            logits, *_ = P.run_network(model, split, bs=bs)
            marg, correct = P.margin(logits), logits.argmax(1) == split.y
            res["acc"][name] = correct.float().mean().item()
            res["margins"][name] = {"correct": P.summarize(marg[correct]) if correct.any() else None,
                                    "wrong": P.summarize(marg[~correct]) if (~correct).any() else None}
            res["oracle"][name] = {"curve": P.oracle_curve(marg, correct, cfg["oracle_fracs"]),
                                   f"gain_pts_at_{max_f}": P.oracle_gain_at(marg, correct, max_f)}
            routed = marg < torch.quantile(marg, max_f)
            res["error_recall_lowest"][name] = (((~correct) & routed).sum() / (~correct).sum().clamp_min(1)).item()
        res["eval_seconds"] = time.time() - t0
        res["kill_test"] = {"dormant_frac": res["dormancy"]["both"]["frac"],
                            "oracle_gain_pts_val": res["oracle"]["val"][f"gain_pts_at_{max_f}"]}
        res["kill_test"]["passed"] = bool(res["kill_test"]["dormant_frac"] >= cfg["kill_test"]["min_dormant_frac"]
                                          and res["kill_test"]["oracle_gain_pts_val"] >= cfg["kill_test"]["min_oracle_gain_pts"])
        run.seed_entry(seed)["primary"] = res
        run.log(f"    val {100 * res['acc']['val']:.2f}%  test {100 * res['acc']['test']:.2f}%  dormant "
                f"L1 {100 * res['dormancy']['layer1']['frac']:.1f}% L2 {100 * res['dormancy']['layer2']['frac']:.1f}%  "
                f"oracle gain (val) {res['kill_test']['oracle_gain_pts_val']:.2f} pts  "
                f"[{train_s:.0f}s train]")
        run.save()

    # decisions over all seeds present
    prim = {s: ps["primary"] for s, ps in run.r["per_seed"].items() if "primary" in ps}
    dfrac = float(np.mean([p["kill_test"]["dormant_frac"] for p in prim.values()]))
    gain = float(np.mean([p["kill_test"]["oracle_gain_pts_val"] for p in prim.values()]))
    vals = [p["acc"]["val"] for p in prim.values()]
    kt = cfg["kill_test"]
    run.r["decisions"]["kill_test"] = {"dormant_frac_mean": dfrac, "oracle_gain_pts_val_mean": gain,
                                       "min_dormant_frac": kt["min_dormant_frac"],
                                       "min_oracle_gain_pts": kt["min_oracle_gain_pts"],
                                       "passed": dfrac >= kt["min_dormant_frac"] and gain >= kt["min_oracle_gain_pts"],
                                       "seeds": sorted(prim, key=int)}
    st = cfg["stop"]
    chance = 1.0 / data.n_classes
    if len(vals) > 1 and 100 * np.std(vals, ddof=1) > st["warn_primary_val_std_pts"]:
        run.r["status"]["warnings"].append(f"primary unstable: validation accuracy std "
                                           f"{100 * np.std(vals, ddof=1):.2f} pts across seeds")
    if run.r["status"]["stopped"] is None and cfg["enforce_stop_conditions"]:
        if np.mean(vals) < chance + st["min_primary_val_acc_above_chance"]:
            run.stop("0", "primary_not_learning", f"mean val acc {100 * np.mean(vals):.1f}% vs chance {100 * chance:.1f}%")
        elif not run.r["decisions"]["kill_test"]["passed"]:
            run.stop("0", "kill_test_failed", f"dormant fraction {100 * dfrac:.1f}% (need {100 * kt['min_dormant_frac']:.0f}%), "
                                              f"oracle gain {gain:.2f} pts (need {kt['min_oracle_gain_pts']})")
    _complete(run, "0")


def _complete(run, phase):
    if phase not in run.r["status"]["phases_completed"]:
        run.r["status"]["phases_completed"].append(phase)
    run.save()


# ---- Phase 0b ------------------------------------------------------------------------------------------

def phase_verify(run, seeds):
    cfg, data, bs = run.cfg, run.data, run.cfg["eval"]["batch_size"]
    tr, va, te = data.splits["train"], data.splits["val"], data.splits["test"]
    dc = cfg["dormancy"]
    for seed in seeds:
        run.log(f"[{cfg['experiment']}] phase 0b, seed {seed}")
        t0 = time.time()
        model, r1, r2 = run.load_primary(seed)
        res = {"aggregation_check": P.check_rate_aggregation(model, tr, n=min(200, len(tr))),
               "jaccard_train_vs_val": {}, "ablation": {}}
        h1, h2 = P.firing_rates(model, va)
        for t in dc["count_thresholds"]:
            res["jaccard_train_vs_val"][str(t)] = {"layer1": P.jaccard(M.below(r1, t), M.below(h1, t)),
                                                   "layer2": P.jaccard(M.below(r2, t), M.below(h2, t))}
        sets = (("val", va, va.y), ("test", te, te.y))
        none1, none2 = torch.zeros_like(r1, dtype=torch.bool), torch.zeros_like(r2, dtype=torch.bool)
        for t in dc["ablation_thresholds"]:
            d1, d2 = M.partition(r1, r2, t)
            res["ablation"][str(t)] = {"L1_only": P.ablate(model, d1, none2, sets),
                                       "L2_only": P.ablate(model, none1, d2, sets),
                                       "both": P.ablate(model, d1, d2, sets)}
        cands = [t for t in dc["safe_candidates"] if str(t) in res["ablation"]
                 and res["ablation"][str(t)]["both"]["val"]["delta_acc_pts"] >= -dc["max_val_drop_pts"]]
        safe = max(cands) if cands else None
        res["safe_threshold"] = safe
        if safe is not None:
            d1, d2 = M.partition(r1, r2, safe)
            res["n_dormant_safe"] = {"layer1": int(d1.sum()), "layer2": int(d2.sum())}
            res["val_delta_pts_at_safe"] = res["ablation"][str(safe)]["both"]["val"]["delta_acc_pts"]
        else:
            res["n_dormant_safe"] = {"layer1": 0, "layer2": 0}
            res["val_delta_pts_at_safe"] = None
        res["eval_seconds"] = time.time() - t0
        run.seed_entry(seed)["verify"] = res
        run.log(f"    safe dormant set: rate {'<' if safe else '=='} {safe}  ->  "
                f"{res['n_dormant_safe']['layer1']} / {res['n_dormant_safe']['layer2']} neurons "
                f"(val change {res['val_delta_pts_at_safe']} pts)")
        run.save()
    ok = [s for s, ps in run.r["per_seed"].items() if ps.get("verify", {}).get("safe_threshold") is not None
          and ps["verify"]["n_dormant_safe"]["layer2"] > 0]
    run.r["decisions"]["safe_sets"] = {"seeds_with_usable_safe_set": sorted(ok, key=int),
                                       "max_val_drop_pts": dc["max_val_drop_pts"]}
    need = cfg["stop"]["min_seeds_with_safe_set"]
    if run.r["status"]["stopped"] is None and cfg["enforce_stop_conditions"] and len(ok) < min(need, len(run.r["per_seed"])):
        run.stop("0b", "no_safe_dormant_set", f"only {len(ok)} seed(s) have a removable dormant set with "
                                              f"layer-2 neurons (need {need})")
    _complete(run, "0b")


# ---- Phase 1 -------------------------------------------------------------------------------------------

def _always_on_stats(lp, lf, y):
    p_ok, ok = lp.argmax(1) == y, lf.argmax(1) == y
    return {"acc": ok.float().mean().item(),
            "correction_rate": (ok & ~p_ok).sum().item() / max(1, (~p_ok).sum().item()),
            "damage_rate": (~ok & p_ok).sum().item() / max(1, p_ok.sum().item())}


def train_specialist(net, reference, fz, d1, d2, train, sampler, steps_per_epoch, epochs, lr, curve_split, val,
                     taus, xb, bs):
    """Train only unmasked weights; evaluate after every epoch; keep the epoch with the best
    validation accuracy of the gated system (best routing threshold, alpha = 1). Every run
    performs all epochs, so budgets are identical and learning curves complete."""
    opt = torch.optim.Adam(list(fz.params.values()), lr=lr, weight_decay=0.0)
    va_lp, *_ = P.run_network(net, val, dormant_on=False, bs=bs)          # frozen primary: fixed
    cu_lp, *_ = P.run_network(net, curve_split, dormant_on=False, bs=bs)
    va_m = P.margin(va_lp)

    def row(ep, loss):
        va_lf, *_ = P.run_network(net, val, dormant_on=True, bs=bs)
        cu_lf, *_ = P.run_network(net, curve_split, dormant_on=True, bs=bs)
        p, f = va_lp.argmax(1), va_lf.argmax(1)
        gated = max((torch.where(va_m < t, f, p) == val.y).float().mean().item() for t in taus)
        return {"epoch": ep, "train_loss": loss, "train": _always_on_stats(cu_lp, cu_lf, curve_split.y),
                "val": _always_on_stats(va_lp, va_lf, val.y), "val_gated_acc_best_tau": gated}

    curves = [row(0, None)]
    best = {"epoch": 0, "score": curves[0]["val_gated_acc_best_tau"], "state": copy.deepcopy(net.state_dict())}
    checks = 0
    for ep in range(1, epochs + 1):
        net.train()
        tot = 0.0
        for _ in range(steps_per_epoch):
            idx = sampler()
            loss = F.cross_entropy(net(train[idx], dormant_on=True), train.y[idx.to(train.y.device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            fz.mask_grads()
            opt.step()
            fz.reapply()
            tot += loss.item()
        assert fz.intact(), "frozen weights drifted"
        M.test_primary_exact(net, reference, xb)
        checks += 1
        curves.append(row(ep, tot / steps_per_epoch))
        if curves[-1]["val_gated_acc_best_tau"] > best["score"] + 1e-9:          # ties -> earlier epoch
            best = {"epoch": ep, "score": curves[-1]["val_gated_acc_best_tau"], "state": copy.deepcopy(net.state_dict())}
    net.load_state_dict(best["state"])
    return curves, best["epoch"], checks


def phase_specialists(run, seeds):
    cfg, data, bs = run.cfg, run.data, run.cfg["eval"]["batch_size"]
    sc = cfg["specialist"]
    tr, va, te = data.splits["train"], data.splits["val"], data.splits["test"]
    curve_split = tr.subset(torch.randperm(len(tr), generator=torch.Generator().manual_seed(7000))[:sc["curve_subset"]],
                            "train_curve_subset")
    probe = tr.subset(torch.arange(min(sc["probe_subset"], len(tr))), "train_probe")
    xb = va[:256]
    for seed in seeds:
        ver = run.r["per_seed"].get(str(seed), {}).get("verify")
        if ver is None:
            raise RuntimeError(f"seed {seed}: run phase 0b first")
        entry = run.seed_entry(seed)
        if ver["safe_threshold"] is None or ver["n_dormant_safe"]["layer2"] == 0:
            entry["specialists_skipped"] = "no usable safe dormant set (needs layer-2 dormant neurons)"
            run.log(f"[{cfg['experiment']}] phase 1, seed {seed}: skipped ({entry['specialists_skipped']})")
            run.save()
            continue
        thr = ver["safe_threshold"]
        base, r1, r2 = run.load_primary(seed)
        n_hard = int(round(sc["hard_frac"] * len(tr)))
        steps_per_epoch = math.ceil(n_hard / (sc["batch_size"] // 2))
        entry.setdefault("specialists", {})
        mined = {}
        for name in sc["configs"]:
            kind, regime = SPECIALISTS[name]
            run.log(f"[{cfg['experiment']}] phase 1, seed {seed}: {name}")
            torch.manual_seed(seed); np.random.seed(seed)
            net, reference, d1, d2, masks, info = P1.setup(kind, sc["init"], base, r1, r2, thr, seed, probe, xb)
            nD1, nD2 = int(d1.sum()), int(d2.sum())
            nA1, nA2 = net.n_h1 - nD1, net.n_h2 - nD2

            # hard pool: lowest primary margins on the TRAINING split, for this configuration's primary
            if kind not in mined:
                lp_tr, *_ = P.run_network(net, tr, dormant_on=False, bs=bs)
                m_tr = P.margin(lp_tr)
                tau_hard = torch.kthvalue(m_tr.cpu(), n_hard + 1).values.item() if n_hard < len(tr) else float("inf")
                hard = (m_tr < tau_hard).nonzero().squeeze(1).cpu()
                easy = (m_tr >= tau_hard).nonzero().squeeze(1).cpu()
                wrong = lp_tr.argmax(1) != tr.y
                mined[kind] = {"hard": hard, "easy": easy, "tau": tau_hard, "info": {
                    "n": len(hard), "margin_threshold": tau_hard,
                    "primary_acc_on_hard": (~wrong)[hard.to(wrong.device)].float().mean().item(),
                    "primary_acc_on_train": (~wrong).float().mean().item(),
                    "share_of_train_errors": (wrong[hard.to(wrong.device)].sum() / wrong.sum().clamp_min(1)).item()}}
            mk = mined[kind]
            sampler = (TR.hard_easy_sampler(mk["hard"], mk["easy"], sc["batch_size"], seed) if regime == "hard"
                       else TR.uniform_sampler(len(tr), sc["batch_size"], seed))

            fz = M.Freezer(net, masks)
            va0 = evaluate(net, va, bs)
            taus = [float("-inf") if f == 0 else float("inf") if f == 1 else torch.quantile(va0["margin"], f).item()
                    for f in sc["sweep_fracs"]]
            t0 = time.time()
            curves, best_epoch, checks = train_specialist(net, reference, fz, d1, d2, tr, sampler, steps_per_epoch,
                                                          sc["epochs"], sc["lr"], curve_split, va, taus, xb, bs)
            train_s = time.time() - t0
            assert fz.intact(), "frozen weights drifted"
            M.test_primary_exact(net, reference, te[:512])
            checks += 1

            # routing threshold and residual strength on validation (ties -> fewer routed, alpha nearer 1)
            vev = evaluate(net, va, bs)

            def val_acc(tau, a):
                return (P1.predictions(vev, vev["margin"] < tau, a) == vev["y"]).float().mean().item()

            grid = [(val_acc(t, a), -f, -abs(a - 1), t, a) for f, t in zip(sc["sweep_fracs"], taus) for a in sc["alphas"]]
            _, _, _, tau_sel, alpha_sel = max(grid)

            # single test evaluation
            t0 = time.time()
            tev = evaluate(net, te, bs)
            costs = (*P.cost_primary(tev["ps"], tev["events"], 1, nA1, nA2, net.n_out),
                     *P.cost_full(tev["ps"], tev["events"], 1, nA1, nA2, nD1, nD2, net.n_out))
            hard_te = tev["margin"] < mk["tau"]
            routed = tev["margin"] < tau_sel
            none, allr = torch.zeros_like(routed), torch.ones_like(routed)
            methods = {"primary": P1.metrics(tev, none, 1.0, costs, hard_te),
                       "always_on": P1.metrics(tev, allr, 1.0, costs, hard_te),
                       "gated": P1.metrics(tev, routed, alpha_sel, costs, hard_te)}
            for k in ("always_on",):        # one pass of the whole network: nothing is duplicated
                methods[k]["spikes"], methods[k]["synops"] = methods[k]["spikes_cached"], methods[k]["synops_cached"]
            g = torch.Generator().manual_seed(1000 + seed)
            k_r = int(routed.sum())
            draws = []
            for _ in range(sc["random_routing_draws"]):
                rr = torch.zeros(len(routed), dtype=torch.bool)
                rr[torch.randperm(len(routed), generator=g)[:k_r]] = True
                draws.append(P1.metrics(tev, rr.to(routed.device), alpha_sel, costs, hard_te))
            methods["random_routing"] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
            p_ok = tev["lp"].argmax(1) == tev["y"]
            eval_s = time.time() - t0
            denom = len(te) * net.T
            _, t1, t2, _ = P.run_network(net, te, dormant_on=True, bs=bs)
            base_cfg = base.config()
            entry["specialists"][name] = {
                "kind": kind, "regime": regime, "init": sc["init"], "safe_threshold": thr,
                "n_specialist": {"layer1": nD1, "layer2": nD2},
                "params": {"primary_total": n_params(base),
                           "primary_active": active_params(base_cfg["n_in"], nA1, nA2, net.n_out),
                           "specialist_trainable": info["trainable_weights"], "network_total": n_params(net)},
                "hard_pool": mk["info"],
                "budget": {"steps_per_epoch": steps_per_epoch, "epochs": sc["epochs"], "batch_size": sc["batch_size"],
                           "total_updates": steps_per_epoch * sc["epochs"], "lr": sc["lr"]},
                "best_epoch": best_epoch,
                "selected": {"tau": tau_sel, "alpha": alpha_sel, "val_acc": val_acc(tau_sel, alpha_sel),
                             "val_acc_primary": val_acc(float("-inf"), 1.0)},
                "setup": {k: v for k, v in info.items() if k != "trainable_weights"},
                "curves": curves, "freeze_checks_passed": checks,
                "recruited_rate_test": {"layer1": (t1[d1] / denom).mean().item(), "layer2": (t2[d2] / denom).mean().item()},
                "runtime": {"train_seconds": train_s, "eval_seconds": eval_s},
                "test": {k: standard_metrics(v) for k, v in methods.items()},
            }
            entry["specialists"][name]["test"]["oracle"] = {"acc": (p_ok | routed).float().mean().item(),
                                                            "routing_frac": routed.float().mean().item()}
            m = methods["gated"]
            run.log(f"    best epoch {best_epoch:2d} | test primary {100 * methods['primary']['acc']:.2f} "
                    f"always-on {100 * methods['always_on']['acc']:.2f} gated {100 * m['acc']:.2f} "
                    f"(routed {100 * m['routed_frac']:.0f}%, alpha {alpha_sel}, corrected {m['n_fixed']}, "
                    f"damaged {m['n_broken']}) [{train_s:.0f}s]")
            run.save()
    _complete(run, "1")


# ---- entry --------------------------------------------------------------------------------------------

def main(config_path, phase, seeds=None, force=False, device=None, data=None, cfg_override=None, log=print):
    cfg = load_config(config_path) if cfg_override is None else load_config(cfg_override)
    device = device or TR.get_device()
    run = Run(cfg, device, data=data, log=log)
    seeds = seeds or cfg["seeds"]
    log(f"[{cfg['experiment']}] {run.data.name}: {run.data.input_type} input {run.data.input_shape}, "
        f"{run.data.n_classes} classes, splits {run.data.describe()['split_sizes']}, device {device}")
    if force:
        run.r["status"]["overrides"].append({"flag": "--force", "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    phases = ["0", "0b", "1"] if phase == "all" else [phase]
    for ph in phases:
        t0 = time.time()
        if ph != "0":
            run.check_stop(ph, force or not cfg["enforce_stop_conditions"])
        {"0": phase_primary, "0b": phase_verify, "1": phase_specialists}[ph](run, seeds)
        log(f"[{cfg['experiment']}] phase {ph} done in {(time.time() - t0) / 60:.1f} min")
        if run.r["status"]["stopped"] and cfg["enforce_stop_conditions"] and not force and ph != phases[-1]:
            log("stopping (see status.stopped in results.json)")
            break
    reporting.plot_experiment(run.r, run.dir)
    return run.r
