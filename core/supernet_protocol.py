"""Supernetwork experiment: sandwich training, inherited-weight search, benchmark.

    python run.py --config vision/configs/fmnist_supernet.json --phase train | search | benchmark | all

train      one weight-sharing supernetwork per seed (sandwich rule), on the training split.
search     every candidate subnet evaluated with inherited weights on the VALIDATION split;
           the lowest-cost candidate meeting the accuracy target and compute budget is
           selected, exported as a standalone SNN and checked to reproduce the supernetwork.
benchmark  test-set numbers for architectures that are already fixed (refused until the search
           phase is complete): inherited-weight
           subnets (incl. the selected one and the largest), independently trained subnets
           (same optimizer, schedule, epochs and data order), optional reference checkpoints
           (e.g. the original full-width Fashion-MNIST SNN). Ranking quality (inherited vs.
           independent validation accuracy) and total compute cost. Optional inference timing
           (config benchmark.inference_timing) on GPU and CPU.
timing     optional (config "timing"): robust step-time measurements (median of short repeated
           bursts) for standalone and sandwich training, per-candidate search evaluation, and
           inference latency, with machine load recorded; cost estimates derived from them.

Every phase records machine load (CPU, GPU utilisation, busiest processes) next to its timings.

Results: <modality folder>/results/<experiment>/results.json (schema "snn-supernet-results/1.0",
see RESULTS_SCHEMA.md). The test split is never passed to training, search or selection.
"""
import copy, glob, hashlib, json, math, os, platform, statistics, time

import numpy as np
import torch

from core import data as D
from core import protocol as PR
from core import schema as S
from core import search as SR
from core.model import SNN
from core.supernet import SandwichSampler, SuperSNN, candidate_grid, train_standalone, train_supernet
from core.sysload import LoadMonitor
from core.training import device_sync, get_device

SCHEMA_VERSION = "snn-supernet-results/1.0"
WIDTHS = [128, 256, 384, 512, 640, 800]

DEFAULTS = {
    "experiment_type": "supernet", "experiment": None, "modality": None, "output_root": None,
    "preregistration": None,
    "seeds": [0, 1, 2],
    "dataset": {},
    "model": {"max_hidden": [800, 800], "beta": 0.9},
    "supernet": {"widths1": WIDTHS, "widths2": WIDTHS, "n_random": 2, "epochs": 10, "batch_size": 128,
                 "lr": 1e-3, "lr_schedule": "cosine"},
    "search": {"split": "val", "cost_metric": "synops_per_sample",
               "target": {"val_acc": None, "max_drop_pts_from_largest": 1.0},
               "budget": {"synops_per_sample": None, "active_params": None},
               "dormant_rate": 0.01, "frontier_to_benchmark": 3},
    "benchmark": {"inherited": [[128, 128], [256, 256], [512, 512], [800, 800], "selected"],
                  "independent": [[128, 128], [256, 256], [512, 512], [800, 800], "selected"],
                  "reference_checkpoints": {}, "ranking_subsets": {}, "inference_timing": None},
    "warnings": {"max_largest_gap_pts": 1.0, "min_kendall_tau": 0.5},
    "eval": {"batch_size": 1000},
    "timing": None,
}


def load_config(path_or_dict):
    cfg = json.load(open(D.resolve(path_or_dict))) if isinstance(path_or_dict, str) else path_or_dict
    cfg = PR._merge(DEFAULTS, cfg)
    for k in ("experiment", "modality"):
        if not cfg[k]:
            raise ValueError(f"config needs '{k}'")
    mh = cfg["model"]["max_hidden"]
    sc = cfg["supernet"]
    if max(sc["widths1"]) > mh[0] or max(sc["widths2"]) > mh[1]:
        raise ValueError("candidate widths exceed max_hidden")
    return cfg


def wkey(w):
    return f"{w[0]}x{w[1]}"


class SuperRun:
    def __init__(self, cfg, device, data=None, log=print):
        self.cfg, self.device, self.log = cfg, torch.device(device), log
        self.dir = PR.out_dir(cfg)
        self.ckpt = os.path.join(self.dir, "checkpoints")
        os.makedirs(self.ckpt, exist_ok=True)
        self.data = data if data is not None else D.load(cfg["dataset"], device)
        sub = cfg["dataset"].get("subsample")
        if sub:
            for k, n in sub.items():
                if k in self.data.splits and n < len(self.data.splits[k]):
                    self.data.splits[k] = self.data.splits[k].subset(torch.arange(n), k)
        self.path = os.path.join(self.dir, "results.json")
        if os.path.exists(self.path):
            self.r = json.load(open(self.path))
            if self.r["experiment"]["dataset"]["manifest_sha256"] != self.data.manifest.get("sha256"):
                raise RuntimeError("dataset splits differ from the ones this results file was produced with")
            if self.r["experiment"]["config"] != cfg:
                self.r["status"]["warnings"].append(f"config changed at {time.strftime('%Y-%m-%d %H:%M:%S')}")
                self.r["experiment"]["config"] = cfg
        else:
            commit, dirty = PR._git()
            import snntorch
            self.r = {"schema_version": SCHEMA_VERSION,
                      "experiment": {"type": "supernet", "name": cfg["experiment"], "modality": cfg["modality"],
                                     "dataset": self.data.describe(), "dataset_manifest": self.data.manifest,
                                     "config": cfg, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "git_commit": commit, "git_dirty": dirty, "device": str(device),
                                     "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                                  "snntorch": snntorch.__version__, "numpy": np.__version__}},
                      "status": {"phases_completed": [], "warnings": [], "test_split_used_by": ["benchmark"]},
                      "per_seed": {}, "aggregate": {}}
            pre = cfg.get("preregistration")
            if pre:
                path = D.resolve(pre)
                if not os.path.exists(path):
                    raise FileNotFoundError(f"preregistration file {pre} not found")
                self.r["experiment"]["preregistration"] = {
                    "path": pre, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                    "modified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(path))),
                    "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def seed_entry(self, seed):
        return self.r["per_seed"].setdefault(str(seed), {})

    def save(self):
        self.r["aggregate"] = aggregate(self.r)
        tmp = self.path + ".tmp"
        json.dump(self.r, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    def build_supernet(self):
        m = self.cfg["model"]
        return SuperSNN(self.data.n_features, self.data.n_classes, m["max_hidden"], m["beta"],
                        self.data.timesteps).to(self.device)

    def load_supernet(self, seed):
        sup = self.build_supernet()
        sup.load_state_dict(torch.load(os.path.join(self.ckpt, f"supernet_seed{seed}.pt"), map_location=self.device))
        return sup

    def complete(self, phase):
        if phase not in self.r["status"]["phases_completed"]:
            self.r["status"]["phases_completed"].append(phase)
        self.save()


# ---- phases ---------------------------------------------------------------------------------------

def phase_train(run, seeds):
    sc = run.cfg["supernet"]
    tr, va = run.data.splits["train"], run.data.splits["val"]
    for seed in seeds:
        run.log(f"[{run.cfg['experiment']}] train supernetwork, seed {seed}")
        torch.manual_seed(seed); np.random.seed(seed)
        sup = run.build_supernet()
        with LoadMonitor() as mon:
            res = train_supernet(sup, tr, va, sc, seed, run.log)
        res["system_load"] = mon.summary()
        torch.save(sup.state_dict(), os.path.join(run.ckpt, f"supernet_seed{seed}.pt"))
        res["params_total"] = sum(p.numel() for p in sup.parameters())
        run.seed_entry(seed)["train"] = res
        run.log(f"    {res['optimizer_steps']} optimizer steps, {res['subnet_forward_passes']} subnet forward and "
                f"{res['subnet_backward_passes']} backward passes, {res['train_seconds'] / 60:.1f} min")
        run.save()
    run.complete("train")


def phase_search(run, seeds):
    cfg, sc = run.cfg, run.cfg["search"]
    split = run.data.splits[sc["split"]]
    if split.name == "test":
        raise ValueError("search.split must not be the test split")
    cands = candidate_grid(cfg["supernet"]["widths1"], cfg["supernet"]["widths2"])
    for seed in seeds:
        run.log(f"[{cfg['experiment']}] search {len(cands)} subnets on '{sc['split']}', seed {seed}")
        sup = run.load_supernet(seed)
        with LoadMonitor() as mon:
            rows, secs = SR.search(sup, split, cands, cfg["eval"]["batch_size"], sc["dormant_rate"], run.log)
        choice, record = SR.select(rows, sc["target"], sc["budget"], sc["cost_metric"])
        front = SR.pareto(rows, sc["cost_metric"])
        entry = {"split": sc["split"], "candidates": rows, "search_seconds": secs, "selection": record,
                 "pareto_widths": [r["widths"] for r in front], "system_load": mon.summary()}
        if choice:
            _, arch = SR.export(sup, choice["widths"], os.path.join(run.dir, "exports",
                                                                    f"seed{seed}_{wkey(choice['widths'])}.pt"), split)
            entry["export"] = arch
            run.log(f"    selected {wkey(choice['widths'])}: val {100 * choice['acc']:.2f}% (threshold "
                    f"{100 * record['acc_threshold']:.2f}%), {choice['synops_per_sample'] / 1e6:.2f}M synops, "
                    f"export verified (logits and spikes identical)")
        else:
            run.log(f"    no candidate meets the target and budget ({record['reason']})")
        run.seed_entry(seed)["search"] = entry
        run.save()
    run.complete("search")


def _arch_list(spec, entry, frontier=()):
    out = []
    for w in list(spec) + list(frontier):
        if w == "selected":
            sel = entry.get("search", {}).get("selection", {}).get("selected_widths")
            if sel:
                out.append(tuple(sel))
        else:
            out.append(tuple(w))
    seen, uniq = set(), []
    for w in out:
        if w not in seen:
            seen.add(w); uniq.append(w)
    return uniq


def phase_benchmark(run, seeds):
    cfg, bc = run.cfg, run.cfg["benchmark"]
    bs = cfg["eval"]["batch_size"]
    tr, va, te = run.data.splits["train"], run.data.splits["val"], run.data.splits["test"]
    for seed in seeds:
        entry = run.seed_entry(seed)
        if "search" not in entry or "search" not in run.r["status"]["phases_completed"]:
            raise RuntimeError(f"seed {seed}: the search phase must be complete before the test split is touched")
        run.log(f"[{cfg['experiment']}] benchmark, seed {seed}")
        mon = LoadMonitor().__enter__()
        sup = run.load_supernet(seed)
        rows = {wkey(r["widths"]): r for r in entry["search"]["candidates"]}
        cost = cfg["search"]["cost_metric"]
        front = [tuple(w) for w in entry["search"]["pareto_widths"]]
        k = cfg["search"]["frontier_to_benchmark"]
        frontier = [front[int(round(i * (len(front) - 1) / max(1, k - 1)))] for i in range(k)] if front and k else []
        bench = {"inherited": {}, "independent": {}, "reference": {}}
        for w in _arch_list(bc["inherited"], entry, frontier):
            bench["inherited"][wkey(w)] = {"widths": list(w), "val": rows[wkey(w)] if wkey(w) in rows
                                           else SR.profile_subnet(sup, va, w, bs),
                                           "test": SR.profile_subnet(sup, te, w, bs)}
        for w in _arch_list(bc["independent"], entry):
            path = os.path.join(run.ckpt, f"independent_seed{seed}_{wkey(w)}.pt")
            torch.manual_seed(seed); np.random.seed(seed)
            m = SNN.from_config(run.data.n_features, run.data.n_classes, w, cfg["model"]["beta"],
                                run.data.timesteps).to(run.device)
            if os.path.exists(path) and entry.get("benchmark", {}).get("independent", {}).get(wkey(w)):
                m.load_state_dict(torch.load(path, map_location=run.device))
                tr_log = entry["benchmark"]["independent"][wkey(w)]["training"]
                run.log(f"    independent {wkey(w)}: reusing checkpoint")
            else:
                tr_log = train_standalone(m, tr, va, cfg["supernet"], seed, run.log)
                torch.save(m.state_dict(), path)
            bench["independent"][wkey(w)] = {"widths": list(w), "training": tr_log,
                                             "val": SR.profile_subnet(m, va, w, bs), "test": SR.profile_subnet(m, te, w, bs)}
            v = bench["independent"][wkey(w)]
            inh = f"  | inherited val {100 * rows[wkey(w)]['acc']:.2f}%" if wkey(w) in rows else ""
            run.log(f"    independent {wkey(w)}: val {100 * v['val']['acc']:.2f}%  test {100 * v['test']['acc']:.2f}%  "
                    f"[{tr_log['train_seconds']:.0f}s]{inh}")
        for name, ref in bc["reference_checkpoints"].items():
            path = D.resolve(ref["path"].format(seed=seed))
            if not os.path.exists(path):
                continue
            m = SNN.from_config(run.data.n_features, run.data.n_classes, ref["hidden"], cfg["model"]["beta"],
                                run.data.timesteps).to(run.device)
            m.load_state_dict(torch.load(path, map_location=run.device))
            bench["reference"][name] = {"path": ref["path"].format(seed=seed), "note": ref.get("note"),
                                        "widths": ref["hidden"], "val": SR.profile_subnet(m, va, ref["hidden"], bs),
                                        "test": SR.profile_subnet(m, te, ref["hidden"], bs)}
        # ranking quality: inherited vs independent validation accuracy, same architectures
        common = [k for k in bench["independent"] if k in rows]
        bench["ranking"] = SR.rank_correlation([rows[k]["acc"] for k in common],
                                               [bench["independent"][k]["val"]["acc"] for k in common])
        bench["ranking"]["architectures"] = common
        bench["ranking"]["selection_split"] = "val"
        bench["ranking_subsets"] = {}
        for name, archs in bc["ranking_subsets"].items():
            ks = [wkey(w) for w in archs if wkey(w) in bench["independent"] and wkey(w) in rows]
            rc = SR.rank_correlation([rows[k]["acc"] for k in ks], [bench["independent"][k]["val"]["acc"] for k in ks])
            rc["architectures"] = ks
            bench["ranking_subsets"][name] = rc
        it = bc["inference_timing"]
        if it:
            bench["inference"] = {}
            for k, v in bench["independent"].items():
                m = SNN.from_config(run.data.n_features, run.data.n_classes, v["widths"], cfg["model"]["beta"],
                                    run.data.timesteps).to(run.device)
                m.load_state_dict(torch.load(os.path.join(run.ckpt, f"independent_seed{seed}_{k}.pt"),
                                             map_location=run.device))
                bench["inference"][k] = _inference_timing(m, va, v["widths"], it)
                inf = bench["inference"][k]
                run.log(f"    inference {k}: {run.device.type} batch-1 {inf[run.device.type]['latency_ms_batch1']:.2f} ms" +
                        (f", cpu batch-1 {inf['cpu']['latency_ms_batch1']:.2f} ms" if "cpu" in inf and run.device.type != "cpu" else ""))
        # compute cost
        tr_s = entry["train"]["train_seconds"]
        se_s = entry["search"]["search_seconds"]
        ind = {k: v["training"]["train_seconds"] for k, v in bench["independent"].items()}
        grid = candidate_grid(cfg["supernet"]["widths1"], cfg["supernet"]["widths2"])
        est = None
        if len(ind) >= 2:
            xs = np.array([SR.active_params(run.data.n_features, *bench["independent"][k]["widths"], run.data.n_classes)
                           for k in ind], dtype=float)
            ys = np.array(list(ind.values()))
            A = np.vstack([np.ones_like(xs), xs]).T
            coef = np.linalg.lstsq(A, ys, rcond=None)[0]
            est = float(sum(coef[0] + coef[1] * SR.active_params(run.data.n_features, *w, run.data.n_classes)
                            for w in grid))
        bench["cost"] = {"supernet_train_seconds": tr_s, "search_seconds": se_s,
                         "supernet_total_seconds": tr_s + se_s,
                         "independent_train_seconds": ind,
                         "independent_mean_seconds": float(np.mean(list(ind.values()))) if ind else None,
                         "supernet_total_in_independent_trainings": (tr_s + se_s) / float(np.mean(list(ind.values())))
                         if ind else None,
                         "estimated_independent_full_grid_seconds": est,
                         "estimate_method": "linear fit of measured independent training time on active parameters, "
                                            "summed over all candidates (an estimate, not a measurement)",
                         "n_candidates": len(grid)}
        mon.__exit__(None, None, None)
        bench["system_load"] = mon.summary()
        entry["benchmark"] = bench
        warn = cfg["warnings"]
        largest = wkey((max(cfg["supernet"]["widths1"]), max(cfg["supernet"]["widths2"])))
        if largest in bench["independent"] and largest in rows:
            gap = 100 * (bench["independent"][largest]["val"]["acc"] - rows[largest]["acc"])
            bench["largest_gap_pts_val"] = gap
            if gap > warn["max_largest_gap_pts"]:
                run.r["status"]["warnings"].append(f"seed {seed}: largest inherited subnet is {gap:.2f} val points below "
                                                   f"the independently trained {largest}")
        tau = bench["ranking"].get("kendall_tau_b")
        if tau is not None and not math.isnan(tau) and tau < warn["min_kendall_tau"]:
            run.r["status"]["warnings"].append(f"seed {seed}: inherited-weight ranking agrees poorly with independent "
                                               f"training (Kendall tau {tau:.2f} over {len(common)} architectures)")
        run.save()
    run.complete("benchmark")


def _inference_timing(model, split, widths, it):
    """Inference latency of a standalone SNN on its own device and, optionally, on the CPU."""
    n1, bs, reps = it.get("n_single", 200), it.get("batch", 1000), it.get("repeats", 5)
    out = {model.fc1.weight.device.type: SR.latency_tensor(model, split[:max(n1, bs)], widths, n1, bs, reps)}
    if it.get("cpu") and "cpu" not in out:
        threads = torch.get_num_threads()
        if it.get("cpu_threads"):
            torch.set_num_threads(it["cpu_threads"])
        mc = copy.deepcopy(model).cpu()
        cb = it.get("cpu_batch", 256)
        out["cpu"] = SR.latency_tensor(mc, split[:max(n1, cb)].cpu(), widths, n1, cb, reps)
        out["cpu"]["threads"] = torch.get_num_threads()
        torch.set_num_threads(threads)
    return out


def _burst_seconds(fn, steps, repeats, device):
    """Median over `repeats` bursts of seconds per call of fn(), after one warm-up call."""
    sync = device_sync(device)
    fn(); sync()
    per = []
    for _ in range(repeats):
        sync(); t0 = time.perf_counter()
        for _ in range(steps):
            fn()
        sync()
        per.append((time.perf_counter() - t0) / steps)
    return {"median_s": statistics.median(per), "min_s": min(per), "max_s": max(per), "bursts": per}


def phase_timing(run, seeds):
    """Robust timing on this machine: short repeated bursts, median taken, load recorded."""
    cfg, tc = run.cfg, run.cfg["timing"]
    if not tc:
        raise ValueError("config has no 'timing' section")
    from core.supernet import evaluate as sub_eval
    sc = cfg["supernet"]
    tr, va = run.data.splits["train"], run.data.splits["val"]
    bs, steps, reps = sc["batch_size"], tc.get("train_steps", 50), tc.get("repeats", 5)
    widths = [tuple(w) for w in (tc.get("widths") or cfg["benchmark"]["independent"]) if w != "selected"]
    seed = tc.get("seed", seeds[0])
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(tr), generator=g)[:bs]
    x, y = tr[idx], tr.y[idx.to(tr.y.device)]
    F = torch.nn.functional
    out = {"seed": seed, "train_steps_per_burst": steps, "repeats": reps, "batch_size": bs,
           "device": str(run.device), "standalone_step": {}, "eval_val_split": {}, "inference": {}}
    run.log(f"[{cfg['experiment']}] timing on {run.device} ({len(widths)} widths, {reps} bursts of {steps} steps)")
    with LoadMonitor(interval=2.0) as mon:
        for w in widths:
            m = SNN.from_config(run.data.n_features, run.data.n_classes, w, cfg["model"]["beta"],
                                run.data.timesteps).to(run.device)
            opt = torch.optim.Adam(m.parameters(), lr=sc["lr"])
            def step():
                loss = F.cross_entropy(m(x), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m.train()
            out["standalone_step"][wkey(w)] = _burst_seconds(step, steps, reps, run.device)
            path = os.path.join(run.ckpt, f"independent_seed{seed}_{wkey(w)}.pt")
            if os.path.exists(path):
                m.load_state_dict(torch.load(path, map_location=run.device))
            m.eval()
            out["eval_val_split"][wkey(w)] = _burst_seconds(lambda: sub_eval(m, va, None, cfg["eval"]["batch_size"]), 1, reps, run.device)
            out["inference"][wkey(w)] = _inference_timing(m, va, w, tc.get("inference", {"n_single": 200, "cpu": True}))
            run.log(f"    {wkey(w)}: standalone step {1000 * out['standalone_step'][wkey(w)]['median_s']:.1f} ms, "
                    f"val eval {out['eval_val_split'][wkey(w)]['median_s']:.2f} s, batch-1 latency "
                    f"{out['inference'][wkey(w)][run.device.type]['latency_ms_batch1']:.2f} ms")
        sup = run.build_supernet()
        opt = torch.optim.Adam(sup.parameters(), lr=sc["lr"])
        sampler = SandwichSampler(sc["widths1"], sc["widths2"], sc["n_random"], seed=10_000 + seed)
        def sstep():
            opt.zero_grad(set_to_none=True)
            ws = sampler()
            for w in ws:
                (F.cross_entropy(sup(x, w), y) / len(ws)).backward()
            opt.step()
        sup.train()
        out["sandwich_step"] = _burst_seconds(sstep, steps, reps, run.device)
        run.log(f"    sandwich step {1000 * out['sandwich_step']['median_s']:.1f} ms")
    out["system_load"] = mon.summary()
    # derived costs (estimates from medians; the measured full runs are in per_seed)
    n_steps = sc["epochs"] * math.ceil(len(tr) / bs)
    grid = candidate_grid(sc["widths1"], sc["widths2"])
    xs = np.array([SR.active_params(run.data.n_features, *w, run.data.n_classes) for w in widths], dtype=float)
    ys = np.array([out["standalone_step"][wkey(w)]["median_s"] for w in widths])
    coef = np.linalg.lstsq(np.vstack([np.ones_like(xs), xs]).T, ys, rcond=None)[0] if len(xs) >= 2 else [ys[0], 0.0]
    step_grid = [float(coef[0] + coef[1] * SR.active_params(run.data.n_features, *w, run.data.n_classes)) for w in grid]
    ev_mean = float(np.mean([v["median_s"] for v in out["eval_val_split"].values()]))
    search_est = len(grid) * ev_mean
    sup_est = n_steps * out["sandwich_step"]["median_s"]
    out["derived"] = {
        "optimizer_steps_per_training": n_steps,
        "supernet_training_seconds_est": sup_est,
        "search_seconds_est_accuracy_only": search_est,
        "supernet_plus_search_seconds_est": sup_est + search_est,
        "independent_training_seconds_est": {wkey(w): n_steps * out["standalone_step"][wkey(w)]["median_s"] for w in widths},
        "independent_mean_training_seconds_est": n_steps * float(np.mean(ys)),
        "independent_full_grid_seconds_est": n_steps * sum(step_grid),
        "independent_full_grid_n": len(grid),
        "sandwich_step_over_standalone_step": out["sandwich_step"]["median_s"] / float(np.mean(ys)),
        "method": "median step time over repeated short bursts x steps per training; full grid uses a linear fit "
                  "of step time on active parameters. Excludes per-epoch validation and data-loading overhead. "
                  "Search estimate covers accuracy evaluation only (the search phase also times latency)."}
    run.r["timing"] = out
    d = out["derived"]
    run.log(f"    estimates: supernet + search {d['supernet_plus_search_seconds_est']:.0f}s, full grid of "
            f"{len(grid)} independent trainings {d['independent_full_grid_seconds_est']:.0f}s; "
            f"CPU load mean {(out['system_load']['cpu_percent'] or {}).get('mean')}")
    run.complete("timing")


# ---- aggregation -------------------------------------------------------------------------------------

def aggregate(r):
    seeds = sorted(r["per_seed"], key=int)
    agg = {}
    tr = [r["per_seed"][s]["train"] for s in seeds if "train" in r["per_seed"][s]]
    if tr:
        agg["train"] = {"train_seconds": S.describe([t["train_seconds"] for t in tr]),
                        "subnet_forward_passes": S.describe([t["subnet_forward_passes"] for t in tr])}
    se = [r["per_seed"][s]["search"] for s in seeds if "search" in r["per_seed"][s]]
    if se:
        keys = [wkey(c["widths"]) for c in se[0]["candidates"]]
        agg["search"] = {
            "selected_widths_per_seed": {s: r["per_seed"][s]["search"]["selection"]["selected_widths"] for s in seeds
                                         if "search" in r["per_seed"][s]},
            "search_seconds": S.describe([x["search_seconds"] for x in se]),
            "candidates_val_acc": {k: S.describe([[c for c in x["candidates"] if wkey(c["widths"]) == k][0]["acc"]
                                                  for x in se]) for k in keys}}
    be = {s: r["per_seed"][s]["benchmark"] for s in seeds if "benchmark" in r["per_seed"][s]}
    if be:
        out = {}
        for group in ("inherited", "independent", "reference"):
            names = sorted({k for b in be.values() for k in b[group]})
            out[group] = {k: {split: {f: S.describe([b[group][k][split][f] for b in be.values() if k in b[group]])
                                      for f in ("acc", "ce", "synops_per_sample", "active_params")}
                              for split in ("val", "test")} for k in names}
        paired = {}
        for k in sorted(set.intersection(*[set(b["independent"]) & set(b["inherited"]) for b in be.values()]) or []):
            for split in ("val", "test"):
                paired[f"{k}/{split}: independent - inherited"] = S.paired(
                    [b["independent"][k][split]["acc"] for b in be.values()],
                    [b["inherited"][k][split]["acc"] for b in be.values()])
        out["independent_minus_inherited_pts"] = paired
        out["ranking"] = {"spearman": S.describe([b["ranking"]["spearman"] for b in be.values()]),
                          "kendall_tau_b": S.describe([b["ranking"]["kendall_tau_b"] for b in be.values()])}
        out["cost"] = {k: S.describe([b["cost"][k] for b in be.values() if b["cost"][k] is not None])
                       for k in ("supernet_train_seconds", "search_seconds", "supernet_total_seconds",
                                 "independent_mean_seconds", "supernet_total_in_independent_trainings",
                                 "estimated_independent_full_grid_seconds")}
        agg["benchmark"] = out
    return agg


def validate(r):
    errs = []
    for k in ("schema_version", "experiment", "status", "per_seed", "aggregate"):
        if k not in r:
            errs.append(f"root: missing '{k}'")
    if errs:
        return errs
    if r["schema_version"] != SCHEMA_VERSION:
        errs.append("schema_version")
    for s, ps in r["per_seed"].items():
        if "train" in ps:
            for k in ("history", "optimizer_steps", "subnet_forward_passes", "subnet_backward_passes",
                      "passes_per_subnet", "train_seconds"):
                if k not in ps["train"]:
                    errs.append(f"per_seed[{s}].train: missing {k}")
        if "search" in ps:
            for c in ps["search"]["candidates"]:
                for k in ("widths", "acc", "ce", "active_neurons", "active_params", "synops_per_sample",
                          "latency_ms_batch1", "throughput_ms_per_sample", "eval_seconds"):
                    if k not in c:
                        errs.append(f"per_seed[{s}].search.candidates[{c.get('widths')}]: missing {k}")
            for k in ("selection", "search_seconds", "pareto_widths", "split"):
                if k not in ps["search"]:
                    errs.append(f"per_seed[{s}].search: missing {k}")
        if "benchmark" in ps:
            for k in ("inherited", "independent", "reference", "ranking", "cost"):
                if k not in ps["benchmark"]:
                    errs.append(f"per_seed[{s}].benchmark: missing {k}")
    return errs


def main(config_path, phase, seeds=None, device=None, data=None, cfg_override=None, log=print):
    cfg = load_config(cfg_override if cfg_override is not None else config_path)
    device = device or get_device()
    run = SuperRun(cfg, device, data=data, log=log)
    seeds = seeds or cfg["seeds"]
    log(f"[{cfg['experiment']}] supernetwork on {run.data.name}: {run.data.input_type} input {run.data.input_shape}, "
        f"{run.data.n_classes} classes, splits {run.data.describe()['split_sizes']}, device {device}")
    phases = (["train", "search", "benchmark"] + (["timing"] if cfg["timing"] else [])) if phase == "all" else [phase]
    for ph in phases:
        t0 = time.time()
        {"train": phase_train, "search": phase_search, "benchmark": phase_benchmark, "timing": phase_timing}[ph](run, seeds)
        log(f"[{cfg['experiment']}] {ph} done in {(time.time() - t0) / 60:.1f} min")
    from core import reporting
    reporting.plot_supernet(run.r, run.dir)
    return run.r
