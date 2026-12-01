"""Post hoc exploratory verification of the +0.25-point safety-margin selections (Fashion-MNIST v2).

    python vision/calibration/verify_safety_margin.py            # check, then train what is missing
    python vision/calibration/verify_safety_margin.py --dry-run  # only list selections and existing runs

For each seed: recompute the delta = 0.25 dual-constraint selection over the 49 inherited-weight
candidates (unchanged rule), reuse an existing independent benchmark if there is one, otherwise
train that architecture independently with exactly the v2 benchmark protocol
(core.supernet_protocol.phase_benchmark: torch/np seed = run seed, SNN.from_config,
train_standalone with the v2 `supernet` settings, same splits), and profile it on VALIDATION only.
The test split is never evaluated.

Never writes to vision/results/fmnist_supernet_v2/. Output: vision/results/fmnist_margin_verification/
(verification_results.json; checkpoints/ is git-ignored).
"""
import argparse, json, os, platform, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np
import torch

from core import calibration as C
from core import data as D
from core import protocol as PR
from core import search as SR
from core.model import SNN
from core.supernet import train_standalone
from core.supernet_protocol import load_config
from core.sysload import LoadMonitor
from core.training import get_device
from run_calibration import MAX_DROP, MAX_SYN, REF, SRC, load_seed

CONFIG = os.path.join(ROOT, "vision", "configs", "fmnist_supernet_v2.json")
V2_CKPT = os.path.join(ROOT, "vision", "results", "fmnist_supernet_v2", "checkpoints")
OUT = os.path.join(ROOT, "vision", "results", "fmnist_margin_verification")
DELTA = 0.25


def selections(r):
    out = {}
    for s in sorted(r["per_seed"], key=int):
        d = load_seed(r["per_seed"][s])
        pick = {}
        for delta in (0.0, DELTA):
            fs = C.margin_feasible_set(d["inh_acc"], d["inh_syn"], REF, delta, MAX_DROP, MAX_SYN)
            pick[delta] = C.select(fs, d["params"], d["inh_syn"], "params")
        out[s] = {"d": d, "original": pick[0.0], "margin": pick[DELTA],
                  "v2_selection": d["v2_selected"]}
    return out


def main(dry_run=False):
    r = json.load(open(SRC))
    sel = selections(r)
    cfg = load_config(CONFIG)
    if cfg != r["experiment"]["config"]:
        raise RuntimeError("v2 config on disk differs from the one recorded in results.json")
    for s, x in sel.items():
        ind = r["per_seed"][s]["benchmark"]["independent"]
        ck = os.path.join(V2_CKPT, f"independent_seed{s}_{x['margin']}.pt")
        x["existing_benchmark"] = x["margin"] in ind
        x["existing_checkpoint"] = os.path.exists(ck)
        print(f"seed {s}: original {x['original']} (v2 selection {x['v2_selection']}), +{DELTA} margin {x['margin']}; "
              f"existing benchmark {x['existing_benchmark']}, checkpoint {x['existing_checkpoint']}")
    if dry_run:
        return

    device = get_device()
    data = D.load(cfg["dataset"], device)
    if data.manifest.get("sha256") != r["experiment"]["dataset"]["manifest_sha256"]:
        raise RuntimeError("dataset splits differ from the v2 run")
    tr, va = data.splits["train"], data.splits["val"]
    bs = cfg["eval"]["batch_size"]
    os.makedirs(os.path.join(OUT, "checkpoints"), exist_ok=True)
    commit, dirty = PR._git()
    import snntorch
    res = {"analysis": "post hoc exploratory verification; validation only; test split never evaluated",
           "rule": {"reference": REF, "max_drop_pts": MAX_DROP, "max_synops_frac": MAX_SYN, "margin_pts": DELTA,
                    "objective": "fewest active parameters", "accuracy_source_for_selection": "inherited val"},
           "protocol": "core.supernet_protocol.phase_benchmark independent training (torch/np seed = seed, "
                       "train_standalone with config['supernet']), unchanged hyperparameters",
           "config": "vision/configs/fmnist_supernet_v2.json", "source": "vision/results/fmnist_supernet_v2/results.json",
           "dataset_manifest_sha256": data.manifest.get("sha256"),
           "environment": {"git_commit": commit, "git_dirty": dirty, "device": str(device),
                           "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                        "snntorch": snntorch.__version__, "numpy": np.__version__}},
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pipeline_check": {}, "per_seed": {}}

    # Pipeline check without training: re-profile existing v2 checkpoints (the seed's original
    # selection and 800x800) on validation and compare with the recorded numbers.
    for s, x in sel.items():
        ind = r["per_seed"][s]["benchmark"]["independent"]
        chk = {}
        for k in (x["original"], REF):
            w = [int(v) for v in k.split("x")]
            m = SNN.from_config(data.n_features, data.n_classes, w, cfg["model"]["beta"], data.timesteps).to(device)
            m.load_state_dict(torch.load(os.path.join(V2_CKPT, f"independent_seed{s}_{k}.pt"), map_location=device))
            v = SR.profile_subnet(m, va, w, bs)
            chk[k] = {"recorded_val_acc": ind[k]["val"]["acc"], "reprofiled_val_acc": v["acc"],
                      "recorded_val_synops": ind[k]["val"]["synops_per_sample"], "reprofiled_val_synops": v["synops_per_sample"]}
        res["pipeline_check"][s] = chk
        print(f"seed {s} pipeline check: " + ", ".join(
            f"{k} val {100 * c['recorded_val_acc']:.2f} -> {100 * c['reprofiled_val_acc']:.2f}" for k, c in chk.items()))

    for s, x in sel.items():
        seed = int(s)
        k, d = x["margin"], x["d"]
        ind = r["per_seed"][s]["benchmark"]["independent"]
        w = [int(v) for v in k.split("x")]
        entry = {"original_selection": x["original"], "margin_selection": k, "widths": w}
        if x["existing_benchmark"]:
            entry.update(source="existing v2 benchmark", training=ind[k]["training"], val=ind[k]["val"],
                         additional_training_runs=0)
        else:
            path = os.path.join(OUT, "checkpoints", f"independent_seed{seed}_{k}.pt")
            torch.manual_seed(seed); np.random.seed(seed)
            m = SNN.from_config(data.n_features, data.n_classes, w, cfg["model"]["beta"], data.timesteps).to(device)
            print(f"seed {s}: training {k} independently ...")
            with LoadMonitor() as mon:
                t0 = time.time()
                tr_log = train_standalone(m, tr, va, cfg["supernet"], seed, print)
                wall = time.time() - t0
            torch.save(m.state_dict(), path)
            entry.update(source="new independent training (this verification)", training=tr_log,
                         wall_seconds=wall, system_load=mon.summary(),
                         val=SR.profile_subnet(m, va, w, bs), additional_training_runs=1,
                         checkpoint=os.path.relpath(path, ROOT).replace("\\", "/"))
        ref = ind[REF]["val"]
        v = entry["val"]
        acc, ref_acc = 100 * v["acc"], 100 * ref["acc"]
        entry["check"] = {
            "independent_val_acc": acc, "reference_val_acc": ref_acc, "accuracy_bar": ref_acc - MAX_DROP,
            "margin_to_bar_pts": acc - (ref_acc - MAX_DROP),
            "synops_ratio": v["synops_per_sample"] / ref["synops_per_sample"],
            "accuracy_ok": acc >= ref_acc - MAX_DROP - C.EPS,
            "synops_ok": v["synops_per_sample"] <= MAX_SYN * ref["synops_per_sample"] + C.EPS,
        }
        entry["check"]["feasible"] = entry["check"]["accuracy_ok"] and entry["check"]["synops_ok"]
        o = ind[x["original"]]["val"]
        entry["original_check"] = {
            "independent_val_acc": 100 * o["acc"], "margin_to_bar_pts": 100 * o["acc"] - (ref_acc - MAX_DROP),
            "synops_ratio": o["synops_per_sample"] / ref["synops_per_sample"],
            "feasible": C.feasible(100 * o["acc"], o["synops_per_sample"], ref_acc, ref["synops_per_sample"], MAX_DROP, MAX_SYN)}
        entry["inherited"] = {"original": {"val_acc": d["inh_acc"][x["original"]], "params": d["params"][x["original"]],
                                           "synops": d["inh_syn"][x["original"]]},
                              "margin": {"val_acc": d["inh_acc"][k], "params": d["params"][k], "synops": d["inh_syn"][k]}}
        res["per_seed"][s] = entry
        print(f"seed {s}: {k} independent val {acc:.2f} vs bar {ref_acc - MAX_DROP:.2f} "
              f"(synops {100 * entry['check']['synops_ratio']:.0f}%): feasible {entry['check']['feasible']}")
        json.dump(res, open(os.path.join(OUT, "verification_results.json"), "w"), indent=1)
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["additional_training_runs"] = sum(e["additional_training_runs"] for e in res["per_seed"].values())
    res["additional_training_seconds"] = sum(e["training"]["train_seconds"] for e in res["per_seed"].values()
                                             if e["additional_training_runs"])
    json.dump(res, open(os.path.join(OUT, "verification_results.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
