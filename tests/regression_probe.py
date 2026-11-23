"""Computes a fixed set of Fashion-MNIST outputs with whichever code is importable from
--code-dir (original single-folder layout or the current package layout), using only the
API that existed before the refactor. tests/test_fmnist_regression.py
runs it once against the original code (git commit LEGACY_COMMIT, extracted to a temp dir)
and once against the working tree, then requires every output to be bit-identical.

Runs on CPU with a fixed thread count so both runs use the same kernels.
"""
import argparse, copy, hashlib, json, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--layout", choices=["flat", "package"], default="flat",
                    help="flat: the original single-folder code; package: core/ + vision/fmnist_original/")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.code_dir))
    import numpy as np
    import torch
    torch.set_num_threads(4)
    if a.layout == "flat":
        import masks as M, phase1 as P1, profiling as P, train as TR
        from model import SNN
    else:
        from core import masks as M, profiling as P, specialists as P1
        from core.model import SNN
        from vision.fmnist_original import fmnist_data as TR

    out = {"code_dir": a.code_dir}
    data = TR.load_data("cpu", root=a.data)
    out["data_sha256"] = {k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k, v in data.items()}
    Xsp, ysp, Xval, yval = TR.split_heldout(data)
    Xsp, ysp = Xsp[:2000], ysp[:2000]
    Xev = torch.cat([Xval, data["Xte"][:1000]])
    for seed in a.seeds:
        o = {}
        base = SNN(T=25)
        base.load_state_dict(torch.load(os.path.join(a.artifacts, f"primary_seed{seed}.pt"), map_location="cpu"))
        o["state_dict"] = {k: v.clone() for k, v in base.state_dict().items()}
        rates = torch.load(os.path.join(a.artifacts, f"rates_seed{seed}.pt"))
        r1, r2 = rates["rate1"], rates["rate2"]
        d1, d2 = M.partition(r1, r2, 0.01)
        o["dormant"] = (d1.clone(), d2.clone())
        net = copy.deepcopy(base)
        net.set_dormant(d1, d2)
        for on in (True, False):
            lg, t1, t2, ps = P.run_network(net, Xev, dormant_on=on)
            o[f"run_network_on={on}"] = {"logits": lg, "t1": t1, "t2": t2, **ps}
        o["firing_rates_val500"] = P.firing_rates(copy.deepcopy(base), Xval[:500])
        o["masks"] = M.build_masks(net, d1, d2)
        o["ablation"] = P.ablate(copy.deepcopy(base), d1, d2, (("val", Xval[:1000], yval[:1000]),))
        torch.manual_seed(seed)
        wide, w1, w2 = M.widen(base, 5, 7)
        o["widen"] = {"state_dict": wide.state_dict(), "d1": w1, "d2": w2}
        for kind, init in (("dormant", "reinit"), ("dormant", "untouched"), ("dormant", "threshold"),
                           ("random", "reinit"), ("new", "reinit")):
            torch.manual_seed(seed); np.random.seed(seed)
            snet, ref, s1, s2, mk, info = P1.setup(kind, init, base, r1, r2, 0.01, seed, Xsp, Xval[:256])
            rec = {"state_dict": {k: v.clone() for k, v in snet.state_dict().items()}, "d1": s1, "d2": s2,
                   "masks": mk, "info": json.loads(json.dumps(info))}
            if init == "reinit" and kind in ("dormant", "new"):
                lp, *_ = P.run_network(snet, Xsp, dormant_on=False)
                m = P.margin(lp)
                n_hard = 350
                tau = torch.kthvalue(m, n_hard + 1).values.item()
                hard, easy = (m < tau).nonzero().squeeze(1), (m >= tau).nonzero().squeeze(1)
                sampler = TR.hard_easy_sampler(hard, easy, 64, seed)
                fz = M.Freezer(snet, mk)
                tr = TR.train_residual(snet, fz, Xsp, ysp, sampler, 3, s1, s2,
                                       check=lambda mm: M.test_primary_exact(mm, ref, Xval[:256]), check_every=1)
                rec["train"] = json.loads(json.dumps(tr))
                rec["trained_state_dict"] = {k: v.clone() for k, v in snet.state_dict().items()}
                ev = P1.eval_split(snet, Xval[:1000], yval[:1000])
                nD1, nD2 = int(s1.sum()), int(s2.sum())
                nA1, nA2 = snet.n_h1 - nD1, snet.n_h2 - nD2
                costs = (*P.cost_primary(ev["ps"], ev["nnz"], 25, nA1, nA2),
                         *P.cost_full(ev["ps"], ev["nnz"], 25, nA1, nA2, nD1, nD2))
                hard_v = ev["margin"] < tau
                routed = ev["margin"] < torch.quantile(ev["margin"], 0.3)
                rec["metrics"] = {
                    "primary": P1.metrics(ev, torch.zeros_like(routed), 1.0, costs, hard_v),
                    "always_on": P1.metrics(ev, torch.ones_like(routed), 1.0, costs, hard_v),
                    "gated": P1.metrics(ev, routed, 0.75, costs, hard_v)}
                rec["eval_logits"] = (ev["lp"], ev["lf"])
            o[f"setup_{kind}_{init}"] = rec
        out[f"seed{seed}"] = o
    torch.save(out, a.out)
    print("ok", a.out)


if __name__ == "__main__":
    main()
