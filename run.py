"""Single entry point. Run from anywhere; paths are resolved against the repository root.

Shared multi-modality protocol (core/protocol.py; results in <modality>/results/<experiment>/):
    python run.py --config text/configs/agnews_minilm.json --phase 0 | 0b | 1 | all [--seeds ...] [--force]
    python run.py --config audio/configs/shd_T100.json --phase all
    python run.py --config vision/configs/fmnist_v2.json --phase all

Cross-modality table from any number of shared-protocol results files:
    python run.py --aggregate vision/results/*/results.json text/results/*/results.json audio/results/*/results.json [--out summary]

Original Fashion-MNIST study (vision/fmnist_original/, unchanged behaviour):
    python run.py --phase 0 | 0b | 1 | 2 | all   [--seeds 0 1 2] [--force]
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Shared multi-modality protocol (--config), cross-modality table "
                                             "(--aggregate), or the original Fashion-MNIST study (neither).")
    ap.add_argument("--phase", default="all", choices=["0", "0b", "1", "2", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: the config's seeds (--config) or 0 1 2 (original study)")
    ap.add_argument("--config", help="experiment config, e.g. text/configs/agnews_minilm.json; phases 0, 0b, 1, all")
    ap.add_argument("--aggregate", nargs="+", metavar="RESULTS_JSON",
                    help="tabulate several shared-protocol results.json files (any modalities)")
    ap.add_argument("--out", default=None, help="with --aggregate: write <out>.md and <out>.json")
    ap.add_argument("--force", action="store_true", help="continue past a stop condition (recorded as an override)")
    # original Fashion-MNIST study only
    ap.add_argument("--epochs", type=int, default=10, help="[original study] primary training epochs")
    ap.add_argument("--spec-epochs", type=int, default=10, help="[original study] phase 1 specialist epochs")
    ap.add_argument("--tag", default="phase1", help="[original study] results.json key / plot suffix for phase 1")
    ap.add_argument("--followup-epochs", type=int, default=None, help="[original study] phase 2 epochs (default 30)")
    args = ap.parse_args()

    if args.aggregate:
        from core import schema as S
        rows, table = S.cross_modal([S.load(p) for p in args.aggregate])
        print(table)
        if args.out:
            json.dump(rows, open(args.out + ".json", "w"), indent=1)
            open(args.out + ".md", "w", encoding="utf-8").write(table + "\n")
        return
    if args.config:
        from core import protocol
        if args.phase == "2":
            ap.error("--phase 2 belongs to the original Fashion-MNIST study; the shared protocol has phases 0, 0b, 1, all")
        protocol.main(args.config, args.phase, seeds=args.seeds, force=args.force)
        return
    from vision.fmnist_original import pipeline
    pipeline.main(args)


if __name__ == "__main__":
    main()
